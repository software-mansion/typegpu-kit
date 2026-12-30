import { instances, shading, type MeshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { groundAt } from './ground.ts';
import { HERE, poseOf, turned, unturned } from './bodies.ts';
import { LOWEST } from './floating.ts';
import type { Meetings } from './meetings.ts';
import { brollyMesh, PART, personMesh, SHOULDER } from './toys.ts';
import { TICK } from './cells.ts';
import type { Water } from './water.ts';
import { COUNT, INKS, LIP, MEETINGS, PAGE, NAP, slotOf, STAR, SYNC } from './week.ts';

/** Where somebody is: on their meeting, in the air, in the water, or waiting for next week. */
const ATTENDING = 0;
const FLYING = 1;
const SWIMMING = 2;
const AWAY = 3;

const FALL = 9;
const LEAP = 2.5;
/** How deep a swimmer sits, and one in a ring. */
const SUBMERGED = { swimmer: 0.2, lounger: 0.1 };

const SKINS = [0xf2c6a0, 0x8d5a3b, 0xd89b6c, 0x5c3a28, 0xf7d7bd, 0xb97c50];
const HAIRS = [0x2a1a14, 0x111111, 0x6b3a1e, 0xd9a441, 0x8a8a90, 0xa33a1c];
const SHIRTS = [0xf7f7f2, 0x27324f, 0xffd447, 0x35b59a, 0xff7a59, 0xbfd6ff, 0x7a5cff];
const BROLLIES = [INKS.tomato, INKS.banana, INKS.basil, INKS.peacock, INKS.flamingo];

const linear = (hex: number) =>
  d.vec3f(
    ...([16, 8, 0].map((shift) => (((hex >> shift) & 255) / 255) ** 2.2) as [
      number,
      number,
      number,
    ]),
  );

/** Everybody's seat: their meeting and their place on it, away from its title. */
const SEATS = MEETINGS.flatMap((meeting, index) => {
  const { halfX, halfZ } = slotOf(meeting);
  return Array.from({ length: meeting.people }, (_, k) => ({
    meeting: index,
    x: halfX - 0.17 - k * (meeting.days ? 0.36 : 0.29),
    z: halfZ - 0.15 - (k % 2) * 0.07,
    height: meeting.height,
  }));
});
const CREW = SEATS.length;
const LOUNGER = SEATS.findIndex(({ meeting }) => meeting === NAP);

const Person = d.struct({
  at: d.vec3f,
  yaw: d.f32,
  velocity: d.vec3f,
  /** How high the arms are, from hanging at 0 to waving at 1. */
  arms: d.f32,
  pose: d.vec4f,
  /** How far the umbrella is open. */
  brolly: d.f32,
  scale: d.f32,
  /** How far they lie in the water, forwards to swim or back to lounge. */
  lie: d.f32,
  mode: d.u32,
});
const Seat = d.struct({ place: d.vec3f, meeting: d.u32 });

/** A pose leaned forwards by an angle, about its own feet. */
const tipped = (pose: d.v4f, angle: number) => {
  'use gpu';
  const s = std.sin(angle / 2);
  const c = std.cos(angle / 2);
  return d.vec4f(pose.xyz * c + d.vec3f(pose.w, pose.z, -pose.y) * s, pose.w * c - pose.x * s);
};

/** The people in the meetings, who stand, open umbrellas, jump and swim. */
export function createCrew(
  root: TgpuRoot,
  {
    pool,
    meetings,
    water,
  }: {
    readonly pool: MeshPool;
    readonly meetings: Meetings;
    readonly water: Water;
  },
) {
  const seats = root.createReadonly(
    d.arrayOf(Seat, CREW),
    SEATS.map(({ meeting, x, z, height }) => ({ place: d.vec3f(x, height + 0.012, z), meeting })),
  );
  const people = root.createBuffer(d.arrayOf(Person, CREW)).$usage('storage');
  const crew = people.as('mutable');
  const seen = people.as('readonly');
  /** Where everybody was a tick ago, and whether they swam. */
  const spots = root.createMutable(d.arrayOf(d.vec3f, CREW));

  const live = tgpu.computeFn({
    workgroupSize: [16],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= CREW) {
      return;
    }
    const it = crew.$[i];
    const seat = seats.$[i];
    const body = meetings.bodyOf(seat.meeting);
    const plan = meetings.planOf(seat.meeting);
    const now = water.weather.$;
    const time = now.seconds;
    randf.seed2(d.vec2f(d.f32(i) * 1.7 + 0.2, 3.1));
    const mine = d.vec3f(randf.sample(), randf.sample(), randf.sample());
    const lounger = i === LOUNGER;
    const cue = meetings.cued.$;

    if (cue === 1 && it.mode !== ATTENDING) {
      it.mode = AWAY;
    }
    if (it.mode === AWAY) {
      it.scale = std.max(it.scale - TICK * 4, 0);
      if (body.wait <= 0 && body.life === HERE && it.scale <= 0) {
        it.mode = ATTENDING;
        it.lie = 0;
      }
    }

    let arms = d.f32(0);
    let shelter = d.f32(0);
    if (it.mode === ATTENDING) {
      const pose = poseOf(body.yaw, body.lean);
      const lift = d.vec3f(seat.place.x, plan.height * (1 + body.squash) + 0.012, seat.place.z);
      const at = body.at + instances.rotate(pose, lift);
      // A knock throws them forward, or back, and they straighten up again
      const jolt = std.clamp((it.velocity.z - body.velocity.z) * 0.45, -0.5, 0.5);
      it.lie = std.clamp(it.lie * 0.94 + jolt, -0.7, 0.9);
      it.velocity = d.vec3f(body.velocity);
      it.at = d.vec3f(at);
      it.pose = tipped(pose, it.lie);
      it.yaw = body.yaw + (mine.x - 0.5) * 0.9;
      it.scale = std.select(body.scale, d.f32(0), body.life > 1);
      const rocked = std.saturate(std.length(body.velocity) * 0.9 - 0.1);
      // A wave goes through those who sit side by side
      const wave = std.smoothstep(
        0.7,
        1,
        std.sin(time * 1.9 - seat.place.x * 2.6 + d.f32(seat.meeting)),
      );
      arms = std.step(0.35, body.afloat * std.max(rocked, wave));
      const near = std.smoothstep(1.55, 1.15, std.length(at.xz - now.at) / now.radius);
      shelter = near * std.saturate(now.rain * 3);
      if (seat.meeting === STAR) {
        // Nothing hides the first lift
        shelter *= std.step(0.6, body.afloat);
      }

      // Those in the sync stay until the end of it
      const spills = at.z > LIP.from - 0.2 && seat.meeting !== SYNC;
      const leaving = body.life !== HERE || spills;
      const basking = lounger && now.rain < 0.05 && body.afloat > 0.5;
      if (body.afloat > 0.5 && body.wait <= 0 && (leaving || basking)) {
        it.mode = FLYING;
        // Back towards the lake, not over the edge
        it.velocity = d.vec3f(
          (mine.x - 0.5) * 1.2,
          LEAP + mine.y * 0.6 + std.max(body.velocity.y, 0) * 0.5,
          std.select(0.9 - mine.z, -1.6 - mine.z * 1.3, at.z > 0.4),
        );
      }
    } else if (it.mode === FLYING) {
      arms = 1;
      it.velocity.y -= FALL * TICK;
      it.at += it.velocity * TICK;
      it.lie += (0.4 - it.lie) * 0.05;
      it.pose = tipped(poseOf(it.yaw, d.vec2f()), it.lie);
      if (it.at.y > 0 && it.at.z < LIP.from) {
        it.at.x = std.clamp(it.at.x, -PAGE.width / 2 + 0.15, PAGE.width / 2 - 0.15);
        it.at.z = std.max(it.at.z, -PAGE.depth / 2 + 0.15);
      }
      const inside = it.at.z < PAGE.depth / 2 && std.abs(it.at.x) < PAGE.width / 2;
      if (inside && it.velocity.y < 0) {
        const here = water.read(it.at.xz);
        if (it.at.y < here.level - 0.1 || it.at.y < here.level - here.depth) {
          it.mode = SWIMMING;
          it.velocity.y *= 0.4;
        }
      }
      if (it.at.y < LOWEST) {
        it.mode = AWAY;
      }
    } else if (it.mode === SWIMMING) {
      const here = water.read(it.at.xz);
      const deep = std.smoothstep(0.08, 0.2, here.depth);
      const sits = std.select(d.f32(SUBMERGED.swimmer), d.f32(SUBMERGED.lounger), lounger);
      const ground = groundAt(it.at.xz, now.open);
      const float = std.max(here.level - sits, ground);
      it.velocity.y += ((float - it.at.y) * 60 - it.velocity.y * 7) * TICK;
      // They head for the open water, slowly round and round
      const turn = time * (0.16 + mine.x * 0.12) + mine.y * 6.28;
      const spot = d.vec2f(1.1 + std.cos(turn) * (1 + mine.z), -0.35 + std.sin(turn) * 1.2);
      const wish = std.select(
        std.normalize(spot - it.at.xz) * 0.42 * deep,
        d.vec2f(std.cos(turn), std.sin(turn)) * 0.06,
        lounger,
      );
      const goes = here.velocity * std.select(0.55, 0.8, lounger) * deep + wish;
      it.velocity.x += (goes.x - it.velocity.x) * 3 * TICK;
      it.velocity.z += (goes.y - it.velocity.z) * 3 * TICK;
      it.at += it.velocity * TICK;
      // and keep out of each other's way
      for (let j = d.u32(0); j < CREW; j++) {
        const other = spots.$[j];
        const apart = it.at.xz - other.xy;
        const near = std.length(apart);
        if (j !== i && other.z > 0.5 && near < 0.42) {
          it.at += (d.vec3f(apart.x, 0, apart.y) * ((0.42 - near) * 0.06)) / std.max(near, 0.05);
        }
      }
      // Nobody is washed over the lip or through a meeting
      for (let j = 0; j < COUNT; j++) {
        const other = meetings.bodyOf(j);
        const theirs = meetings.planOf(j);
        const away = it.at.xz - other.at.xz;
        const local = unturned(away, other.facing);
        const left = theirs.half + 0.14 - std.abs(local);
        if (other.life === HERE && left.x > 0 && left.y > 0) {
          const way = std.select(
            d.vec2f(0, std.sign(local.y) * left.y),
            d.vec2f(std.sign(local.x) * left.x, 0),
            left.x < left.y,
          );
          const out = turned(way, other.facing);
          it.at += d.vec3f(out.x, 0, out.y) * 0.25;
        }
      }
      it.at.x = std.clamp(it.at.x, -PAGE.width / 2 + 0.2, PAGE.width / 2 - 0.2);
      if (now.open > 0.3 && it.at.z > LIP.from - 0.3) {
        // With the lip down they go with the lake
        it.velocity.z = std.max(it.velocity.z, 1.1);
        if (it.at.z > PAGE.depth / 2) {
          it.mode = FLYING;
        }
      } else {
        it.at.z = std.clamp(it.at.z, -PAGE.depth / 2 + 0.2, LIP.from - 0.25);
      }
      const heading = std.atan2(it.velocity.x, it.velocity.z);
      const off = std.atan2(std.sin(heading - it.yaw), std.cos(heading - it.yaw));
      it.yaw += off * std.select(2.5, 0.15, lounger) * TICK;
      // Half of them float on their backs
      const swims = std.select(d.f32(0.7), d.f32(-0.75), mine.z > 0.45);
      const lies = std.select(swims, d.f32(-0.85), lounger) * deep;
      it.lie += (lies - it.lie) * 4 * TICK;
      const upright = poseOf(it.yaw, d.vec2f());
      it.pose = tipped(upright, it.lie);
      arms = std.select(d.f32(1), d.f32(0.55), lounger);
    }
    it.arms += (arms - it.arms) * 13 * TICK;
    it.brolly += (shelter - it.brolly) * (4 + mine.y * 4) * TICK;
  });
  const living = root.createComputePipeline({ compute: live });
  const mark = tgpu.computeFn({
    workgroupSize: [16],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x < CREW) {
      const it = crew.$[gid.x];
      spots.$[gid.x] = d.vec3f(it.at.xz, std.select(d.f32(0), d.f32(1), it.mode === SWIMMING));
    }
  });
  const marking = root.createComputePipeline({ compute: mark });

  const placed = (i: number, scale: number) => {
    'use gpu';
    const it = seen.$[i];
    return instances.Placement({
      rotation: it.pose,
      position: it.at,
      scale: d.vec3f(it.scale * scale),
    });
  };

  const People = instances.define('People', {
    host: { who: d.u32, skin: d.vec3f, hair: d.vec3f },
    place: (it) => {
      'use gpu';
      return placed(it.who, d.f32(1));
    },
    deform: (vertex, it) => {
      'use gpu';
      const moved = meshes.Vertex(vertex);
      const part = vertex.uv.x;
      if (part === PART.left || part === PART.right) {
        const side = std.select(d.f32(1), d.f32(-1), part === PART.left);
        const who = seen.$[it.who];
        const beat = water.weather.$.seconds * 7 + d.f32(it.who) * 1.9 + side * 1.3;
        const holds = std.select(d.f32(0), who.brolly * 1.5, side > 0);
        const raised = std.max(who.arms * (2.6 + std.sin(beat) * 0.3), holds) * side;
        const c = std.cos(raised);
        const s = std.sin(raised);
        const from = vertex.position - d.vec3f(SHOULDER.x * side, SHOULDER.y, 0);
        moved.position = d.vec3f(
          from.x * c - from.y * s + SHOULDER.x * side,
          from.x * s + from.y * c + SHOULDER.y,
          from.z,
        );
        const n = vertex.normal;
        moved.normal = d.vec3f(n.x * c - n.y * s, n.x * s + n.y * c, n.z);
      }
      return moved;
    },
    material: (pixel, base) => {
      'use gpu';
      const made = shading.Material(base);
      const part = std.round(pixel.point.uv.x);
      made.roughness = 0.5;
      if (part === PART.skin) {
        made.color = d.vec3f(pixel.instance.skin);
      } else if (part === PART.hair) {
        made.color = d.vec3f(pixel.instance.hair);
      } else if (part === PART.trousers) {
        made.color = d.vec3f(0.03, 0.04, 0.08);
      } else if (part === PART.dark) {
        made.color = d.vec3f(0.01);
      }
      return made;
    },
  });
  const someone = pool.add(personMesh(root));
  const crowd = instances.create(root, pool, { kind: People, capacity: CREW });

  const Brolly = instances.define('Brolly', {
    host: { who: d.u32 },
    place: (it) => {
      'use gpu';
      const open = seen.$[it.who].brolly;
      const stand = placed(it.who, std.smoothstep(0.02, 0.9, open) * 0.86);
      stand.position += instances.rotate(stand.rotation, d.vec3f(0.095, 0.02, 0.03));
      return stand;
    },
    material: (pixel, base) => {
      'use gpu';
      const made = shading.Material(base);
      made.roughness = 0.4;
      if (pixel.point.uv.x > 0.5) {
        made.color = d.vec3f(0.08, 0.07, 0.07);
      } else {
        // Every other panel is white
        made.color = std.mix(
          base.color,
          d.vec3f(0.92),
          std.step(0.5, std.fract(pixel.point.uv.y / 2)),
        );
      }
      return made;
    },
  });
  const shade = pool.add(brollyMesh(root));
  const brollies = instances.create(root, pool, { kind: Brolly, capacity: CREW });

  SEATS.forEach((_, i) => {
    const pick = <T>(list: readonly T[], step: number) => list[(i * step + 1) % list.length]!;
    crowd.add(someone, {
      who: i,
      color: linear(pick(SHIRTS, 3)),
      skin: linear(pick(SKINS, 5)),
      hair: linear(pick(HAIRS, 1)),
    });
    brollies.add(shade, { who: i, color: pick(BROLLIES, 2) });
  });

  return {
    /** Moves everybody one tick, after their meetings. */
    step(pass: TgpuComputePass) {
      marking.with(pass).dispatchWorkgroups(Math.ceil(CREW / 16));
      living.with(pass).dispatchWorkgroups(Math.ceil(CREW / 16));
    },
    drawings: [crowd.renderer(), brollies.renderer()],
    /** Where the lounger floats, and in w how much of them there is. */
    lounger: () => {
      'use gpu';
      const it = seen.$[LOUNGER];
      return d.vec4f(it.at, std.select(d.f32(0), it.scale, it.mode === SWIMMING));
    },
  };
}

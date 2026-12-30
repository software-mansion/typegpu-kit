import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { browAt, Face, FACES, mouthAt, type Faces } from './relief.ts';
import { boat, drop, house, pine } from './shapes.ts';
import { createToy, Stand } from './toys.ts';
import { CORNER, STEP, type Water } from './water.ts';

/** Pines along each brow, and boats on each mouth. */
const PINES = 6;
const BOATS = 2;
const FLEET = BOATS * FACES;
const BOAT_SIZE = 0.36;
/** Depth a boat needs to float, and seconds it lies dry before it is put away. */
const DRAUGHT = 0.02;
const STRANDED = 9;
/** Seconds a boat takes to leap back into the lake, and how high it goes. */
const LEAP = { time: 0.9, height: 0.6 };
/** Drops a landing boat throws up, for how many seconds, and how wide a ring of foam it leaves. */
const SPLASH = { drops: 14, time: 0.55, ring: 0.1 };

const Boat = d.struct({
  p: d.vec2f,
  velocity: d.vec2f,
  heading: d.vec2f,
  /** From 0, put away, to 1. */
  grown: d.f32,
  dry: d.f32,
  up: d.vec3f,
  height: d.f32,
  /** Where it leaps back from, and how far it is, from 0, afloat or ashore, to 1. */
  shore: d.vec2f,
  leap: d.f32,
  /** Seconds since it last landed. */
  landed: d.f32,
});

/** What lives on the faces: pines for brows, a house for a nose, and boats on every smile. */
export function createVillage(
  root: TgpuRoot,
  faces: Faces,
  water: Water,
  time: { readonly $: number },
) {
  const boats = root.createMutable(
    d.arrayOf(Boat, FLEET),
    // Both sail from the start, where there is a lake
    Array.from({ length: FLEET }, (_, i) => ({
      p: d.vec2f((i % BOATS) * 0.5 - 0.25, 0.5),
      velocity: d.vec2f(),
      heading: d.vec2f((i % BOATS) * 2 - 1, 0.3),
      grown: i < BOATS || i >= BOATS * 2 ? 1 : 0,
      dry: 9,
      up: d.vec3f(0, 1, 0),
      height: 0.38,
      shore: d.vec2f(),
      leap: 0,
      landed: 9,
    })),
  );
  const sailors = boats.buffer.as('readonly');

  const placed = (tile: number, p: d.v2f, height: number) => {
    'use gpu';
    const own = faces.$[tile]!;
    return d.vec3f(
      own.place.x + p.x * own.size,
      height * own.size + own.lift,
      own.place.y + p.y * own.size,
    );
  };

  const pines = createToy(root, {
    label: 'pines',
    shape: pine(),
    count: PINES * 2 * FACES,
    stand: (i) => {
      'use gpu';
      const tile = std.intdiv(d.u32(i), d.u32(PINES * 2));
      const k = d.u32(i) % (PINES * 2);
      const side = k < PINES ? d.f32(-1) : d.f32(1);
      const own = Face(faces.$[tile]!);
      randf.seed2(d.vec2f(d.f32(k), 3));
      const t = (d.f32(k % PINES) / (PINES - 1)) * 2 - 1;
      const brow = browAt(t, own.mood, own.frown);
      const p = d.vec2f(brow.x * side, brow.y + (randf.sample() - 0.5) * 0.03);
      const height = water.skinAt(p, tile).x;
      const tall = (0.2 + 0.06 * randf.sample()) * (1 - 0.25 * std.abs(t));
      const sway = std.sin(time.$ * 1.7 + d.f32(k)) * 0.04;
      return Stand({
        position: placed(tile, p, height - 0.01),
        size: d.vec3f(tall * 0.95, tall, tall * 0.95) * own.size,
        forward: d.vec3f(0, 0, 1),
        up: d.vec3f(sway, 1, 0.12),
        tint: d.vec3f(0.85 + 0.3 * randf.sample()),
      });
    },
    gloss: 0.25,
  });

  const houses = createToy(root, {
    label: 'houses',
    shape: house(),
    count: FACES,
    stand: (i) => {
      'use gpu';
      const own = Face(faces.$[i]!);
      const p = d.vec2f(0, 0.02);
      const slope = water.slopesAt(p, d.u32(i)).xy;
      return Stand({
        position: placed(d.u32(i), p, water.skinAt(p, d.u32(i)).x),
        size: d.vec3f(0.17 * own.size),
        forward: d.vec3f(0, 0, 1),
        up: d.vec3f(-slope.x * 0.5, 1, 0),
        tint: d.vec3f(1),
      });
    },
    gloss: 0.4,
  });

  const fleet = createToy(root, {
    label: 'boats',
    shape: boat(),
    count: FLEET,
    stand: (i) => {
      'use gpu';
      const it = Boat(sailors.$[i]!);
      const tile = std.intdiv(d.u32(i), d.u32(BOATS));
      const own = faces.$[tile]!;
      const size = (d.u32(i) % BOATS === 0 ? d.f32(1) : 0.82) * BOAT_SIZE;
      return Stand({
        position: placed(tile, it.p, it.height),
        size: d.vec3f(size * own.size * it.grown),
        forward: d.vec3f(it.heading.x, 0, it.heading.y),
        // Masts lean back a little, which shows their sails to a camera this high
        up: it.up - d.vec3f(0, 0, 0.3),
        tint: d.vec3f(1),
      });
    },
    gloss: 0.6,
  });

  const splashes = createToy(root, {
    label: 'splashes',
    shape: drop(),
    count: FLEET * SPLASH.drops,
    stand: (i) => {
      'use gpu';
      const which = std.intdiv(d.u32(i), d.u32(SPLASH.drops));
      const it = Boat(sailors.$[which]!);
      const tile = std.intdiv(which, d.u32(BOATS));
      const size = faces.$[tile]!.size;
      const age = it.landed;
      randf.seed2(d.vec2f(d.f32(i) + 0.5, 7));
      const turn = (d.f32(i) / SPLASH.drops + randf.sample() * 0.05) * Math.PI * 2;
      const fast = 0.35 + randf.sample() * 0.4;
      const rise = 1.1 + randf.sample() * 0.9;
      const way = d.vec2f(std.cos(turn), std.sin(turn));
      const lies = placed(tile, it.p + way * (0.07 + fast * age), it.height);
      const shown = std.smoothstep(SPLASH.time, SPLASH.time * 0.6, age);
      return Stand({
        position: lies + d.vec3f(0, (rise * age - 3.6 * age * age) * size, 0),
        size: d.vec3f((0.05 + 0.04 * randf.sample()) * size * shown),
        forward: d.vec3f(0, 0, 1),
        up: d.vec3f(way.x * fast, rise - 7.2 * age + 1e-3, way.y * fast),
        tint: d.vec3f(1.7, 1.5, 1.2),
      });
    },
    gloss: 1.2,
  });

  /** Leaves a ring of foam around `p`. */
  const foamAt = (p: d.v2f, tile: number) => {
    'use gpu';
    const reach = d.i32(std.ceil((SPLASH.ring * 1.4) / water.cell));
    const middle = d.vec2i((p - CORNER) / water.cell);
    for (let y = -reach; y <= reach; y++) {
      for (let x = -reach; x <= reach; x++) {
        const away = std.length(d.vec2f(d.f32(x), d.f32(y))) * water.cell;
        const ring = 1 - std.smoothstep(0, 0.04, std.abs(away - SPLASH.ring));
        const j = water.indexOf(middle + d.vec2i(x, y), tile);
        water.traces.$[j]!.foam = std.max(water.traces.$[j]!.foam, ring);
      }
    }
  };

  const sail = tgpu.computeFn({
    workgroupSize: [1],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const tile = gid.x;
    const own = Face(faces.$[tile]!);
    // One after the other, since each minds where its mate is
    for (let n = d.u32(0); n < BOATS; n++) {
      const it = Boat(boats.$[tile * BOATS + n]!);
      const which = d.f32(n);

      // Boats tack to and fro between the corners of the mouth
      const t = std.sin(time.$ * 0.55 + which * 2.6 + d.f32(tile)) * 0.5;
      const course = mouthAt(t, own.mood);
      const berth = mouthAt((which - 0.5) * 0.9, own.mood);

      it.landed += STEP;
      const skin = water.skinAt(it.p, tile);
      const deep = skin.y;
      const drift = water.driftAt(it.p, tile).xy;
      const slope = water.slopesAt(it.p, tile);
      const floating = deep > DRAUGHT;
      if (floating) {
        it.dry = 0;
        const toward = course.xy + d.vec2f(0, course.z * 0.4) - it.p;
        const sails = std.smoothstep(0, 0.5, own.mood);
        it.velocity += toward * (STEP * 1.6 * sails);
        it.velocity += (drift - it.velocity) * std.min(STEP * (1.2 + std.length(drift) * 9), 1);
        // With the fall, so that none runs aground on the chin
        it.velocity.y += STEP * 3 * own.spill;
        // Away from the shallows
        const reach = 0.075;
        const shore = d.vec2f(
          water.skinAt(it.p + d.vec2f(reach, 0), tile).y -
            water.skinAt(it.p - d.vec2f(reach, 0), tile).y,
          water.skinAt(it.p + d.vec2f(0, reach), tile).y -
            water.skinAt(it.p - d.vec2f(0, reach), tile).y,
        );
        it.velocity += shore * (STEP * 9 * sails);
        // And from its mate
        const apart = it.p - boats.$[tile * BOATS + ((n + 1) % BOATS)]!.p;
        const gap = std.length(apart) + 1e-4;
        it.velocity +=
          (apart / gap) * (STEP * (3 + own.spill * 9) * std.smoothstep(0.46, 0.2, gap));
      } else {
        it.dry += STEP;
        it.velocity -= slope.xy * (STEP * 1.6 * std.step(0.0025, deep));
        it.velocity *= std.exp(-STEP * 5);
        const ashore = std.step(0.6, it.p.y) * std.step(std.dot(it.p, it.p), 1.1);
        it.velocity.y += STEP * 5 * std.step(0.1, own.spill) * ashore;
      }
      it.p += it.velocity * STEP;
      it.p = std.clamp(it.p, d.vec2f(-1.25, -1), d.vec2f(1.25, 1.09));

      // Each keeps to its own side, so that its sail stays broad to the eye
      const speed = std.length(it.velocity);
      const way = std.normalize(
        d.vec2f(which * 2 - 1, 0.2 + std.clamp(it.velocity.y * 1.5, -0.3, 0.3)),
      );
      it.heading = std.normalize(std.mix(it.heading, way, std.min(STEP * (1 + speed * 8), 1)));
      const keel = d.vec2f(0.12 * it.heading.x, 0.3);
      const onTable = std.dot(it.p, it.p) > 1;
      const lying = std.select(slope.xy + keel, keel, onTable);
      const tilt = std.select(lying, slope.zw * std.select(d.f32(0.8), 0.15, onTable), floating);
      const lean = std.clamp(tilt, d.vec2f(-0.5), d.vec2f(0.5));
      // Over the edge it tips after the water
      const tips = std.smoothstep(0.9, 1, it.p.y) * std.smoothstep(1.12, 1.04, it.p.y);
      const rock = std.sin(time.$ * 2.3 + which * 2) * 0.06;
      const up = d.vec3f(
        -lean.x + rock * it.heading.y,
        1,
        -lean.y - rock * it.heading.x + tips * 0.9,
      );
      it.up = std.normalize(std.mix(it.up, std.normalize(up), 0.12));
      const lies = skin.x + std.max(deep, 0.022);
      it.height = std.mix(it.height, lies, std.select(d.f32(0.3), 1, it.grown < 0.02));

      // Back into the lake once it is deep enough, in one leap
      const port = berth.xy + d.vec2f(0, berth.z * 0.4);
      const harbour = water.skinAt(port, tile);
      const mate = Boat(boats.$[tile * BOATS]!);
      const turnCome = n === 0 || std.dot(mate.p, mate.p) < 1 || mate.leap > 0.2;
      const deepens = own.mood > 0.6 && harbour.y > 0.07 && turnCome;
      if (it.leap > 0 || (deepens && std.dot(it.p, it.p) > 1 && it.grown > 0.5)) {
        if (it.leap === 0) it.shore = d.vec2f(it.p);
        it.leap += STEP / LEAP.time;
        const eased = std.smoothstep(0, 1, it.leap);
        it.p = std.mix(it.shore, port, eased);
        it.height =
          std.mix(0.03, harbour.x + harbour.y, eased) +
          std.sin(std.min(it.leap, 1) * Math.PI) * LEAP.height;
        const roll = std.sin(it.leap * Math.PI * 2) * 0.45 * (which * 2 - 1);
        it.up = std.normalize(d.vec3f(roll, 1, -0.2));
        it.velocity = d.vec2f();
        it.dry = 0;
        it.grown = 1;
        if (it.leap >= 1) {
          it.leap = 0;
          it.landed = 0;
          foamAt(it.p, tile);
        }
        boats.$[tile * BOATS + n] = Boat(it);
        continue;
      }

      // A stranded boat is put away, and set out again once the lake is back
      const home = mouthAt(std.clamp(it.p.x / 0.62, -1, 1), own.mood);
      const lost =
        own.mood > 0.3 &&
        own.spill < 0.02 &&
        std.dot(it.p, it.p) < 1 &&
        std.abs(it.p.y - home.y) > home.z + 0.09;
      const left = own.lift > 0.02 && std.dot(it.p, it.p) > 1;
      if (lost || left || it.dry > STRANDED) {
        it.grown = std.max(it.grown - STEP * 2.5, 0);
      } else {
        it.grown = std.min(it.grown + STEP * 2, 1);
      }
      if (it.grown <= 0) {
        const ready =
          own.mood > 0.2 && water.skinAt(berth.xy + d.vec2f(0, berth.z * 0.5), tile).y > 0.05;
        it.dry = 9;
        if (ready) {
          it.p = berth.xy + d.vec2f(0, berth.z * 0.5);
          it.velocity = d.vec2f();
          it.heading = d.vec2f(which * 2 - 1, 0.2);
          it.dry = 0;
          it.up = d.vec3f(0, 1, 0);
          it.grown = 0.001;
        }
      }
      boats.$[tile * BOATS + n] = Boat(it);
    }
  });
  const sailing = root.createComputePipeline({ compute: sail });

  return {
    drawings: [pines, houses, fleet],
    splashes,
    step(pass: TgpuComputePass) {
      sailing.with(pass).dispatchWorkgroups(FACES);
    },
  };
}

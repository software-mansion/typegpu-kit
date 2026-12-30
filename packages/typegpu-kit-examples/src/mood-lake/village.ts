import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { browAt, Face, FACES, mouthAt, type Faces } from './relief.ts';
import { boat, house, pine } from './shapes.ts';
import { createToy, Stand } from './toys.ts';
import { STEP, type Water } from './water.ts';

/** Pines along each brow, and boats on each mouth. */
const PINES = 6;
const BOATS = 2;
const FLEET = BOATS * FACES;
const BOAT_SIZE = 0.3;
/** Depth a boat needs to float, and seconds it lies dry before it is put away. */
const DRAUGHT = 0.02;
const STRANDED = 0.9;

const Boat = d.struct({
  p: d.vec2f,
  velocity: d.vec2f,
  heading: d.vec2f,
  /** From 0, put away, to 1. */
  grown: d.f32,
  dry: d.f32,
  up: d.vec3f,
  height: d.f32,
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
    Array.from({ length: FLEET }, () => ({
      p: d.vec2f(),
      velocity: d.vec2f(),
      heading: d.vec2f(1, 0),
      grown: 0,
      dry: 9,
      up: d.vec3f(0, 1, 0),
      height: 0,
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
      const size = (d.u32(i) % BOATS === 0 ? d.f32(1) : 0.72) * BOAT_SIZE;
      return Stand({
        position: placed(tile, it.p, it.height),
        size: d.vec3f(size * own.size * it.grown),
        forward: d.vec3f(it.heading.x, 0, it.heading.y),
        up: d.vec3f(it.up),
        tint: d.vec3f(1),
      });
    },
    gloss: 0.6,
  });

  const sail = tgpu.computeFn({
    workgroupSize: [1],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const tile = std.intdiv(gid.x, d.u32(BOATS));
    const own = Face(faces.$[tile]!);
    const it = Boat(boats.$[gid.x]!);
    const which = d.f32(gid.x % BOATS);

    // Boats tack to and fro between the corners of the mouth
    const t = std.sin(time.$ * 0.55 + which * 2.6 + d.f32(tile)) * 0.5;
    const course = mouthAt(t, own.mood);
    const berth = mouthAt((which - 0.5) * 0.9, own.mood);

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
      const apart = it.p - boats.$[tile * BOATS + ((gid.x + 1) % BOATS)]!.p;
      const gap = std.length(apart) + 1e-4;
      it.velocity += (apart / gap) * (STEP * 3 * std.smoothstep(0.34, 0.12, gap));
    } else {
      it.dry += STEP;
      it.velocity -= slope.xy * (STEP * 1.6 * std.step(0.0025, deep));
      it.velocity *= std.exp(-STEP * 5);
    }
    it.p += it.velocity * STEP;
    it.p = std.clamp(it.p, d.vec2f(-1.25, -1), d.vec2f(1.25, 1.5));

    const speed = std.length(it.velocity);
    if (speed > 0.015) {
      const turned = std.mix(it.heading, it.velocity / speed, std.min(STEP * (1 + speed * 8), 1));
      it.heading = turned / std.max(std.length(turned), 1e-3);
    }
    const tilt = floating ? slope.zw * 0.8 : slope.xy + d.vec2f(it.heading.y, -it.heading.x) * 0.45;
    const lean = std.clamp(tilt, d.vec2f(-0.5), d.vec2f(0.5));
    const rock = std.sin(time.$ * 2.3 + which * 2) * 0.06;
    const up = d.vec3f(-lean.x + rock * it.heading.y, 1, -lean.y - rock * it.heading.x);
    it.up = std.normalize(std.mix(it.up, std.normalize(up), 0.12));
    const lies = skin.x + std.max(deep, 0.022);
    it.height = std.mix(it.height, lies, std.select(d.f32(0.3), 1, it.grown < 0.02));

    // A stranded boat is put away, and set out again once the lake is back
    const home = mouthAt(std.clamp(it.p.x / 0.62, -1, 1), own.mood);
    const lost = own.mood > 0.3 && std.abs(it.p.y - home.y) > home.z + 0.09;
    if (lost || it.dry > STRANDED || it.p.y > 1.14) {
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
    boats.$[gid.x] = Boat(it);
  });
  const sailing = root.createComputePipeline({ compute: sail });

  return {
    drawings: [pines, houses, fleet],
    step(pass: TgpuComputePass) {
      sailing.with(pass).dispatchWorkgroups(FLEET);
    },
  };
}

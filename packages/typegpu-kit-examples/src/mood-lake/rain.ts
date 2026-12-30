import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Face, FACES, eyeAt, reliefAt, type Faces } from './relief.ts';
import { CORNER, type Water } from './water.ts';

export const DROPS = 110;
/** Half the width of the rain, in world units. */
export const WIDE = 0.44;
/** Seconds a drop takes from one fall to the next, of which it falls for the first part. */
export const PERIOD = 0.62;
export const FALLING = 0.55;
/** How far behind the place it rains on the cloud hangs, so that it hides no eyes. */
export const BEHIND = 0.36;
/** From a landed drop's middle to its edge, in a face's units, which are at least a few cells. */
const SPLASH = 0.042;
/** The share of a drop that stays on dry ground. */
const DRUNK = 0.005;
/** How much more an eye makes of a drop. */
const BRIMMING = 0.8;
/** Of every four drops over an eye, how many it draws, and how wide they fall in it. */
const DRAWN = 3;
const AIM = 0.1;
/** The most drops that land in one frame. */
const LANDED = 32;

export const Cloud = d.struct({
  /** Where it rains, in world units on the table's plane. */
  place: d.vec2f,
  /** Half the width of the rain. */
  radius: d.f32,
  /** The share of drops that fall. */
  pour: d.f32,
  /** Depth one drop leaves, at its middle. */
  drop: d.f32,
  /** Height of the cloud's belly. */
  height: d.f32,
  time: d.f32,
  /** Seconds since the last frame, for the drops that landed in them. */
  span: d.f32,
});

/** Where drop `k` lands in its fall number `turn`, from the cloud's middle, up to 1 away. */
export const scatter = (k: number, turn: number) => {
  'use gpu';
  randf.seed2(d.vec2f(d.f32(k) + 0.5, turn));
  return randf.inUnitCircle() * d.vec2f(1, 0.62);
};
/** How far drop `k` is through its period, plus the number of its fall. */
export const phaseOf = (k: number, time: number) => {
  'use gpu';
  return time / PERIOD + std.fract(d.f32(k) * 0.61803);
};

/** Rain whose every drop lands in the water, where and when the eye sees it land. */
export function createRain(root: TgpuRoot, faces: Faces, water: Water) {
  const cloud = root.createUniform(Cloud);
  const landed = root.createMutable(d.struct({ count: d.u32, places: d.arrayOf(d.vec2f, LANDED) }));

  /** Where drop `k` lands on the table in its fall number `turn`. Eyes under the cloud draw rain. */
  const placeOf = (k: number, turn: number) => {
    'use gpu';
    const sky = cloud.$;
    const off = scatter(k, turn);
    const side = (k & 4) === 0 ? d.f32(-1) : d.f32(1);
    if (k % 4 < DRAWN) {
      for (let tile = d.u32(0); tile < FACES; tile++) {
        const own = faces.$[tile]!;
        const eye = own.place + eyeAt(side, own.look) * own.size;
        if (std.distance(eye, sky.place) < sky.radius * 1.35) {
          return eye + off * (AIM * own.size);
        }
      }
    }
    return sky.place + off * sky.radius;
  };

  /** Lists the drops that landed since the last frame. */
  const list = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const sky = cloud.$;
    let count = d.u32(0);
    for (let k = d.u32(0); k < DROPS; k++) {
      if (d.f32(k) >= sky.pour * DROPS || count >= LANDED) break;
      const now = std.floor(phaseOf(k, sky.time) - FALLING);
      const before = std.floor(phaseOf(k, sky.time - sky.span) - FALLING);
      if (now === before) continue;
      landed.$.places[count] = placeOf(k, now);
      count += 1;
    }
    landed.$.count = count;
  });
  const listing = root.createComputePipeline({ compute: list });

  const reach = Math.max(SPLASH, water.cell * 3);
  /** Every cell takes its share of each of them, so none is lost where two splashes meet. */
  const land = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const count = landed.$.count;
    if (count === 0) return;
    const tile = water.tileOf(gid.z);
    const own = Face(faces.$[tile]!);
    const p = CORNER + (d.vec2f(gid.xy) + 0.5) * water.cell;
    const world = own.place + p * own.size;
    let sum = d.f32(0);
    for (let n = d.u32(0); n < count; n++) {
      const off = (landed.$.places[n]! - world) / (own.size * reach);
      sum += std.max(1 - std.dot(off, off), 0) ** 2;
    }
    if (sum <= 0) return;
    // Meadows drink most of a drop. Eyes and mouths keep it all
    const relief = reliefAt(p, own);
    const kept =
      std.mix(DRUNK, 1, std.smoothstep(0.1, 0.5, relief.mouth)) +
      std.smoothstep(0.35, 0.8, relief.eye) * BRIMMING;
    water.water.$[water.indexOf(d.vec2i(gid.xy), tile)]! += (sum * cloud.$.drop * kept) / own.size;
  });
  const landing = root.createComputePipeline({ compute: land });

  /** Fills eyes and mouths up to a share of their depth, as they are when the scene opens. */
  const Fill = d.struct({ eyes: d.vec4f, mouths: d.vec4f });
  const fill = root.createUniform(Fill);
  const pourIn = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = water.indexOf(d.vec2i(gid.xy), gid.z);
    const p = CORNER + (d.vec2f(gid.xy) + 0.5) * water.cell;
    const relief = reliefAt(p, Face(faces.$[gid.z]!));
    let level = d.f32(-1);
    if (relief.eye > 0.02) level = std.max(level, fill.$.eyes[gid.z]!);
    if (relief.lip < 0.06) level = std.max(level, fill.$.mouths[gid.z]!);
    water.water.$[i] = std.max(level - relief.height, 0);
  });
  const filling = root.createComputePipeline({ compute: pourIn });
  const groups = Math.ceil(water.cells / 8);

  return {
    cloud,
    fill,
    placeOf,
    /** Lands what fell since the last frame. */
    record(pass: TgpuComputePass) {
      listing.with(pass).dispatchWorkgroups(1);
      water.run(pass, landing);
    },
    /** Sets the water to the levels in `fill`. */
    flood(pass: TgpuComputePass) {
      filling.with(pass).dispatchWorkgroups(groups, groups, FACES);
    },
  };
}

export type Rain = ReturnType<typeof createRain>;

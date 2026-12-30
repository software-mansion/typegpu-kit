import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Face, FACES, reliefAt, type Faces } from './relief.ts';
import { CORNER, STEP, type Water } from './water.ts';

export const DROPS = 220;
/** Seconds a drop takes from one fall to the next, of which it falls for the first part. */
export const PERIOD = 0.62;
export const FALLING = 0.55;
/** Cells from a landed drop's middle to its edge. */
const SPLASH = 9;
/** The share of a drop that stays on dry ground. */
const DRUNK = 0.005;
/** How much more an eye makes of a drop. */
const BRIMMING = 1.5;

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
});

/** Rain whose every drop lands in the water, where and when the eye sees it land. */
export function createRain(root: TgpuRoot, faces: Faces, water: Water) {
  const cloud = root.createUniform(Cloud);

  /** Where drop `k` lands in its fall number `turn`, from the cloud's middle, up to 1 away. */
  const scatter = (k: number, turn: number) => {
    'use gpu';
    randf.seed2(d.vec2f(d.f32(k) + 0.5, turn));
    return randf.inUnitCircle() * d.vec2f(1, 0.62);
  };
  /** How far drop `k` is through its period, plus the number of its fall. */
  const phaseOf = (k: number, time: number) => {
    'use gpu';
    return time / PERIOD + std.fract(d.f32(k) * 0.61803);
  };

  const land = tgpu.computeFn({
    workgroupSize: [1],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const sky = cloud.$;
    if (d.f32(gid.x) >= sky.pour * DROPS) return;
    const now = phaseOf(gid.x, sky.time) - FALLING;
    const before = phaseOf(gid.x, sky.time - STEP) - FALLING;
    if (std.floor(now) === std.floor(before)) return;
    const world = sky.place + scatter(gid.x, std.floor(now)) * sky.radius;
    for (let tile = d.u32(0); tile < FACES; tile++) {
      const own = faces.$[tile]!;
      const at = d.vec2i(((world - own.place) / own.size - CORNER) / water.cell);
      const span = d.vec2f(SPLASH * water.cell + 1);
      const p = (world - own.place) / own.size;
      if (std.any(std.gt(std.abs(p), span))) continue;
      for (let y = -SPLASH; y <= SPLASH; y++) {
        for (let x = -SPLASH; x <= SPLASH; x++) {
          const cell = at + d.vec2i(x, y);
          if (cell.x < 0 || cell.y < 0 || cell.x >= water.cells || cell.y >= water.cells) continue;
          const away = std.length(d.vec2f(d.f32(x), d.f32(y))) / SPLASH;
          if (away >= 1) continue;
          // Meadows drink most of a drop. Eyes and mouths keep it all
          const relief = reliefAt(CORNER + (d.vec2f(cell) + 0.5) * water.cell, Face(own));
          const kept =
            std.mix(DRUNK, 1, std.smoothstep(0.1, 0.5, relief.mouth)) +
            std.smoothstep(0.35, 0.8, relief.eye) * BRIMMING;
          const i = water.indexOf(cell, tile);
          water.water.$[i]! += (sky.drop * kept / own.size) * (1 - away * away) ** 2;
        }
      }
    }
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
    scatter,
    phaseOf,
    record(pass: TgpuComputePass) {
      landing.with(pass).dispatchWorkgroups(DROPS);
    },
    /** Sets the water to the levels in `fill`. */
    flood(pass: TgpuComputePass) {
      filling.with(pass).dispatchWorkgroups(groups, groups, FACES);
    },
  };
}

export type Rain = ReturnType<typeof createRain>;

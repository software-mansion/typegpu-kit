// Where the pointer meets the land, followed down its ray on the GPU, and the marks it leaves there:
// the ring the brush paints within and the frame of the cell you point at

import { pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Grid } from './grid.ts';
import type { Ground } from './land.ts';
import type { Relief } from './relief.ts';
import type { Display } from './shown.ts';

/** Where the pointer's ray meets the land, in cells, now and a frame before. */
export const Hit = d.struct({
  before: d.vec2f,
  now: d.vec2f,
  on: d.u32,
  /** The lowest the land has been around the stroke, which holds no water above that. */
  rim: d.f32,
  /** The lowest it has been under the stroke, where water still found its way out. */
  low: d.f32,
});

const Ray = d.struct({
  origin: d.vec3f,
  /** 1 as the stroke starts, which comes from nowhere. */
  start: d.u32,
  direction: d.vec3f,
  /** 1 while a stroke goes on, which keeps to the land as it found it. */
  strokes: d.u32,
});

/** How wide the frame of the cell you point at is, in cells. */
const FRAME = 0.05;

export type Aim = ReturnType<typeof createAim>;

export function createAim(
  root: TgpuRoot,
  grid: Grid,
  land: Ground,
  relief: Relief,
  display: Display,
) {
  const { brush } = land;
  const ray = root.createUniform(Ray);
  const writing = land.aim.as('mutable');
  const aimed = land.aim.as('readonly');
  const { shown } = display;

  const cast = root
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        const half = d.f32(grid.now.$.size) / 2;
        let hit = d.vec3f(ray.$.origin);
        let found = false;
        let t = d.f32(0);
        for (let k = 0; k < 320; k++) {
          hit = ray.$.origin + ray.$.direction * t;
          const over = std.max(std.abs(hit.x), std.abs(hit.z)) < half;
          let top = d.f32(0);
          if (ray.$.strokes !== 0) top = land.heightAt(hit.xz + half);
          else {
            const there = relief.surfaceAt(hit.xz);
            top = std.max(there.x, there.w);
            if (over) top += shown.$[grid.indexOf(d.vec2i(std.floor(hit.xz + half)))].height;
          }
          const gap = hit.y - top;
          if (gap < 0.02) {
            found = over;
            break;
          }
          t += std.max(gap * 0.45, 0.04);
        }
        const next = Hit();
        next.on = std.select(d.u32(0), 1, found);
        next.now = hit.xz + half;
        next.before = d.vec2f(writing.$.now);
        if (ray.$.start !== 0 || writing.$.on === 0) next.before = d.vec2f(next.now);
        next.rim = std.select(writing.$.rim, d.f32(1e6), ray.$.start !== 0);
        next.low = std.select(writing.$.low, d.f32(1e6), ray.$.start !== 0);
        if (found && ray.$.strokes !== 0) {
          next.rim = std.min(next.rim, land.rimAt(next.now, d.f32(1)));
          next.low = std.min(next.low, land.lowAt(next.now));
        }
        writing.$ = Hit(next);
      }),
    })
    .$name('aim');

  return {
    /** How much of the brush's ring lies over a point of the world. */
    ringAt: (world: d.v2f) => {
      'use gpu';
      const away = std.distance(grid.cellsAt(world), aimed.$.now) - brush.$.radius;
      const pixel = std.max(std.fwidth(away), 1e-4);
      const line = std.saturate(1.5 - std.abs(away) / pixel);
      return line * brush.$.ring * d.f32(aimed.$.on);
    },

    /** How much of the frame of the cell you point at lies over a point of the world. */
    frameAt: (world: d.v2f) => {
      'use gpu';
      const at = grid.cellsAt(world);
      const pixel = std.max(std.length(std.fwidth(at)), 1e-4);
      const inner = at - std.floor(aimed.$.now) - 0.5;
      const rim = 0.5 - std.max(std.abs(inner.x), std.abs(inner.y));
      const line = std.saturate((FRAME - rim) / pixel + 1) * std.step(0, rim);
      return line * brush.$.frame * d.f32(aimed.$.on);
    },

    initAsync: () => pipelines.compile([cast]),

    /** Follows the pointer's ray down to the ground or the water, for the brush. */
    cast(pass: TgpuComputePass, along: d.InferInput<typeof Ray>) {
      ray.write(along);
      pass.setPipeline(cast);
      pass.dispatchWorkgroups(1);
    },
  };
}

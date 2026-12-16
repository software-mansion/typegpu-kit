// Where the pointer meets the land, followed down its ray on the GPU, and the marks it leaves there:
// the ring the brush paints within and the frame of the cell you point at

import { pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Grid } from './grid.ts';
import { SEA, type Ground } from './land.ts';
import type { Relief } from './relief.ts';
import type { Display } from './shown.ts';

export const Hit = d.struct({ before: d.vec2f, now: d.vec2f, on: d.u32, rim: d.f32 });

const Ray = d.struct({
  origin: d.vec3f,
  start: d.u32,
  direction: d.vec3f,
  strokes: d.u32,
});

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
        const half = d.f32(grid.now.$.size) * 0.5;
        let hit = d.vec3f(ray.$.origin);
        let hits = false;
        let t = d.f32(0);
        for (let k = 0; k < 320; k++) {
          hit = ray.$.origin + ray.$.direction * t;
          const over = std.max(std.abs(hit.x), std.abs(hit.z)) < half;
          const at = d.vec2i(std.floor(hit.xz + half));
          let top = d.f32(0);
          if (ray.$.strokes !== 0) top = land.dryAt(at);
          else {
            const s = relief.surfaceAt(hit.xz);
            top = std.max(s.x, s.w);
            if (over) top += shown.$[grid.indexOf(at)].height;
          }
          const gap = hit.y - top;
          if (gap < 0.02) {
            hits = over;
            break;
          }
          t += std.max(gap * 0.45, 0.04);
        }
        const now = hit.xz + half;
        const fresh = ray.$.start !== 0;
        const before = std.select(d.vec2f(writing.$.now), now, fresh || writing.$.on === 0);
        let rim = std.select(writing.$.rim, d.f32(1e6), fresh);
        if (hits && ray.$.strokes !== 0) {
          for (let y = -1; y <= 1; y++) {
            for (let x = -1; x <= 1; x++) {
              const p = d.vec2i(now + d.vec2f(d.f32(x), d.f32(y)) * (brush.$.radius * 0.75));
              rim = std.min(rim, std.select(d.f32(SEA), land.dryAt(p), grid.inside(p)));
            }
          }
        }
        writing.$ = Hit({ before, now, on: std.select(d.u32(0), 1, hits), rim });
      }),
    })
    .$name('aim');

  return {
    /** Brush ring and optional cell frame over a point of the world. */
    markAt: (world: d.v2f, framed: number) => {
      'use gpu';
      const at = grid.cellsAt(world);
      const away = std.distance(at, aimed.$.now) - brush.$.radius;
      const rw = std.max(std.fwidth(away), 1e-4);
      const ring = std.saturate(1.5 - std.abs(away) / rw) * brush.$.ring;
      const inner = std.abs(at - std.floor(aimed.$.now) - 0.5);
      const rim = 0.5 - std.max(inner.x, inner.y);
      const fw = std.max(std.length(std.fwidth(at)), 1e-4);
      const frame = std.saturate((0.05 - rim) / fw + 1) * std.step(0, rim) * brush.$.frame * framed;
      return std.max(ring, frame) * d.f32(aimed.$.on);
    },

    initAsync: () => pipelines.compile([cast]),

    cast(pass: TgpuComputePass, along: d.InferInput<typeof Ray>) {
      ray.write(along);
      pass.setPipeline(cast);
      pass.dispatchWorkgroups(1);
    },
  };
}

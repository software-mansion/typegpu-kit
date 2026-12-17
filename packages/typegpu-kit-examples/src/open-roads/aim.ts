// Where the pointer meets the land, followed down its ray on the GPU, and the ring/cell frame

import { pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { BOX9, type Grid } from './grid.ts';
import { SEA, type Ground } from './land.ts';
import type { Relief } from './relief.ts';
import type { Display } from './shown.ts';

export const Hit = d.struct({ before: d.vec2f, now: d.vec2f, on: d.u32, rim: d.f32 });
const Ray = d.struct({ origin: d.vec3f, start: d.u32, direction: d.vec3f, strokes: d.u32 });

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
          const s = relief.surfaceAt(hit.xz);
          let top = std.select(std.max(s.x, s.w), land.dryAt(at), ray.$.strokes !== 0);
          if (ray.$.strokes === 0 && over) top += shown.$[grid.indexOf(at)].height;
          if (hit.y - top < 0.02) {
            hits = over;
            break;
          }
          t += std.max((hit.y - top) * 0.45, 0.04);
        }
        const now = hit.xz + half;
        const fresh = ray.$.start !== 0;
        const before = std.select(d.vec2f(writing.$.now), now, fresh || writing.$.on === 0);
        let rim = std.select(writing.$.rim, d.f32(1e6), fresh);
        if (hits && ray.$.strokes !== 0) {
          for (const off of tgpu.unroll(BOX9)) {
            const p = d.vec2i(now + d.vec2f(off[0], off[1]) * (brush.$.radius * 0.75));
            rim = std.min(rim, std.select(d.f32(SEA), land.dryAt(p), grid.inside(p)));
          }
        }
        writing.$ = Hit({ before, now, on: std.select(d.u32(0), 1, hits), rim });
      }),
    })
    .$name('aim');

  return {
    markAt: (world: d.v2f, framed: number) => {
      'use gpu';
      const at = grid.cellsAt(world);
      const away = std.distance(at, aimed.$.now) - brush.$.radius;
      const ring =
        std.saturate(1.5 - std.abs(away) / std.max(std.fwidth(away), 1e-4)) * brush.$.ring;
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

// How full the last ring is and how fast the water runs, read back for the story and the sound

import { readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CORE, PERIOD } from './grid.ts';
import type { LandSurface } from './surface.ts';
import { DAM } from './water.ts';

const AROUND = 16;

export function createGauge(root: TgpuRoot, surface: LandSurface) {
  const reading = root.createBuffer(d.vec4f).$usage('storage');
  const written = reading.as('mutable');
  const measure = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      let depth = d.f32(0);
      let speed = d.f32(0);
      for (let i = 0; i < AROUND; i++) {
        const turn = (d.f32(i) / AROUND) * Math.PI * 2;
        const to = d.vec2f(std.cos(turn), std.sin(turn));
        const ring = surface.shapeAt(CORE + to * (PERIOD * 0.58));
        depth += std.max(0, ring.y - ring.x);
        for (let k = 1; k < 5; k++) {
          const there = surface.shapeAt(CORE + to * (PERIOD * 0.95 * d.f32(k)));
          speed += std.length(there.zw) * std.step(0.01, there.y - there.x);
        }
      }
      const gate = d.vec2f(Math.cos(DAM.angle), Math.sin(DAM.angle));
      const outer = surface.shapeAt(CORE + gate * (PERIOD * 1.75));
      written.$ = d.vec4f(depth / AROUND, speed / (AROUND * 4), outer.y - outer.x, 0);
    }),
  });
  const reader = readback.create(root, reading, { hz: 30 });
  return {
    prepare: (pass: TgpuComputePass) => measure.with(pass).dispatchWorkgroups(1),
    capture: reader.capture,
    /** Forgets the last print's water. */
    reset: () => reader.reset(),
    /**
     * The mean depth of the last ring in world units, the water's mean speed, and the depth that
     * leans on the dam from outside.
     */
    get latest() {
      const { x: depth, y: speed, z: outside } = reader.latest ?? { x: 0, y: 0, z: 0 };
      return { depth, speed, outside };
    },
  };
}

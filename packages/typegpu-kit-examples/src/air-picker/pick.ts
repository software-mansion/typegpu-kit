import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { createField } from './field.ts';
import { ramp } from './layout.ts';
import { GREEN } from './mix.ts';
import type { Sheet } from './sheet.ts';

/** Reads the colour under the dropper with the field's own shader, so the code is the pixel's. */
export function createPick(
  root: TgpuRoot,
  { seen }: ReturnType<typeof createField>,
  sheet: TgpuUniform<typeof Sheet>,
) {
  const buffer = root.createBuffer(d.vec4f).$usage('storage');
  const under = buffer.as('mutable');
  const picking = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      // While the last rim is green, the dropper is on it
      const color = std.saturate(seen(sheet.$.dropper, d.f32(1)));
      under.$ = d.vec4f(std.mix(color, GREEN, ramp(0.3, 0.9, sheet.$.green)), 1);
    }),
  });
  return {
    buffer,
    /** The colour under the dropper, linear. */
    picked: buffer.as('readonly'),
    record(pass: TgpuComputePass) {
      picking.with(pass).dispatchWorkgroups(1);
    },
  };
}

export type Pick = ReturnType<typeof createPick>;

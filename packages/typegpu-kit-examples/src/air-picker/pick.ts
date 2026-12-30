import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { createField } from './field.ts';
import { ramp } from './layout.ts';
import { GREEN } from './mix.ts';
import type { Sheet } from './sheet.ts';
import { BEADS } from './story.ts';

/**
 * Reads the colour under the dropper with the field's own shader, so the code is the pixel's, and
 * keeps the colour each bead left with.
 */
export function createPick(
  root: TgpuRoot,
  { seen }: ReturnType<typeof createField>,
  sheet: TgpuUniform<typeof Sheet>,
) {
  const buffer = root.createBuffer(d.arrayOf(d.vec4f, 1 + BEADS)).$usage('storage');
  const colors = buffer.as('mutable');
  const picking = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      // From the green rim until its bead lands, the loupe is the dropper and holds it
      const color = std.saturate(seen(sheet.$.dropper, d.f32(1)));
      colors.$[0] = d.vec4f(std.mix(color, GREEN, ramp(0.3, 0.9, sheet.$.held.w)), 1);
      for (let i = 0; i < BEADS; i++) {
        const taken = sheet.$.taken[i];
        if (taken.z > 0.5) {
          colors.$[i + 1] = d.vec4f(GREEN, 1);
          if (taken.w < 0.5) {
            colors.$[i + 1] = d.vec4f(std.saturate(seen(taken.xy, d.f32(1))), 1);
          }
        }
      }
    }),
  });
  return {
    buffer,
    /** The colour under the dropper, then each bead's, linear. */
    colors: buffer.as('readonly'),
    record(pass: TgpuComputePass) {
      picking.with(pass).dispatchWorkgroups(1);
    },
  };
}

export type Pick = ReturnType<typeof createPick>;

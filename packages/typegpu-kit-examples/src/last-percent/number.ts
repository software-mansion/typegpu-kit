// The charge painted on the wall: typeset into a texture the room's shader reads as paint

import { mipmaps, passes, targets, text, type Font, type Frame, type Scope } from '@typegpu/kit';
import { d, std } from 'typegpu';

const SIZE = { width: 1792, height: 512 };
/** Pixels per em of the digits and of the sign, and the pen's start. */
const EM = 540;
const SIGN = 250;
const LEFT = 24;
const TOP = 56;

/** Red, the paint. The texture spans `aspect` times its height. */
export function createNumber(root: Scope, font: Font) {
  const screen = targets.create(root, SIZE, {
    ink: { format: 'rgba8unorm', sampled: true, mips: 4 },
  });
  const pass = passes.create(root, { color: screen.ink });
  const label = text.create(root, font, {
    capacity: 2,
    length: 3,
    place: text.screen,
    shade: (glyph) => {
      'use gpu';
      return d.vec4f(std.saturate(glyph.distance + 0.5));
    },
  });
  pass.add(label.drawing);
  const smaller = mipmaps.create(root, screen.ink, { combine: mipmaps.mean });
  const view = screen.ink.output.createView(d.texture2d(d.f32));
  const sampler = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });
  let shown = -1;

  return {
    aspect: SIZE.width / SIZE.height,
    height: SIZE.height,
    /** Paint from 0 to 1 at `uv` of the texture, blurred by `level`. */
    paintAt: (uv: d.v2f, level: number) => {
      'use gpu';
      return std.textureSampleLevel(view.$, sampler.$, uv, level).x;
    },
    /** Typesets `value` when it changed. */
    record(frame: Frame, value: number) {
      if (value === shown) return;
      shown = value;
      const { width } = label.write(0, String(value), {
        em: EM,
        align: 'left',
        baseline: 'cap',
        tracking: -0.045,
      });
      label.write(1, '%', { em: SIGN, align: 'left', baseline: 'cap' });
      label.labels.patch({
        0: { position: [LEFT, TOP, 0] },
        1: { position: [LEFT + width + EM * 0.05, TOP, 0] },
      });
      pass.record(frame);
      smaller.record(frame);
    },
  };
}

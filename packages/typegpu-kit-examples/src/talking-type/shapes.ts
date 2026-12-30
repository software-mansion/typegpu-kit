import type { text } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { HELD, REACH, REGIONS } from './grid.ts';

/** How much of each region of its cell a letter inks, down its left and its right side. */
export const Shape = d.struct({ left: d.vec3f, right: d.vec3f });

/** Points tried across a region. */
const TRIES = 9;

/**
 * Measures every letter of the font once: the share of ink in the regions of its cell, each region
 * scaled so that the letter with the most ink there has 1.
 */
export function createShapes(root: TgpuRoot, { data, atlas }: text.Baked) {
  const { width } = data.atlas;
  /** Whether the atlas has ink at a texel: the middle of its three distances is past the edge. */
  const inked = (x: number, y: number) => {
    const at = (Math.floor(y) * width + Math.floor(x)) * 4;
    const [r, g, b] = [atlas[at]!, atlas[at + 1]!, atlas[at + 2]!];
    return Math.max(Math.min(r, g), Math.min(Math.max(r, g), b)) > 127;
  };
  const glyphs = [...Object.values(data.glyphs), data.missing];
  const shares = glyphs.map(({ plane, atlas: box, advance }) =>
    REGIONS.map((region) => {
      if (!plane || !box) return 0;
      let ink = 0;
      let tried = 0;
      for (let k = 0; k < TRIES * TRIES; k++) {
        const x = ((k % TRIES) / (TRIES - 1)) * 2 - 1;
        const y = (Math.floor(k / TRIES) / (TRIES - 1)) * 2 - 1;
        if (x * x + y * y > 1) continue;
        tried++;
        const u = (region.x + x * REACH + advance / 2 - plane[0]) / (plane[2] - plane[0]);
        const v = (plane[3] - (region.y + y * REACH + HELD)) / (plane[3] - plane[1]);
        if (u < 0 || u >= 1 || v < 0 || v >= 1) continue;
        if (inked(box[0] + u * (box[2] - box[0]), box[1] + v * (box[3] - box[1]))) ink++;
      }
      return ink / tried;
    }),
  );
  const most = REGIONS.map((_, r) => Math.max(...shares.map((share) => share[r]!)));
  return root.createReadonly(
    d.arrayOf(Shape, glyphs.length),
    shares.map((share) => {
      const [a, b, c, e, f, g] = share.map((ink, r) => ink / most[r]!);
      return { left: d.vec3f(a!, c!, f!), right: d.vec3f(b!, e!, g!) };
    }),
  );
}

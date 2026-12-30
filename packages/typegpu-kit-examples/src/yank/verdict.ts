// The verdict: how many still stand and how fast the hand was, lettered large on the backdrop, where
// the shadows fall across it

import { passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { PLAYERS } from './stage.ts';

/** The lettering's size in texels, and its lines: where each stands and how large it is. */
const SHEET = { width: 1200, height: 640 };
const LINES = [
  { y: 160, em: 380, ink: 1 },
  { y: 390, em: 92, ink: 0.9 },
  { y: 510, em: 92, ink: 0.9 },
] as const;
/** How dark the ink is over the backdrop's own light. */
const INK = 0.13;

const Place = d.struct({
  /** Where it starts from the top left, as a share of the picture, and its width as one. */
  corner: d.vec2f,
  wide: d.f32,
  /** How much of it shows. */
  share: d.f32,
});

export function createVerdict(root: TgpuRoot, font: Font) {
  const sheet = targets.create(root, SHEET, {
    ink: { format: 'rgba8unorm', sampled: true, storage: true },
  });
  const paint = passes.create(root, { color: sheet.ink, label: 'verdict' });
  const words = text.create(root, font, {
    capacity: LINES.length,
    length: 24,
    place: text.screen,
  });
  paint.add(words.drawing);
  LINES.forEach(({ y, ink }, k) => {
    words.labels.patch({ [k]: { position: [k === 0 ? 0 : 14, y, 0.5], color: [1, 1, 1, ink] } });
  });
  const place = root.createUniform(Place);
  const smooth = root.createSampler({ minFilter: 'linear', magFilter: 'linear' });
  let shown = '';

  return {
    /** The part to share with the pass that draws the backdrop. */
    sheet: sheet.ink,

    /** The backdrop's `light` at a pixel with the letters on it. */
    over: (light: d.v3f, pixel: d.v2f) => {
      'use gpu';
      const size = passes.viewport.$.size;
      const now = place.$;
      const wide = now.wide * size.x;
      const across =
        (pixel - now.corner * size) / d.vec2f(wide, wide * (SHEET.height / SHEET.width));
      const ink = std.textureSampleLevel(sheet.ink.$, smooth.$, across, 0).x;
      const inside = across.x > 0 && across.y > 0 && across.x < 1 && across.y < 1;
      return light * std.mix(1, INK, std.select(d.f32(0), ink * now.share, inside));
    },

    /** Writes the lines when they change. */
    write(frame: Frame, standing: number, speed: number, best: number) {
      const record = best > 0 ? `, best ${best.toFixed(1)}` : '';
      const next = `${standing}/${PLAYERS}|still standing|${speed.toFixed(1)} m/s${record}`;
      if (next === shown) return;
      shown = next;
      next
        .split('|')
        .forEach((line, k) =>
          words.write(k, line, { em: LINES[k]!.em, align: 'left', baseline: 'middle' }),
        );
      paint.record(frame);
    },
    /** Shows `share` of its ink, in a picture that is `tall` from 0 to 1. */
    show(share: number, tall: number) {
      place.write({
        corner: d.vec2f(0.055 + 0.025 * tall, 0.1 - 0.02 * tall),
        wide: 0.25 + 0.4 * tall,
        share,
      });
    },
  };
}

export type Verdict = ReturnType<typeof createVerdict>;

// The pet shop's paper tag beside the bowl: its words are set once into a texture

import { passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';

const PAGE = { width: 768, height: 480 };
/** Half the tag's size, in units of half its width, and its hole. */
const HALF = d.vec2f(1, PAGE.height / PAGE.width);
const HOLE = d.vec2f(-0.86, 0.46);
/** The infinity sign's rings: how far out and their radius. Its lines leave them as tangents. */
const LOOP = { out: 0.108, radius: 0.071 };
const CROSS = d.vec2f(
  Math.sqrt(1 - (LOOP.radius / LOOP.out) ** 2),
  LOOP.radius / LOOP.out,
);
const INK = d.vec3f(0.05, 0.12, 0.16);
const RED = d.vec3f(0.85, 0.09, 0.03);

export function createTag(root: TgpuRoot, font: Font) {
  const page = targets.create(root, PAGE, { ink: { format: 'rgba8unorm', sampled: true } });
  const words = text.create(root, font, { capacity: 3, length: 24, place: text.screen });
  const paint = passes.create(root, { color: page.ink });
  paint.add(words.drawing);
  words.write(0, '1 bowl,', { em: 128, align: 'left', tracking: -0.02 });
  words.write(1, 'goldfish', { em: 116, align: 'left', tracking: -0.02 });
  words.write(2, 'Bigger on the inside.', { em: 40, align: 'left' });
  words.labels.patch({
    0: { position: [96, 128, 0.5], color: [1, 1, 1, 1] },
    1: { position: [262, 258, 0.5], color: [1, 1, 1, 1] },
    2: { position: [100, 384, 0.5], color: [1, 1, 1, 1] },
  });
  const ink = page.ink.output.createView();
  const linear = root.createSampler({ minFilter: 'linear', magFilter: 'linear' });
  let set = false;

  return {
    /** Sets the words, before the first frame that shows them. */
    record(frame: Frame) {
      if (!set) paint.record(frame);
      set = true;
    },

    /** The tag over the table's `color`, at a point in units of half its width. */
    over: (color: d.v3f, at: d.v2f, pixel: number) => {
      'use gpu';
      const uv = d.vec2f(at.x, -at.y) / (HALF * 2) + 0.5;
      const letters = std.textureSampleLevel(ink.$, linear.$, uv, 0).x;
      const hole = 0.045 - std.distance(at, HOLE);
      const shade = std.smoothstep(
        0.07,
        -0.05,
        sdRoundedBox2d(at + d.vec2f(-0.035, 0.05), HALF, 0.07),
      );
      let result = color * (1 - shade * d.vec3f(0.42, 0.5, 0.52));
      // The figure eight on its side: two rings, and the lines that cross between them
      const eight = std.abs(at - d.vec2f(-0.562, -0.055));
      const past = std.dot(eight, CROSS) - Math.sqrt(LOOP.out ** 2 - LOOP.radius ** 2);
      const line = std.abs(eight.x * CROSS.y - eight.y * CROSS.x);
      const ring = std.abs(std.distance(eight, d.vec2f(LOOP.out, 0)) - LOOP.radius);
      const loop = std.select(ring, line, past < 0) - 0.023;
      let paper = d.vec3f(0.98, 0.95, 0.86) * (0.97 + 0.04 * at.y);
      paper = std.mix(paper, INK, letters);
      paper = std.mix(paper, RED, std.smoothstep(pixel, -pixel, loop));
      const cover = std.smoothstep(pixel, -pixel, std.max(sdRoundedBox2d(at, HALF, 0.07), hole));
      result = std.mix(result, paper, cover);
      return result;
    },
  };
}

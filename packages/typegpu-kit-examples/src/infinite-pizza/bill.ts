// The words: "∞ slices. $0.00 each." and the sum that never changes. The font has no ∞, so
// the sign is a distance of its own that the pizza's shader draws

import { text, type Font, type Surface } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

/** `∞` signs on the bill: the headline's, and the two of the sum. */
export const SIGNS = 3;

/** The sign's lobes: middles at ±`LOBE`, and radius. Its half width is 1. */
const LOBE = 0.54;
const ROUND = 0.34;
const STROKE = 0.105;
const LEAN = Math.asin(ROUND / LOBE);
const TOUCH = d.vec2f(Math.cos(LEAN), Math.sin(LEAN));
const RUN = Math.sqrt(LOBE * LOBE - ROUND * ROUND);

/** Distance to an `∞` two units wide: an arc round each lobe, and the lines that cross. */
export const infinity = (at: d.v2f) => {
  'use gpu';
  const p = std.abs(at);
  const line = std.length(p - TOUCH * std.clamp(std.dot(p, TOUCH), 0, RUN));
  const q = p - d.vec2f(LOBE, 0);
  const size = std.length(q);
  const arc = std.select(d.f32(9), std.abs(size - ROUND), q.x > -Math.sin(LEAN) * size);
  return std.min(line, arc) - STROKE;
};

/** The middle of the capitals over a baseline. */
const middle = (baseline: number, em: number) => baseline - em * 0.36;

const INK = d.vec4f(1, 0.89, 0.66, 1);
const [SLICES, PRICE, SUM, HINT] = [0, 1, 2, 3];

/** The letters, less the specks the font's sharp channels leave beside a `$` this large. */
const inked = (fragment: text.Fragment) => {
  'use gpu';
  const inside = std.min(fragment.distance, fragment.round + 1.5);
  const alpha = fragment.color.w * std.saturate(inside + 0.5);
  return d.vec4f(fragment.color.xyz * alpha, alpha);
};

export function createBill(root: TgpuRoot, font: Font, surface: Surface) {
  const words = text.create(root, font, {
    capacity: 4,
    length: 24,
    place: text.screen,
    shade: inked,
  });
  let laid = '';
  let eaten = 0;
  let centre = d.vec2f();
  let radius = 1;
  let signs = Array.from({ length: SIGNS }, () => d.vec4f(0, 0, 1, 0));

  /** Sets the page for the surface's size, in pixels, and the bill for what is eaten. */
  const lay = (outer: number) => {
    const { width, height, pixelRatio = 1 } = surface;
    const key = `${width} ${height} ${pixelRatio} ${eaten}`;
    if (key === laid) return;
    laid = key;
    const wide = width > height * 1.2;
    const write = (label: number, line: string, x: number, y: number, em: number, alpha = 1) => {
      const { width: run } = words.write(label, line, {
        em: em / pixelRatio,
        align: 'left',
        baseline: 'alphabetic',
        tracking: -0.02,
      });
      words.labels.patch({
        [label]: {
          position: d.vec3f(x / pixelRatio, y / pixelRatio, 0),
          color: d.vec4f(INK.xyz, alpha),
        },
      });
      return run * pixelRatio;
    };

    const full = wide
      ? Math.min(height * 0.465, width * 0.31)
      : Math.min(width * 0.47, height * 0.33);
    radius = full / outer;
    centre = wide
      ? d.vec2f(width - full - Math.max((height - 2 * full) / 2, width * 0.03), height / 2)
      : d.vec2f(width / 2, height * 0.6);
    const em = wide
      ? Math.min(width * 0.056, height * 0.12)
      : Math.min(width * 0.125, height * 0.075);
    const left = wide ? width * 0.055 : width * 0.07;
    const top = wide ? height / 2 - em * 0.75 : centre.y - full - em * 2.75;

    const big = em * 0.95;
    write(SLICES, 'slices.', left + big * 2.18, top, em);
    write(PRICE, '$0.00 each.', left, top + em * 1.12, em);
    const small = em * 0.9;
    const base = top + em * 2.55;
    const sign = small * 0.6;
    let x = left + sign * 2.25;
    const line = eaten > 0 ? `- ${eaten} =` : '';
    x += write(SUM, line, x, base, small) + sign * 0.25;
    write(HINT, eaten > 0 ? '' : 'Take one. Go on.', left, base, em * 0.6, 0.62);
    signs = [
      d.vec4f(left + big, middle(top, em), big, 1),
      d.vec4f(left + sign, middle(base, small), sign, eaten > 0 ? 1 : 0),
      d.vec4f(x + sign, middle(base, small), sign, eaten > 0 ? 1 : 0),
    ];
  };

  return {
    drawing: words.drawing,
    lay,
    take() {
      eaten++;
    },
    get eaten() {
      return eaten;
    },
    get centre() {
      return centre;
    },
    get radius() {
      return radius;
    },
    get signs() {
      return signs;
    },
  };
}

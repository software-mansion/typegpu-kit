import { sdRoundedBox2d, sdRoundedBox3d } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { ITEMS, Skin } from './props.ts';
import type { Look } from './shapes.ts';

/** Half the thickness of a slab of the page, and how far its buttons stand out of it. */
export const THICK = 0.3;
export const RAISED = 0.26;
/** Half the height of the big button of the footer, and of the buttons under the cookies. */
export const BIG = 0.98;
export const SMALL = 0.62;
/** The height of the footer's button over its middle, and of the banner's buttons under theirs. */
export const FOOTER_BUTTON = 0.35;
export const BANNER_BUTTONS = -0.85;
/** Metres between the two buttons of the banner. */
export const GAP = 0.35;

const PAPER = d.vec3f(0.85, 0.79, 0.66);
const CORAL = d.vec3f(0.88, 0.15, 0.06);
const NAVY = d.vec3f(0.03, 0.055, 0.11);

/** Metres over which what is printed on a slab fades at its edge, about a pixel. */
const EDGE = 0.018;

const slab = (p: d.v3f, half: d.v2f) => {
  'use gpu';
  return sdRoundedBox3d(p, d.vec3f(half, THICK), 0.2);
};
const button = (p: d.v3f, at: d.v2f, half: d.v2f, pressed: number) => {
  'use gpu';
  const q = p - d.vec3f(at, THICK + RAISED * (0.4 - pressed * 0.85));
  const flat = sdRoundedBox2d(q.xy, half, half.y);
  const deep = std.abs(q.z) - RAISED * 0.6;
  const w = std.max(d.vec2f(flat, deep) + 0.1, d.vec2f());
  return std.length(w) + std.min(std.max(flat + 0.1, deep + 0.1), 0) - 0.1;
};
/** What a slab is made of, lit from within a little, as a screen is. */
const printed = (color: d.v3f, gloss: number) => {
  'use gpu';
  return Skin({ color, gloss, glow: color * 0.17, alpha: 1 });
};
const cover = (gap: number) => {
  'use gpu';
  return std.saturate(0.5 - gap / EDGE);
};

/** An arrow that points up, 1 high. */
const arrow = (p: d.v2f) => {
  'use gpu';
  const q = d.vec2f(std.abs(p.x), p.y);
  const head = std.max(std.abs(q.x + q.y - 0.5) * Math.SQRT1_2 - 0.09, q.x - 0.4);
  const stem = std.max(q.x - 0.085, std.abs(q.y + 0.03) - 0.44);
  return std.min(head, stem);
};

/** `size` holds half the slab's width and height, and the button's middle and half its width. */
export const footer: Look = {
  label: 'footer',
  item: ITEMS.footer,
  bounds: d.vec3f(1, 1, 0.75),
  sized: 'flat',
  field: (p, pressed, size) => {
    'use gpu';
    return std.min(
      slab(p, size.xy),
      button(p, d.vec2f(size.z, FOOTER_BUTTON), d.vec2f(size.w, BIG), pressed),
    );
  },
  skin: (p, pressed, size) => {
    'use gpu';
    const at = p.xy - d.vec2f(size.z, FOOTER_BUTTON);
    if (
      button(p, d.vec2f(size.z, FOOTER_BUTTON), d.vec2f(size.w, BIG), pressed) < slab(p, size.xy)
    ) {
      const sign = cover(arrow((at + d.vec2f(size.w - 0.95, 0)) / 0.95) * 0.95);
      const front = std.step(THICK, p.z);
      return printed(std.mix(CORAL, d.vec3f(0.95, 0.9, 0.8), sign * front), d.f32(0.5));
    }
    const line = cover(std.abs(p.y + size.y - 1.05) - 0.018) * std.step(std.abs(p.x), size.x - 0.6);
    return printed(std.mix(PAPER, PAPER * 0.55, line), d.f32(0.08));
  },
};

/** The bar at the top of the page, with a pill at its right end. */
export const header: Look = {
  label: 'header',
  item: ITEMS.header,
  bounds: d.vec3f(1, 1, 0.6),
  sized: 'flat',
  field: (p, _pressed, size) => {
    'use gpu';
    return std.min(
      slab(p, size.xy),
      button(p, d.vec2f(size.z, 0), d.vec2f(size.w, 0.52), d.f32(0.4)),
    );
  },
  skin: (p, _pressed, size) => {
    'use gpu';
    const on = button(p, d.vec2f(size.z, 0), d.vec2f(size.w, 0.52), d.f32(0.4)) < slab(p, size.xy);
    return printed(std.select(PAPER, NAVY, on), std.select(d.f32(0.1), d.f32(0.5), on));
  },
};

/**
 * The cookie banner: the button that accepts, down as `pressed` nears 1, and beside it the one
 * that declines, down as it nears -1.
 */
export const banner: Look = {
  label: 'cookie banner',
  item: ITEMS.banner,
  bounds: d.vec3f(1, 1, 0.75),
  sized: 'flat',
  field: (p, pressed, size) => {
    'use gpu';
    const half = d.vec2f(size.w, SMALL);
    const yes = button(p, d.vec2f(size.z, BANNER_BUTTONS), half, std.max(pressed, 0));
    const no = button(
      p,
      d.vec2f(size.z + 2 * size.w + GAP, BANNER_BUTTONS),
      half,
      0.5 + 0.5 * std.max(-pressed, 0),
    );
    return std.min(slab(p, size.xy), std.min(yes, no));
  },
  skin: (p, pressed, size) => {
    'use gpu';
    const half = d.vec2f(size.w, SMALL);
    const yes = button(p, d.vec2f(size.z, BANNER_BUTTONS), half, std.max(pressed, 0));
    const no = button(
      p,
      d.vec2f(size.z + 2 * size.w + GAP, BANNER_BUTTONS),
      half,
      0.5 + 0.5 * std.max(-pressed, 0),
    );
    const base = slab(p, size.xy);
    let color = d.vec3f(PAPER);
    let gloss = d.f32(0.08);
    if (yes < base) {
      color = d.vec3f(CORAL);
      gloss = 0.5;
    } else if (no < base) {
      color = PAPER * 0.72;
      gloss = 0.3;
    }
    return printed(color, gloss);
  },
};

// What a slice looks like: cheese, sauce, cupped pepperoni and basil, as a colour, a slope to
// light and a gloss, all drawn in the slice's own hyperbolic lengths

import { srgbToLinear } from '@typegpu/color';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { CORNER, PRIME, ROOT2 } from './plane.ts';
import { offset, Spot } from './tiling.ts';

const color = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const MOZZARELLA = color(1, 0.87, 0.6);
const CHEESE = color(0.99, 0.69, 0.24);
const TOASTED = color(0.72, 0.31, 0.07);
const SAUCE = color(0.74, 0.13, 0.03);
const MEAT = color(0.76, 0.15, 0.08);
const FAT = color(0.93, 0.42, 0.25);
const CHAR = color(0.27, 0.05, 0.02);
const BASIL = color(0.17, 0.43, 0.08);
const VEIN = color(0.5, 0.68, 0.24);
/** A slice too small to see its toppings. */
const FAR_AWAY = color(0.93, 0.5, 0.17);

/** Pepperoni's radius, a leaf's half length and half width. */
const ROUND = 0.2;
const LEAF = d.vec2f(0.17, 0.085);

/** Middles of the slice's sides, and of the slice. */
const EIGHTH = Math.PI / 8;
const NEAR = Math.tanh(Math.acosh(1 + Math.SQRT2) / 4);
const FAR = 2 ** 0.25 - CORNER;
const at = (radius: number, angle: number) =>
  d.vec2f(radius * Math.cos(angle), radius * Math.sin(angle));
const MIDDLE = at(0.406, EIGHTH);
const SIDES = tgpu.const(d.arrayOf(d.vec2f, 3), [
  at(NEAR, 0),
  at(NEAR, 2 * EIGHTH),
  at(FAR, EIGHTH),
]);

export const Look = d.struct({
  color: d.vec3f,
  slope: d.vec2f,
  gloss: d.f32,
});

/** Starts the random numbers of a slice, side or corner from its place in the tiling. */
export const seed = (name: d.v3u) => {
  'use gpu';
  randf.seed3(d.vec3f(name % PRIME) / PRIME);
};

/** The name two slices share along their side `i`, a vector the side's mirror leaves alone. */
export const sideName = (spot: d.Infer<typeof Spot>, i: number) => {
  'use gpu';
  const weights = std.select(d.vec3u(1), d.vec3u(ROOT2), std.eq(d.vec3u(i), d.vec3u(0, 1, 2)));
  return (spot.c0 * weights.x + spot.c1 * weights.y + spot.c2 * weights.z) % PRIME;
};

const pepperoni = (look: d.Infer<typeof Look>, from: d.v2f, foot: number, grain: number) => {
  'use gpu';
  const r = std.length(from);
  const away = from / std.max(r, 1e-4);
  const wobble = ROUND * (1 + 0.05 * grain);
  const inside = std.smoothstep(foot, -foot, r - wobble);
  // Baked into the cheese, which darkens and oils round it
  const near = std.smoothstep(0.075, 0, r - wobble);
  let tint = look.color * std.mix(d.vec3f(1), d.vec3f(0.66, 0.36, 0.2), near * 0.8);
  let slope = d.vec2f(look.slope);
  const rim = std.smoothstep(0.55, 0.97, r / wobble);
  const meat = std.mix(
    std.mix(MEAT, FAT, std.smoothstep(0.1, 0.55, grain) * 0.75),
    CHAR,
    rim * rim * std.saturate(0.75 + grain * 0.7),
  );
  tint = std.mix(tint, meat, inside);
  const cup =
    away * (1.5 * rim * (1 - std.smoothstep(0.86, 1, r / wobble) * 2.2)) + look.slope * 0.35;
  slope = std.mix(slope, cup, inside);
  // Oil pools where the cup is deepest
  const gloss = std.mix(
    look.gloss + near * 0.3,
    0.5 + 0.7 * std.smoothstep(0.7, 0.2, r / wobble),
    inside,
  );
  return Look({ color: tint, slope, gloss });
};

const basil = (look: d.Infer<typeof Look>, from: d.v2f, angle: number, foot: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  const p = d.vec2f(from.x * c + from.y * s, from.y * c - from.x * s);
  const t = std.clamp(p.x / LEAF.x, -1, 1);
  // Widest a third of the way along, to a point
  const width = LEAF.y * (1 - t * t) * (1 - 0.35 * t);
  const edge = std.max(std.abs(p.y) - width, std.abs(p.x) - LEAF.x);
  const inside = std.smoothstep(foot, -foot, edge);
  const shade = std.smoothstep(0.05, 0, edge) * 0.55;
  const fold = std.smoothstep(0.012 + foot, 0.002, std.abs(p.y));
  const ribs = std.smoothstep(0.75, 1, std.cos((p.x - std.abs(p.y) * 0.9) * 150)) * 0.35;
  const green = std.mix(
    BASIL * (0.8 + 0.5 * std.saturate(p.y / LEAF.y + 0.4)),
    VEIN,
    std.max(fold, ribs) * 0.7,
  );
  const across = d.vec2f(-s, c) * (std.sign(p.y) * 0.75 * (1 - fold)) + d.vec2f(c, s) * (t * 0.5);
  return Look({
    color: std.mix(look.color * (1 - shade), green, inside),
    slope: std.mix(look.slope, across, inside),
    gloss: std.mix(look.gloss, 0.55, inside),
  });
};

/** A slice at `spot`, `foot` hyperbolic lengths a pixel and `inner` from its nearest side. */
export const slice = (spot: d.Infer<typeof Spot>, foot: number, inner: number) => {
  'use gpu';
  const name = (spot.c0 + spot.c1 + spot.c2) % PRIME;
  seed(name);
  const luck = d.vec4f(randf.sample(), randf.sample(), randf.sample(), randf.sample());
  const q = offset(spot.at, MIDDLE);
  const from = q + luck.xy * 40;

  const broad = perlin2d.sampleWithGradient(from * 3.4);
  const fine = perlin2d.sampleWithGradient(from * 11 + 7);
  const grain = perlin2d.sample(from * 26);
  const melt = broad.x + fine.x * 0.35;
  let tint = std.mix(CHEESE, MOZZARELLA, std.smoothstep(-0.05, 0.3, melt));
  tint = std.mix(tint, SAUCE, std.smoothstep(-0.2, -0.52, melt) * 0.85);
  // Blisters brown where the cheese stands highest
  tint = std.mix(tint, TOASTED, std.smoothstep(0.22, 0.5, fine.x + broad.x * 0.35) * 0.8);
  tint = std.mix(SAUCE, tint, std.smoothstep(0.015, 0.085, inner + grain * 0.03));
  let look = Look({
    color: tint * (1 + grain * 0.12),
    slope: broad.yz * 0.32 + fine.yz * 0.26,
    gloss: 0.42 + 0.3 * std.smoothstep(0, 0.3, melt),
  });

  const heart = MIDDLE + (luck.zw - 0.5) * 0.09;
  if (luck.x < 0.62) {
    look = pepperoni(look, offset(spot.at, heart), foot, grain * 1.4 + fine.x);
  } else {
    look = basil(look, offset(spot.at, heart), luck.y * 6.28, foot);
    look = basil(look, offset(spot.at, heart * 1.12), luck.y * 6.28 + 2.1, foot);
  }
  for (const i of tgpu.unroll([0, 1, 2])) {
    // Halves on two slices, so the cut goes through the pepperoni as a cutter does
    seed(sideName(spot, i));
    if (randf.sample() < 0.66) {
      look = pepperoni(look, offset(spot.at, SIDES.$[i]), foot, grain * 1.4 + fine.x);
    }
  }
  const small = std.smoothstep(0.07, 0.3, foot);
  look.color = std.mix(look.color, FAR_AWAY, small);
  look.slope *= 1 - small;
  look.gloss *= 1 - small * 0.8;
  return look;
};

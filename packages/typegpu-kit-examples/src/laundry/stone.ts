// How everything that is not cloth is painted: plaster, slats, tiles, leaves, fur and lived-in rooms

import { instances, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std } from 'typegpu';

/** What `Stone` paints a thing as. */
export const FINISH = {
  plain: 0,
  plaster: 1,
  slats: 2,
  tile: 3,
  leaf: 4,
  glass: 5,
  fur: 6,
  roof: 7,
} as const;

/** A number from -1 to 1 for each place a thing can stand. */
const own = (at: d.v3f) => {
  'use gpu';
  return perlin2d.sample(at.zy * 7.3 + at.x);
};

/** The light of a papered room behind a window, seen along `view` through a wall that faces `out`. */
const roomBehind = (from: d.v3f, view: d.v3f, out: number) => {
  'use gpu';
  const toward = view * -1;
  const deep = 2.4 / std.max(std.abs(toward.x), 1e-3);
  const beside =
    (std.sign(toward.z) * 1.15 - from.z) /
    std.select(d.f32(1e-3), toward.z, std.abs(toward.z) > 1e-3);
  const level = std.select(d.f32(-1.15), d.f32(1.05), toward.y > 0);
  const above = (level - from.y) / std.select(d.f32(1e-3), toward.y, std.abs(toward.y) > 1e-3);
  const long = std.min(deep, std.min(beside, above));
  const at = from + toward * long;
  let paint = d.vec3f(0.62, 0.36, 0.2);
  if (long === above) {
    paint = std.select(d.vec3f(0.3, 0.13, 0.07), d.vec3f(0.6, 0.48, 0.34), toward.y > 0);
  } else {
    const along = std.select(at.x, at.z, long === deep);
    paint *= 0.8 + 0.2 * std.step(0.5, std.fract(along / 0.16));
    const frame = std.max(std.abs(along - 0.1) - 0.26, std.abs(at.y - 0.15) - 0.2);
    paint = std.mix(paint, d.vec3f(0.75, 0.6, 0.4), std.step(frame, 0));
    paint = std.mix(paint, d.vec3f(0.12, 0.3, 0.34), std.step(frame, -0.035));
  }
  const inward = std.max(-at.x * std.sign(out), 0);
  return paint * (0.05 + 0.34 * std.exp(-inward * 1.2));
};

/** Houses, trims and pots, painted by their finish from where they stand. */
export const Stone = instances.define('Stone', {
  host: { finish: d.f32 },
  material: (pixel, base) => {
    'use gpu';
    const p = pixel.point.position;
    const n = pixel.point.normal;
    const finish = pixel.instance.finish;
    const made = shading.Material(base);
    // The wall seen face on, along whichever way it runs
    const flat = std.select(d.vec2f(p.x, p.y), d.vec2f(p.z, p.y), std.abs(n.x) > 0.5);
    const blotch = perlin2d.sample(flat * 0.55 + 3) + perlin2d.sample(flat * 1.7) * 0.6;
    const speck = perlin2d.sample(flat * 9) * 0.5 + perlin2d.sample(flat * 31) * 0.4;
    const streak = perlin2d.sample(d.vec2f(flat.x * 5.5, flat.y * 0.35 + 9));

    const near = std.saturate(1.4 - std.fwidth(p.y) * 30);
    const sharp = std.saturate(1.6 - std.fwidth(p.x) * 9);

    if (finish === FINISH.plaster) {
      // Washed out by the rain below the eaves, and patched where the plaster came off
      let coat = base.color * (1 + blotch * 0.16 + speck * 0.07);
      coat *= 1 - std.saturate(streak * 0.9 - 0.1) * 0.24;
      const bare = std.smoothstep(0.62, 0.68, blotch + speck * 0.35);
      const brick = std.step(0.12, std.fract(flat.y / 0.085)) * 0.35 + 0.65;
      coat = std.mix(coat, d.vec3f(0.42, 0.21, 0.13) * brick, bare * 0.75);
      made.color = d.vec3f(coat);
    } else if (finish === FINISH.slats) {
      const line = std.fract(p.y / 0.052);
      const gap = std.smoothstep(0.02, 0.12, line) * (1 - std.smoothstep(0.75, 0.98, line) * 0.6);
      made.color = base.color * (std.mix(0.75, gap, near) * (1 + speck * 0.2));
    } else if (finish === FINISH.tile) {
      made.color = base.color * (1 + own(pixel.instance.position) * 0.75 + speck * 0.25);
    } else if (finish === FINISH.leaf) {
      made.color = base.color * (1 + speck * 0.7 + std.saturate(n.y) * 0.25);
      // Leaves let the low sun through
      const past = std.saturate(-std.dot(n, shading.towardsSun()));
      made.emission = base.color * d.vec3f(1.3, 1.35, 0.4) * past * 0.8;
    } else if (finish === FINISH.fur) {
      // The ends of the hairs catch a sun behind them
      const rim = (1 - std.saturate(std.dot(n, pixel.point.view))) ** 2.2;
      const behind = std.saturate(0.35 - std.dot(pixel.point.view, shading.towardsSun()));
      made.color = base.color * (1 + speck * 0.25);
      made.emission = (base.color + 0.08) * d.vec3f(2.6, 1.9, 1.1) * (rim * behind);
    } else if (finish === FINISH.roof) {
      // Rows of half-round tiles down the slope, each its own shade of clay
      const rib = std.abs(std.fract(p.x / 0.3) - 0.5) * 2;
      const clay = perlin2d.sample(
        d.vec2f(std.floor(p.x / 0.3) * 1.7, std.floor(p.z / 0.34) * 2.3),
      );
      const lap = std.smoothstep(0.7, 1, std.fract(p.z / 0.34)) * 0.3 * sharp;
      made.color = base.color * ((0.45 + rib * 0.75) * (1 + clay * 0.5 - lap));
    } else if (finish === FINISH.glass) {
      const room = roomBehind(p - pixel.instance.position, pixel.point.view, n.x);
      made.color = d.vec3f(0.02);
      made.emission = room * (1 + own(pixel.instance.position) * 0.5);
    }
    return made;
  },
});

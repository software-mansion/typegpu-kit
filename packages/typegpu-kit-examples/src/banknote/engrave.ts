// Engraved lines: level sets of a field, a constant width apart on screen however near the eye is

import { d, std, tgpu } from 'typegpu';

/** How much of a pixel an edge covers, `inside` pixels in from it. */
export const cover = tgpu.fn(
  [d.f32],
  d.f32,
)((inside) => {
  'use gpu';
  return std.saturate(inside + 0.5);
});

/** Coverage of a line `half` pixels to each side, at `away` pixels from its middle. */
export const stroke = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((away, half) => {
  'use gpu';
  // A line thinner than a pixel prints lighter instead of breaking up
  return std.min(cover(half - away), std.saturate(half * 2));
});

/** Ink over ink: the share of paper either covers. */
export const over = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((a, b) => {
  'use gpu';
  return a + b - a * b;
});

/**
 * One family of hatches: the level sets of `field`, inked over the share `tone` of the paper.
 *
 * The lines belong to the field, so they stay on whatever carries it. Their period is a power of
 * two of the field's units, the one that puts them about `spacing` pixels apart. As the surface
 * nears, every gap opens and a line is born in its middle, a point first and then as broad as its
 * neighbours. The two share the ink so that the tone holds all the way.
 *
 * `perPixel` is how much the field changes from a pixel to the next.
 */
export const hatch = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((field, perPixel, spacing, tone) => {
  'use gpu';
  const level = std.log2(std.max(perPixel * spacing, 1e-7));
  const whole = std.floor(level);
  // 0 where the young lines are as broad as the old, 1 where they vanish
  const waning = std.smoothstep(0.1, 1, level - whole);
  const period = std.exp2(whole);
  const at = field / period;
  const pixels = period / std.max(perPixel, 1e-7);
  const old = std.abs(at - 2 * std.round(at * 0.5));
  const half = std.saturate(tone) / (2 - waning);
  // Added, as in a full tone the two meet within a pixel
  return std.min(
    stroke(old * pixels, half * pixels) + stroke((1 - old) * pixels, half * (1 - waning) * pixels),
    1,
  );
});

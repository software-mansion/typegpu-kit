import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { APP, CHAT, PHOTO, SCREENSHOT, VIDEO, VOICE } from './files.ts';

/** How much of a pixel lies within an outline `distance` away. */
export const cover = (distance: number, pixel: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / pixel);
};

/** How much of a kind's white glyph covers a point in the file's own frame. */
export const glyph = (q: d.v2f, kind: number, seed: number, w: number) => {
  'use gpu';
  if (kind === PHOTO) {
    const inset = cover(sdRoundedBox2d(q, d.vec2f(0.84, 0.62), 0.09), w);
    const sun = cover(std.distance(q, d.vec2f(0.42, -0.26)) - 0.16, w);
    const hills = std.max(q.y * -1 - 0.62 + std.abs(q.x + 0.3) * 0.95 + 0.42, q.y - 0.62);
    const hill = std.max(q.y * -1 + 0.02 + std.abs(q.x - 0.4) * 0.9, q.y - 0.62);
    return inset * std.max(0.3, std.max(sun, cover(std.min(hills, hill), w)));
  }
  if (kind === APP) {
    if (seed < 0.4) {
      const c = std.abs(q) - 0.29;
      return cover(sdRoundedBox2d(c, d.vec2f(0.19), 0.08), w);
    }
    if (seed < 0.7) return cover(std.abs(std.length(q) - 0.42) - 0.12, w);
    const c = std.abs(q);
    const plus = std.min(
      sdRoundedBox2d(c, d.vec2f(0.52, 0.13), 0.12),
      sdRoundedBox2d(c, d.vec2f(0.13, 0.52), 0.12),
    );
    return cover(plus, w);
  }
  if (kind === VIDEO) {
    const tip = std.max(std.abs(q.y) * 0.86 + q.x * 0.5 - 0.2, -q.x - 0.26);
    return cover(tip - 0.06, w);
  }
  if (kind === SCREENSHOT) {
    const screen = cover(sdRoundedBox2d(q, d.vec2f(0.46, 1.0), 0.1), w) * 0.32;
    const row = d.vec2f(q.x + 0.06, std.fract((q.y + 0.55) / 0.36) * 0.36 - 0.18);
    const line = cover(sdRoundedBox2d(row, d.vec2f(0.28, 0.065), 0.06), w);
    const rows = std.step(-0.55, q.y) * std.step(q.y, 0.52);
    const notch = cover(sdRoundedBox2d(q + d.vec2f(0, 0.8), d.vec2f(0.16, 0.05), 0.05), w);
    return std.max(screen, std.max(line * rows, notch));
  }
  if (kind === VOICE) {
    const column = std.clamp(std.floor(q.x / 0.24 + 0.5), -4, 4);
    const tall = 0.1 + 0.2 * std.abs(std.sin(column * 1.9 + seed * 20));
    return cover(sdRoundedBox2d(q - d.vec2f(column * 0.24, 0), d.vec2f(0.06, tall), 0.06), w);
  }
  if (kind === CHAT) {
    const column = std.clamp(std.floor(q.x / 0.46 + 0.5), -1, 1);
    return cover(std.length(q - d.vec2f(column * 0.46, 0)) - 0.15, w);
  }
  return d.f32(0);
};

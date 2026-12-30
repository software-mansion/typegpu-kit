import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { ramp } from './layout.ts';
import type { Mix } from './mix.ts';
import type { Sheet } from './sheet.ts';

/** The poster's horizon, and where its stripes end, as shares of its height. */
export const SHORE = 0.71;
const STRIPES = 4;
/** Stripes grow by 1, 2, 3 and 5, the last to the foot. */
const ENDS = tgpu.const(d.arrayOf(d.f32, STRIPES), [1 / 11, 3 / 11, 6 / 11, 1]);
const COLORS = tgpu.const(d.arrayOf(d.u32, STRIPES), [2, 1, 3, 4]);

/** The poster: a geometric sun that sets with the real one, in the five colours of the sky. */
export function createPoster(mix: Mix, sheet: TgpuUniform<typeof Sheet>) {
  const mixed = mix.mixed;

  return (p: d.v2f) => {
    'use gpu';
    const size = sheet.$.poster.zw;
    const shore = size.y * SHORE;
    const high = std.saturate(sheet.$.rise / 0.5);
    const radius = std.min(size.x * 0.265, size.y * 0.24) * std.mix(d.f32(1), 0.8, high);
    // Whole over its reflection by day; then both sink towards the shore and close like a lens
    const sunk = 1 - std.saturate(sheet.$.rim * 0.42);
    const middle = d.vec2f(size.x * 0.64, shore + radius * sunk * 1.01);
    const px = 0.6 / sheet.$.unit;

    const glow = mixed.$.palette[3].xyz;
    if (p.y < shore) {
      const disc = ramp(px, -px, std.length(p - middle) - radius);
      return std.mix(mixed.$.palette[0].xyz, glow, disc);
    }
    const down = (p.y - shore) / (size.y - shore);
    let color = d.vec3f(mixed.$.palette[4].xyz);
    let top = d.f32(0);
    for (let i = 0; i < STRIPES; i++) {
      const end = ENDS.$[i];
      if (down >= top && down < end) {
        const ground = mixed.$.palette[COLORS.$[i]].xyz;
        const mirrored = d.vec2f(p.x, 2 * shore - p.y);
        const disc = ramp(px, -px, std.length(mirrored - middle) - radius);
        // The stripe in the sun's own colour takes the sky's instead
        const other = std.select(glow, mixed.$.palette[0].xyz, COLORS.$[i] === 3);
        const share = std.select(disc, 0, i === STRIPES - 1);
        color = std.mix(ground, other, share);
      }
      top = end;
    }
    return color;
  };
}

import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { ramp } from './layout.ts';
import type { Mix } from './mix.ts';
import type { Sheet } from './sheet.ts';

/** The poster's horizon, and where its stripes end, as shares of its height. */
export const SHORE = 0.7;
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
    const radius = std.min(size.x * 0.315, size.y * 0.3);
    const high = std.saturate(sheet.$.rise / 0.62);
    const sunk = std.saturate(sheet.$.rise / -0.03);
    const y = shore - radius * (std.mix(d.f32(-0.02), 0.34, high) - sunk * 1.1);
    const middle = d.vec2f(size.x - radius * 1.16, y);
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
        const drift = std.sin(sheet.$.time * 0.7 + d.f32(i) * 1.9) * (4 + d.f32(i) * 5);
        const mirrored = d.vec2f(p.x - drift, 2 * shore - p.y);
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

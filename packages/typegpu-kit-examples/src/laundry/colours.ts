import { srgbToLinear } from '@typegpu/color';
import { d } from 'typegpu';

/** A colour written as `#rrggbb`, in linear light. */
export function hexToLinearRgb(hex: string): d.v3f {
  const bits = Number.parseInt(hex.slice(1), 16);
  return srgbToLinear(
    d.vec3f(((bits >> 16) & 255) / 255, ((bits >> 8) & 255) / 255, (bits & 255) / 255),
  );
}

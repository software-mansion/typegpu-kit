// Shading with a share of the sun that the caller already knows, so that a pixel which needs that
// share for more than its shading reads the shadow map once

import { shading, type materials } from '@typegpu/kit';
import type { d } from 'typegpu';

/** Light that a surface gives back, with `share` of the sun on it. */
export const sunlit = (
  material: ReturnType<typeof materials.matte>,
  point: d.InferGPU<typeof shading.Point>,
  share: number,
) => {
  'use gpu';
  const env = shading.settings();
  const radiance = env.sunColor * (env.sunIntensity * share);
  return (
    shading.ambient.$(material, point) +
    shading.reflect.$(material, point, env.sunDirection, radiance)
  );
};

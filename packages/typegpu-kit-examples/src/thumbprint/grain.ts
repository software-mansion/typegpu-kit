// One tile of noise that every surface reads: broad patches, fine grit, and the water's ripples

import { images, mipmaps } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

const TEXELS = 512;
const LATTICE = 8;

const octaves = (at: d.v2f, count: number, keep: number) => {
  'use gpu';
  let p = d.vec2f(at);
  let sum = d.f32(0);
  let weight = d.f32(1);
  for (let i = 0; i < count; i++) {
    sum += perlin2d.sample(p) * weight;
    p = p * 2 + 0.37;
    weight *= keep;
  }
  return sum;
};

export function createGrain(root: TgpuRoot) {
  const tile = root
    .createTexture({ size: [TEXELS, TEXELS], format: 'rgba16float', mipLevelCount: 10 })
    .$usage('sampled', 'storage');
  const view = tile.createView(d.texture2d(d.f32));
  const tiling = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    maxAnisotropy: 4,
  });
  const lattice = perlin2d.staticCache({ root, size: d.vec2u(LATTICE, LATTICE) });
  const levels = mipmaps.create(root, { output: tile }, { combine: mipmaps.mean });

  const ripple = (at: d.v2f) => {
    'use gpu';
    const bent = at + octaves(at + 3.3, 2, 0.5) * 0.35;
    return 1 - std.abs(octaves(bent * 2, 3, 0.5)) * 1.6;
  };
  const texel = (uv: d.v2f) => {
    'use gpu';
    const at = uv * LATTICE;
    const broad = octaves(at, 5, 0.5);
    const grit = octaves(at * 8 + 5.1, 4, 0.6);
    const step = 0.03;
    const here = ripple(at);
    const slope = d.vec2f(
      ripple(at + d.vec2f(step, 0)) - here,
      ripple(at + d.vec2f(0, step)) - here,
    ) / step;
    return d.vec4f(broad, grit, slope);
  };
  const bake = images.baker(root, tile, { texel: tgpu.fn(texel).pipe(lattice.inject()) });

  return {
    /** Broad noise, grit and ripple slopes, `per` world units to a tile. */
    at: (p: d.v2f, per: number, dx: d.v2f, dy: d.v2f) => {
      'use gpu';
      return std.textureSampleGrad(view.$, tiling.$, p / per, dx / per, dy / per);
    },
    bake(pass: TgpuComputePass) {
      bake.record(pass);
      levels.record(pass);
    },
  };
}
export type Grain = ReturnType<typeof createGrain>;

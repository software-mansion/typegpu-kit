import { perlin2d, randf } from '@typegpu/noise';
import { mipmaps } from '@typegpu/kit';
import { d, std, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { gridKernel } from './stone.ts';

const SIZE = 512;
/** Noise cells across the tile, where the noise repeats. */
const CELLS = 16;

/**
 * A tile of noise the shaders sample instead of computing it: the slopes of a rippled surface, its
 * height, and grains.
 */
export function createGrain(root: TgpuRoot) {
  const texture = root
    .createTexture({ size: [SIZE, SIZE], format: 'rgba16float', mipLevelCount: 8 })
    .$usage('storage', 'sampled');
  const writing = texture.createView(d.textureStorage2d('rgba16float'), { mipLevelCount: 1 });
  const reading = texture.createView(d.texture2d(d.f32));
  const wrap = root.createSampler({
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 4,
  });

  const bake = gridKernel(function bake({ gid }) {
    'use gpu';
    const p = ((d.vec2f(gid.xy) + 0.5) / SIZE) * CELLS;
    const low = perlin2d.sampleWithGradient(p);
    const high = perlin2d.sampleWithGradient(p * 2 + 0.5);
    const fine = perlin2d.sampleWithGradient(p * 4 + 0.25);
    const slopes = low.yz + high.yz * 0.9 + fine.yz * 0.7;
    const height = low.x + high.x * 0.5 + fine.x * 0.25;
    randf.seed2(d.vec2f(gid.xy));
    const speck = randf.sample();
    const clump = perlin2d.sample(p * 8);
    std.textureStore(
      writing.$,
      gid.xy,
      d.vec4f(slopes * 0.5, height, speck * 0.5 + 0.25 + clump * 0.35),
    );
  });
  const noise = perlin2d.staticCache({ root, size: d.vec2u(CELLS, CELLS) });
  const kernel = root.pipe(noise.inject()).createComputePipeline({ compute: bake });

  const levels = mipmaps.create(root, { output: texture }, { combine: mipmaps.mean });

  return {
    /** Slopes, height and grain at `uv` in tiles. Take `level` from the pixel's footprint. */
    at: (uv: d.v2f, level: number) => {
      'use gpu';
      return std.textureSampleLevel(reading.$, wrap.$, uv, d.f32(level));
    },
    /** Records the kernel that fills the tile, and its mip levels. */
    record(encoder: TgpuCommandEncoder) {
      kernel.with(encoder).dispatchWorkgroups(SIZE / 8, SIZE / 8);
      levels.record(encoder);
    },
  };
}

export type Grain = ReturnType<typeof createGrain>;

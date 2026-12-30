import { mipmaps, type Scope } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass } from 'typegpu';

/** Texels on a side of the tiling noise, its lattice cells at the first octave, and octaves. */
const SIZE = 1024;
const CELLS = 8;
const OCTAVES = 6;
const TILE = 8;

/**
 * Tiling noise that draws the whole planet: continents, clouds, city webs and waves are its
 * channels read at different scales. x and y are soft fractals, z is ridged, w is fine.
 */
export function createNoise(root: Scope) {
  const texture = root
    .createTexture({ size: [SIZE, SIZE], format: 'rgba16float', mipLevelCount: 10 })
    .$usage('sampled', 'storage');
  const into = texture.createView(d.textureStorage2d('rgba16float', 'write-only'), {
    baseMipLevel: 0,
    mipLevelCount: 1,
  });
  const view = texture.createView(d.texture2d(d.f32));
  const wrapped = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    maxAnisotropy: 8,
  });
  const cache = perlin3d.staticCache({ root, size: d.vec3u(CELLS, CELLS, 64) });

  const bake = tgpu.computeFn({
    workgroupSize: [TILE, TILE],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const p = ((d.vec2f(gid.xy) + 0.5) / SIZE) * CELLS;
    let sum = d.vec4f();
    let share = d.f32(0.5);
    let scale = d.f32(1);
    for (let i = 0; i < OCTAVES; i++) {
      const layer = d.f32(i) * 8 + 0.5;
      const a = perlin3d.sample(d.vec3f(p * scale, layer));
      const b = perlin3d.sample(d.vec3f(p * scale, layer + 2.3));
      const c = perlin3d.sample(d.vec3f(p * scale, layer + 4.1));
      const e = perlin3d.sample(d.vec3f(p * scale * 4, layer + 6.2));
      sum += d.vec4f(a, b, 0.5 - std.abs(c) * 1.6, e) * share;
      share *= 0.52;
      scale *= 2;
    }
    std.textureStore(into.$, gid.xy, sum * d.vec4f(1.6, 1.6, 1, 1.6));
  });
  const pipeline = root.pipe(cache.inject()).createComputePipeline({ compute: bake });
  const levels = mipmaps.create(root, { output: texture }, { combine: mipmaps.mean });

  return {
    /** The noise around `at`, in tiles, at a mip level. */
    level: tgpu.fn(
      [d.vec2f, d.f32],
      d.vec4f,
    )((at, level) => {
      'use gpu';
      return std.textureSampleLevel(view.$, wrapped.$, at, level);
    }),
    /** Records the noise and its mip levels, once. */
    bake(pass: TgpuComputePass) {
      pipeline.with(pass).dispatchWorkgroups(SIZE / TILE, SIZE / TILE);
      levels.record(pass);
    },
  };
}

export type Noise = ReturnType<typeof createNoise>;

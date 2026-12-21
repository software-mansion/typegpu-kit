import { pipelines } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { dispatch, groups, kernel } from './cells.ts';

const SIZE = 64;

/**
 * Periodic 64³ domain-warped 3D Perlin displacement tile baked once on the GPU.
 * Feeds both organic plume inflow modulation and coordinate warping during raymarching.
 */
export function createTurbulence(root: TgpuRoot) {
  const tile = root
    .createTexture({ dimension: '3d', size: [SIZE, SIZE, SIZE], format: 'rgba8unorm' })
    .$usage('sampled', 'storage')
    .$name('plume turbulence tile');
  const read = tile.createView(d.texture3d(d.f32));
  const write = tile.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const repeat = root.createSampler({
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    addressModeW: 'repeat',
    minFilter: 'linear',
    magFilter: 'linear',
  });
  const cache = perlin3d.staticCache({ root, size: d.vec3u(8) });

  const bakeKernel = kernel(({ id }) => {
    'use gpu';
    if (id.x >= SIZE || id.y >= SIZE || id.z >= SIZE) return;
    const p = (d.vec3f(id) + 0.5) * (8 / SIZE);
    const coarse = d.vec3f(perlin3d.sample(p), perlin3d.sample(p + 2.4), perlin3d.sample(p + 5.5));
    const q = (p + coarse * 0.45) * 2;
    const fine = d.vec3f(perlin3d.sample(q), perlin3d.sample(q + 1.7), perlin3d.sample(q + 4.1));
    std.textureStore(
      write.$,
      id,
      d.vec4f((coarse + fine * 0.48) * 0.78 + 0.5, perlin3d.sample(q * 2) + 0.5),
    );
  });

  const pipe = root
    .pipe(cache.inject())
    .createComputePipeline({ compute: bakeKernel })
    .$name('plume-bake-turbulence');
  const workgroups = groups([SIZE, SIZE, SIZE]);
  let baked = false;

  return {
    texture: read,
    repeat,
    initAsync: (compile = pipelines.compile) => compile([pipe]),
    ensure(pass: TgpuComputePass) {
      if (baked) return;
      pass.setPipeline(pipe);
      dispatch(pass, workgroups);
      baked = true;
    },
    destroy() {
      tile.destroy();
      cache.destroy();
    },
  };
}

export type Turbulence = ReturnType<typeof createTurbulence>;

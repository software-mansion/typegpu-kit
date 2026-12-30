import { images, mipmaps } from '@typegpu/kit';
import { perlin2d, perlin3d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';

/** Texels along each side of the map of the weather and of the volume its clouds are cut from. */
const MAP = 512;
const VOLUME = 64;
const TILE = 4;
/** Lattice cells across the map and the volume, whose octaves tile at multiples of them. */
const LATTICE = 8;

/** One less the distance to the nearest of a tiling lattice's jittered points, `cells` a side. */
const lumps = (point: d.v3f, cells: number) => {
  'use gpu';
  const p = point * cells;
  const base = std.floor(p);
  let nearest = d.f32(1);
  for (const x of tgpu.unroll(std.range(-1, 2))) {
    for (const y of tgpu.unroll(std.range(-1, 2))) {
      for (const z of tgpu.unroll(std.range(-1, 2))) {
        const cell = base + d.vec3f(x, y, z);
        const wrapped = cell - std.floor(cell / cells) * cells;
        randf.seed3(wrapped);
        const jitter = randf.inUnitCube();
        nearest = std.min(nearest, std.length(cell + jitter - p));
      }
    }
  }
  return 1 - nearest;
};

export type Weather = ReturnType<typeof createWeather>;

/** Tiling noise that the land, its seas and its clouds are made from, baked once. */
export function createWeather(root: TgpuRoot) {
  const map = root
    .createTexture({
      size: [MAP, MAP],
      format: 'rgba8unorm',
      mipLevelCount: Math.log2(MAP) + 1,
    })
    .$usage('storage', 'sampled');
  const volume = root
    .createTexture({ size: [VOLUME, VOLUME, VOLUME], format: 'rgba8unorm', dimension: '3d' })
    .$usage('storage', 'sampled');
  const flat = map.createView(d.texture2d(d.f32));
  const solid = volume.createView(d.texture3d(d.f32));
  const into = volume.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const wrap = images.sampler(root, { wrap: 'repeat' });

  const flatCache = perlin2d.staticCache({ root, size: d.vec2u(LATTICE) });
  const solidCache = perlin3d.staticCache({ root, size: d.vec3u(LATTICE) });

  const baker = images.baker(root, map, {
    texel: tgpu
      .fn(
        [d.vec2f, d.u32],
        d.vec4f,
      )((uv) => {
        'use gpu';
        let soft = d.f32(0);
        let fine = d.f32(0);
        let ridge = d.f32(0);
        for (const octave of tgpu.unroll(std.range(5))) {
          const scale = LATTICE * 2 ** octave;
          const weight = 0.5 ** octave;
          soft += perlin2d.sample(uv * scale + octave * 1.7) * weight;
          fine += perlin2d.sample(uv * scale * 4 + octave * 2.3) * weight;
          ridge += (1 - std.abs(perlin2d.sample(uv * scale + octave * 3.1)) * 2) * weight;
        }
        const cells = lumps(d.vec3f(uv, 0.5), d.f32(12));
        return std.saturate(
          d.vec4f(soft * 0.75 + 0.5, std.saturate(cells), ridge * 0.35 + 0.1, fine * 0.75 + 0.5),
        );
      })
      .pipe(flatCache.inject()),
  });
  const levels = mipmaps.create(root, { output: map }, { combine: mipmaps.mean });
  const bakeSolid = root.pipe(solidCache.inject()).createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [TILE, TILE, TILE],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const uv = (d.vec3f(gid) + 0.5) / VOLUME;
      let soft = d.f32(0);
      for (const octave of tgpu.unroll(std.range(3))) {
        soft += perlin3d.sample(uv * (LATTICE * 2 ** octave)) * 0.5 ** (octave + 1);
      }
      const a = lumps(uv, d.f32(4));
      const b = lumps(uv, d.f32(8));
      const c = lumps(uv, d.f32(16));
      const puffs = std.saturate(a * 0.625 + b * 0.25 + c * 0.125);
      const wisps = std.saturate(b * 0.55 + c * 0.45);
      std.textureStore(into.$, gid, d.vec4f(puffs, wisps, soft * 0.5 + 0.5, a));
    }),
  });

  return {
    /** The map at `metres / period`, for a pixel that covers `footprint` metres. */
    at: (metres: d.v2f, period: number, footprint: number) => {
      'use gpu';
      const lod = std.log2(std.max((footprint * MAP) / period, 1));
      return std.textureSampleLevel(flat.$, wrap.$, metres / period, lod);
    },
    /** Puffs, wisps and soft noise at a point of the volume, which repeats every 1. */
    solid: (point: d.v3f) => {
      'use gpu';
      return std.textureSampleLevel(solid.$, wrap.$, point, 0);
    },
    /** Records the bake, once. */
    bake(encoder: TgpuCommandEncoder) {
      baker.record(encoder);
      levels.record(encoder);
      bakeSolid.with(encoder).dispatchWorkgroups(VOLUME / TILE, VOLUME / TILE, VOLUME / TILE);
    },
  };
}

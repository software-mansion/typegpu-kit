// The tumbler's measurements, the grids that fill it and what every shader knows about the frame

import { perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

/** Radii of the outer and inner wall. The outer one is the scene's unit. */
export const OUTER = 1;
export const INNER = 0.93;
/** Heights above the counter: the solid base, the liqueur, the spirit and the rim. */
export const BASE = 0.3;
export const SEA = 1.1;
export const TOP = 2.94;
export const RIM = 3.28;
/** How far the torch's lens stands from the glass's axis. */
export const REACH = 2.7;
/** The lens's radius: the size of the sun. */
export const LENS = 0.2;

/** The grids cover a cube that holds the spirit, from the liqueur up. */
export const EXTENT = 1.88;
const LOW = d.vec3f(-EXTENT / 2, SEA, -EXTENT / 2);

/** Cells along each side of the flow, the milk, the light that reaches it and the light it holds. */
export const GRID = { flow: 48, milk: 96, beam: 64, glow: 24 } as const;

/** What changes each frame. */
export const World = d.struct({
  eye: d.vec3f,
  time: d.f32,
  right: d.vec3f,
  /** Height over width of the picture. */
  aspect: d.f32,
  up: d.vec3f,
  /** Half the picture's height one unit from the eye. */
  tan: d.f32,
  forward: d.vec3f,
  /** How much milk is in the glass, in drops. */
  milk: d.f32,
  torch: d.vec3f,
  /** Fat in the milk, as a share of its fine particles: fog. */
  fat: d.f32,
  /** Crème de violette in the spirit, as optical depth a unit where it absorbs most. */
  violet: d.f32,
  /** The falling drop's centre and radius, 0 when there is none. */
  drop: d.vec4f,
  /** The boat's x, height, z and heading. */
  boat: d.vec4f,
  /** Where the glass sits in the picture, in clip space. */
  shift: d.vec2f,
  /** Seconds since a drop broke the surface, and how rough the liqueur is. */
  ripple: d.f32,
  swell: d.f32,
  /** The olive's height, above the rim when there is none. */
  olive: d.f32,
  /** How much of its light the boat gives back, 0 while it waits in the dark. */
  shown: d.f32,
  /** Exposure, which opens as the evening darkens. */
  gain: d.f32,
});

export const uvwOf = (p: d.v3f) => {
  'use gpu';
  return (p - LOW) / EXTENT;
};

/** The centre of cell `id` in a grid of `cells` a side. */
export const centerOf = (id: d.v3u, cells: number) => {
  'use gpu';
  return LOW + (d.vec3f(id) + 0.5) * (EXTENT / cells);
};

/** Distance along `dir` from `p`, inside a cylinder about the axis, to its wall. */
export const toWall = (p: d.v3f, dir: d.v3f, radius: number) => {
  'use gpu';
  const a = std.max(std.dot(dir.xz, dir.xz), 1e-6);
  const b = std.dot(p.xz, dir.xz);
  const c = std.dot(p.xz, p.xz) - radius * radius;
  return (std.sqrt(std.max(b * b - a * c, 0)) - b) / a;
};

const WORKGROUP = [4, 4, 4] as const;
export const kernel = tgpu.computeFn({
  workgroupSize: [...WORKGROUP],
  in: { id: d.builtin.globalInvocationId },
});
export const dispatch = (pass: TgpuComputePass, cells: number) => {
  const groups = Math.ceil(cells / WORKGROUP[0]);
  pass.dispatchWorkgroups(groups, groups, groups);
};

/** A cube of `rgba16float` cells that kernels write and shaders sample. */
export const volume = (root: TgpuRoot, cells: number, name: string) => {
  const texture = root
    .createTexture({ size: [cells, cells, cells], format: 'rgba16float', dimension: '3d' })
    .$usage('storage', 'sampled')
    .$name(name);
  return {
    texture,
    read: texture.createView(d.texture3d(d.f32)),
    write: texture.createView(d.textureStorage3d('rgba16float', 'write-only')),
  };
};
export type Volume = ReturnType<typeof volume>;

const TILE = 64;

/** A repeating cube of four Perlin noises from 0 to 1, for swell, stone, cloud and eddies. */
export function createNoise(root: TgpuRoot) {
  const tile = volume(root, TILE, 'milk noise');
  const repeat = root.createSampler({
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    addressModeW: 'repeat',
    minFilter: 'linear',
    magFilter: 'linear',
  });
  const cache = perlin3d.staticCache({ root, size: d.vec3u(8) });
  const bake = root.pipe(cache.inject()).createComputePipeline({
    compute: kernel(({ id }) => {
      'use gpu';
      const p = (d.vec3f(id) + 0.5) * (8 / TILE);
      const broad = d.vec3f(perlin3d.sample(p), perlin3d.sample(p + 2.4), perlin3d.sample(p + 5.5));
      const q = p * 2;
      const fine = d.vec3f(perlin3d.sample(q), perlin3d.sample(q + 1.7), perlin3d.sample(q + 4.1));
      std.textureStore(
        tile.write.$,
        id,
        d.vec4f((broad + fine * 0.5) * 0.75 + 0.5, perlin3d.sample(q * 2) + 0.5),
      );
    }),
  });

  return {
    at: (p: d.v3f) => {
      'use gpu';
      return std.textureSampleLevel(tile.read.$, repeat.$, p, 0);
    },
    bake(pass: TgpuComputePass) {
      pass.setPipeline(bake);
      dispatch(pass, TILE);
    },
  };
}
export type Noise = ReturnType<typeof createNoise>;

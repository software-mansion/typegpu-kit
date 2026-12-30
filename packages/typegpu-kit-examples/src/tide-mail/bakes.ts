import { images, mipmaps } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';

/** Texels across the sand's grain, and metres of beach it covers. */
const GRAIN = 1024;
export const GRAIN_METRES = 0.95;
/** Texels across the foam's lace, and metres of water it covers. */
const LACE = 512;
export const LACE_METRES = 0.62;
/** Texels across the clouds. */
const CLOUDS = 512;
const LEVELS = 6;

/** Distance to the nearest and next nearest of points scattered one to a square, over `span`. */
const nearest = (p: d.v2f, span: number, seed: number) => {
  'use gpu';
  const square = std.floor(p);
  let first = d.f32(9);
  let second = d.f32(9);
  for (const y of std.range(-1, 2)) {
    for (const x of std.range(-1, 2)) {
      const at = square + d.vec2f(x, y);
      randf.seed3(d.vec3f(at - std.floor(at / span) * span, seed));
      const far = std.length(at + d.vec2f(randf.sample(), randf.sample()) - p);
      if (far < first) {
        second = first;
        first = far;
      } else {
        second = std.min(second, far);
      }
    }
  }
  return d.vec2f(first, second);
};

const knot = (at: d.v2f, across: number) => {
  'use gpu';
  randf.seed3(d.vec3f(at - std.floor(at / across) * across, across));
  return randf.sample() * 2 - 1;
};

/** Smooth noise over `texel` with lumps `across` to a texture that repeats, from -1 to 1. */
const lumps = (texel: d.v2f, across: number) => {
  'use gpu';
  const p = (texel / GRAIN) * across;
  const square = std.floor(p);
  const f = std.smoothstep(d.vec2f(), d.vec2f(1), p - square);
  const low = std.mix(knot(square, across), knot(square + d.vec2f(1, 0), across), f.x);
  const high = std.mix(knot(square + d.vec2f(0, 1), across), knot(square + 1, across), f.x);
  return std.mix(low, high, f.y);
};

/** Four sizes of noise, the smaller the fainter, from about -1 to 1. */
const billows = (p: d.v2f) => {
  'use gpu';
  let sum = d.f32(0);
  let share = d.f32(0.55);
  let q = d.vec2f(p);
  for (const i of std.range(0, 5)) {
    sum += perlin2d.sample(q + d.f32(i) * 17.3) * share;
    q = d.vec2f(q.x * 1.62 - q.y * 1.18, q.x * 1.18 + q.y * 1.62);
    share *= 0.5;
  }
  return sum;
};

/** Textures drawn once: the sand's grain, the foam's lace and the clouds. */
export function createBakes(root: TgpuRoot) {
  const make = (size: number, mipLevelCount: number) =>
    root
      .createTexture({ size: [size, size], format: 'rgba8unorm', mipLevelCount })
      .$usage('storage', 'sampled');
  const grains = make(GRAIN, LEVELS);
  const laces = make(LACE, LEVELS);
  const clouds = make(CLOUDS, LEVELS);
  const smooth = images.sampler(root, { wrap: 'mirror-repeat' });
  const tiled = images.sampler(root);

  /** Height of the grain at a texel: single grains over clumps. */
  const grainAt = (at: d.v2f) => {
    'use gpu';
    const texel = at - std.floor(at / GRAIN) * GRAIN;
    randf.seed2(texel + 0.5);
    const grain = randf.sample();
    return grain * 0.6 + lumps(texel, d.f32(330)) * 0.42 + lumps(texel, d.f32(104)) * 0.45;
  };

  const bakers = [
    // The grain's lean in x and y, its shade, and the few grains that catch the sun
    images.baker(root, grains, {
      texel: (uv) => {
        'use gpu';
        const texel = std.floor(uv * GRAIN);
        const here = grainAt(texel);
        const lean = d.vec2f(
          here - grainAt(texel + d.vec2f(1, 0)),
          here - grainAt(texel + d.vec2f(0, 1)),
        );
        randf.seed3(d.vec3f(texel, 3));
        const shade = randf.sample();
        const dark = std.step(0.965, randf.sample());
        const speck = std.step(0.9975, randf.sample());
        const clump = lumps(texel, d.f32(45)) * 0.3 + lumps(texel, d.f32(17)) * 0.25;
        return d.vec4f(
          std.saturate(0.5 + lean * 0.3),
          std.saturate(0.5 + (shade - 0.5) * 0.34 + clump * 0.2 - dark * 0.3),
          speck,
        );
      },
    }),
    // How much foam it takes to cover a point: threads first, then the walls between bubbles
    images.baker(root, laces, {
      texel: (uv) => {
        'use gpu';
        // Every wave and lattice fits the texture whole, so its edges meet
        const turn = uv * Math.PI * 2;
        const bend =
          d.vec2f(std.sin(turn.y * 2 + 1), std.sin(turn.x * 2 + 4)) * 0.022 +
          d.vec2f(std.sin(turn.x * 5 + turn.y * 3), std.cos(turn.y * 4 - turn.x * 5)) * 0.011;
        const p = uv + bend;
        // Large holes in some places and small ones in others
        const patch = std.smoothstep(
          -0.35,
          0.5,
          std.sin(turn.x * 2 - turn.y + 2) * std.sin(turn.y * 3 + turn.x) +
            std.sin(turn.x * 3 + turn.y * 2) * 0.4,
        );
        const wide = nearest(p * 6, d.f32(6), 1);
        const close = nearest(p * 15, d.f32(15), 4);
        const small = nearest(p * 29, d.f32(29), 2);
        const tiny = nearest(p * 64, d.f32(64), 5);
        // Holes round out from the middle of each square, and the walls between them hold
        const wall =
          1 -
          std.smoothstep(
            d.vec2f(),
            d.vec2f(0.4, 0.55),
            d.vec2f(wide.y - wide.x, close.y - close.x),
          );
        const hole = std.smoothstep(d.vec2f(0.3), d.vec2f(0.85), d.vec2f(wide.x, close.x));
        const webs = std.saturate(wall * 0.72 + hole * 0.34);
        const pores = 1 - std.smoothstep(0, 0.6, small.y - small.x);
        const froth = std.smoothstep(0.12, 0.55, tiny.x);
        const cover =
          std.mix(webs.x, webs.y * 0.92, patch) +
          pores * 0.24 * (0.3 + 0.7 * std.mix(hole.x, hole.y, patch)) +
          froth * 0.06;
        return d.vec4f(std.saturate(cover), froth, 0, 1);
      },
    }),
    // Rows of small evening clouds
    images.baker(root, clouds, {
      texel: (uv) => {
        'use gpu';
        const p = uv * d.vec2f(5.2, 8.4) + 3;
        const bend = d.vec2f(billows(p * 0.8), billows(p * 0.8 + 9)) * 0.8;
        const cover = billows(p + bend);
        const rows = perlin2d.sample(d.vec2f(p.x * 1.3 + p.y * 0.8, p.y * 3.4) + bend * 1.6);
        return d.vec4f(std.smoothstep(-0.02, 0.42, cover + rows * 0.3), 0, 0, 1);
      },
    }),
  ];
  const levels = [grains, laces, clouds].map((output) =>
    mipmaps.create(root, { output }, { combine: mipmaps.mean }),
  );

  return {
    /** For the grain and the lace, which tile, and for what does not. */
    tiled,
    smooth,
    grain: grains.createView(d.texture2d(d.f32)),
    lace: laces.createView(d.texture2d(d.f32)),
    clouds: clouds.createView(d.texture2d(d.f32)),
    /** Draws them all, before the first frame's drawings. */
    record(encoder: Parameters<(typeof bakers)[0]['record']>[0]) {
      for (const baker of bakers) baker.record(encoder);
      for (const level of levels) level.record(encoder);
    },
  };
}

export type Bakes = ReturnType<typeof createBakes>;

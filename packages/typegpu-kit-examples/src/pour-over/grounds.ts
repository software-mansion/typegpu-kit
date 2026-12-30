import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { HALF } from './relief.ts';

/** Texels along each side of the grains' texture and of the lie of the land's. */
const FINE = 2048;
const COARSE = 512;
const WORKGROUP = 8;
/** Shards of coffee per world unit: the coarse grind, and the smaller bits between. */
const SHARDS = 27;
const BITS = 61;
/** Plates the blooming crust breaks into, per world unit. */
const PLATES = 3.1;

const Cells = d.struct({ point: d.vec2f, id: d.f32, edge: d.f32 });

/** The nearest of the points scattered one to a cell, with its number and the way to its edge. */
const cellsAt = (at: d.v2f, seed: number) => {
  'use gpu';
  const cell = std.floor(at);
  let first = d.f32(9);
  let second = d.f32(9);
  let point = d.vec2f();
  let id = d.f32(0);
  for (let j = -1; j <= 1; j++) {
    for (let i = -1; i <= 1; i++) {
      const other = cell + d.vec2f(d.f32(i), d.f32(j));
      randf.seed3(d.vec3f(other, seed));
      const centre = other + 0.12 + d.vec2f(randf.sample(), randf.sample()) * 0.76;
      const number = randf.sample();
      const away = std.length(at - centre);
      if (away < first) {
        second = first;
        first = away;
        point = at - centre;
        id = number;
      } else if (away < second) {
        second = away;
      }
    }
  }
  return Cells({ point, id, edge: second - first });
};

/** Height from 0 to 1 of one layer of broken shards, each a tilted flat with sharp sides. */
const shardAt = (place: d.v2f, scale: number, seed: number) => {
  'use gpu';
  const near = cellsAt(place * scale, seed);
  const turn = near.id * 91.7;
  const tilt = d.vec2f(std.cos(turn), std.sin(turn));
  const flat = 0.3 + 0.5 * std.fract(near.id * 17.3) + std.dot(near.point, tilt) * 0.6;
  return d.vec2f(flat * std.smoothstep(0, 0.22, near.edge), near.id);
};

/** Height and shade of the grind at a place: big shards, with bits filling the gaps. */
const grindAt = (place: d.v2f) => {
  'use gpu';
  const warp = d.vec2f(perlin2d.sample(place * 23), perlin2d.sample(place * 23 + 7.7)) * 0.009;
  const big = shardAt(place + warp, d.f32(SHARDS), d.f32(1));
  const small = shardAt(place + warp * 2, d.f32(BITS), d.f32(2));
  if (small.x * 0.55 > big.x) return d.vec2f(small.x * 0.55, small.y);
  return big;
};

/** Bubbles along each side of the froth's tile. */
const FROTH = 15;

/** Dome, wall and slope of the raft of bubbles at a place in the tile, which repeats. */
const domeAt = (at: d.v2f) => {
  'use gpu';
  const cell = std.floor(at);
  let best = d.f32(-9);
  let second = d.f32(-9);
  let id = d.f32(0);
  for (let j = -1; j <= 1; j++) {
    for (let i = -1; i <= 1; i++) {
      const other = cell + d.vec2f(d.f32(i), d.f32(j));
      const wrapped = other - std.floor(other / FROTH) * FROTH;
      randf.seed3(d.vec3f(wrapped, 9));
      const centre = other + 0.5 + (d.vec2f(randf.sample(), randf.sample()) - 0.5) * 0.7;
      const number = randf.sample();
      const radius = 0.34 + number * number * 0.42;
      const away = at - centre;
      const power = radius * radius - std.dot(away, away);
      if (power > best) {
        second = best;
        best = power;
        id = number;
      } else if (power > second) {
        second = power;
      }
    }
  }
  return d.vec3f(std.sqrt(std.max(best, 0)), best - second, id);
};

/**
 * The coffee's own look, baked once: the shape and shade of every grain, and the lie of the dry
 * bed with the plates its crust breaks into.
 */
export function createGrounds(root: TgpuRoot) {
  const fine = root
    .createTexture({ size: [FINE, FINE], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const coarse = root
    .createTexture({ size: [COARSE, COARSE], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const froth = root
    .createTexture({ size: [COARSE, COARSE], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const tiled = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
  });
  const bubbles = froth.createView(d.texture2d(d.f32));
  const frothOut = froth.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const grains = fine.createView(d.texture2d(d.f32));
  const lie = coarse.createView(d.texture2d(d.f32));
  const fineOut = fine.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const coarseOut = coarse.createView(d.textureStorage2d('rgba16float', 'write-only'));

  const grinding = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [WORKGROUP, WORKGROUP],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= FINE || gid.y >= FINE) return;
      const step = (2 * HALF) / FINE;
      const place = (d.vec2f(gid.xy) + 0.5) * step - HALF;
      const here = grindAt(place);
      const across = grindAt(place + d.vec2f(step, 0)).x - here.x;
      const down = grindAt(place + d.vec2f(0, step)).x - here.x;
      std.textureStore(fineOut.$, gid.xy, d.vec4f(here, across / step, down / step));
    }),
  });

  const lying = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [WORKGROUP, WORKGROUP],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= COARSE || gid.y >= COARSE) return;
      const place = ((d.vec2f(gid.xy) + 0.5) / COARSE) * (2 * HALF) - HALF;
      const away = std.length(place);
      // Wind-blown dunes, a level place for the house and a hollow the first water finds
      const swell = perlin2d.sample(place * 1.7 + 3.1) * 0.075;
      const crest = 1 - std.abs(perlin2d.sample(place * d.vec2f(2.1, 3.3) + 11.4));
      const dune = swell + crest * crest * 0.075 - 0.06;
      const settled = std.mix(dune, 0.02, std.smoothstep(0.42, 0.2, std.length(place - HOUSE)));
      const banked = std.mix(settled, 0.02, std.smoothstep(0.75, 1, away));
      const bent =
        place + d.vec2f(perlin2d.sample(place * 5), perlin2d.sample(place * 5 + 4.4)) * 0.09;
      const plates = cellsAt(bent * PLATES, d.f32(5));
      const crack = std.smoothstep(0.13, 0.01, plates.edge);
      const patchy = perlin2d.sample(place * 6.3) * 0.5 + perlin2d.sample(place * 17) * 0.35 + 0.5;
      std.textureStore(coarseOut.$, gid.xy, d.vec4f(banked, crack, patchy, plates.id));
    }),
  });

  const frothing = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [WORKGROUP, WORKGROUP],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= COARSE || gid.y >= COARSE) return;
      const step = FROTH / COARSE;
      const at = (d.vec2f(gid.xy) + 0.5) * step;
      const here = domeAt(at);
      const across = (domeAt(at + d.vec2f(step, 0)).x - here.x) / step;
      const down = (domeAt(at + d.vec2f(0, step)).x - here.x) / step;
      std.textureStore(frothOut.$, gid.xy, d.vec4f(here.x, here.y, across, down));
    }),
  });

  return {
    /** Height, wall and slopes of a raft of bubbles, `FROTH` to a unit of `at`, repeating. */
    frothAt: (at: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(bubbles.$, tiled.$, at, 0);
    },
    /** Height, shade and slope of the grind at texture coordinates. */
    grainAt: (uv: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(grains.$, smooth.$, uv, 0);
    },
    /** The dry bed's height, cracks between plates, patchiness and a number for each plate. */
    lieAt: (uv: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(lie.$, smooth.$, uv, 0);
    },
    bake(pass: TgpuComputePass) {
      grinding.with(pass).dispatchWorkgroups(FINE / WORKGROUP, FINE / WORKGROUP);
      lying.with(pass).dispatchWorkgroups(COARSE / WORKGROUP, COARSE / WORKGROUP);
      frothing.with(pass).dispatchWorkgroups(COARSE / WORKGROUP, COARSE / WORKGROUP);
    },
  };
}

/** Where the farmhouse stands on the dry bed. */
export const HOUSE = d.vec2f(0.34, -0.42);

export type Grounds = ReturnType<typeof createGrounds>;

// A fingerprint grown as its skin does: ridges combed out of noise along an orientation field with
// real loops and deltas, so every print has forks and dead ends of its own

import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CORE, GRID, PERIOD, pointOf, uvOf } from './grid.ts';

/** Taps along the ridges and across them, each to either side. */
const ALONG = 6;
const ACROSS = 13;
/** World units between the taps along a ridge. */
const STRIDE = 0.055;
/** The gain that keeps ridges from fading, before they saturate. */
const GAIN = 2.6;
/** The radii between which the last ring gives way to the print, in ridge periods. */
const RING = d.vec2f(1.35, 1.95);

const Pattern = d.struct({
  /** Two loops and two deltas, as x and z pairs. */
  loops: d.vec4f,
  deltas: d.vec4f,
  /** Whether the second loop, the first delta and the second delta are there, and a seed. */
  weights: d.vec4f,
  /** The finger, and how far from it the new pattern has spread. */
  touch: d.vec3f,
  /** Noise mixed into the ridges ahead of the comb. */
  loosen: d.f32,
});

/** Half the turn an orientation makes around a loop, or a delta when subtracted. */
const swirl = (point: d.v2f, at: d.v2f) => {
  'use gpu';
  const to = point - at;
  return 0.5 * std.atan2(-to.y, to.x);
};

/** Slow bends in the ridges, a radian or so. */
const wander = (p: d.v2f, seed: number) => {
  'use gpu';
  return (
    std.sin(p.x * 0.9 + seed * 3.1) * 0.12 +
    std.sin(p.y * 1.1 - p.x * 0.6 + seed * 5.3) * 0.12 +
    std.sin(p.y * 2.3 + p.x * 1.7 + seed * 1.7) * 0.06
  );
};

/** The kinds of print, by where their loops and deltas lie. y points to the fingertip. */
const KINDS = {
  whorl: { loops: [0, 0.35, 0, -0.55], deltas: [-2.6, -3.4, 2.9, -3.1], weights: [1, 1, 1] },
  'left loop': { loops: [0.1, 0.1, 0, 0], deltas: [2.5, -2.6, 0, 0], weights: [0, 1, 0] },
  'right loop': { loops: [-0.1, 0.1, 0, 0], deltas: [-2.5, -2.6, 0, 0], weights: [0, 1, 0] },
  'double loop': { loops: [-0.6, 0.5, 0.6, -0.6], deltas: [-2.7, -3.3, 2.7, -3], weights: [1, 1, 1] },
} as const;
export type Kind = keyof typeof KINDS;
export const kinds = Object.keys(KINDS) as Kind[];

/** The ridges, from -1 on a valley floor to 1 on a crest, with their doubled direction. */
export function createPrint(root: TgpuRoot) {
  const pattern = root.createUniform(Pattern);
  const texture = () =>
    root.createTexture({ size: [GRID.x, GRID.z], format: 'rgba16float' }).$usage('sampled', 'storage');
  const [front, back] = [texture(), texture()];
  const read = [front.createView(d.texture2d(d.f32)), back.createView(d.texture2d(d.f32))] as const;
  const write = [
    front.createView(d.textureStorage2d('rgba16float', 'write-only')),
    back.createView(d.textureStorage2d('rgba16float', 'write-only')),
  ] as const;
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const orientation = (p: d.v2f) => {
    'use gpu';
    const its = Pattern(pattern.$);
    const angle =
      swirl(p, its.loops.xy) +
      swirl(p, its.loops.zw) * its.weights.x -
      swirl(p, its.deltas.xy) * its.weights.y -
      swirl(p, its.deltas.zw) * its.weights.z +
      wander(p, its.weights.w);
    const field = d.vec2f(std.cos(angle * 2), std.sin(angle * 2));
    // Ridges close into rings around the core
    const to = p - CORE;
    const around = std.atan2(-to.y, to.x) + Math.PI / 2;
    const rings = d.vec2f(std.cos(around * 2), std.sin(around * 2));
    const ring = std.smoothstep(PERIOD * 2.6, PERIOD * 1.2, std.length(to));
    return std.normalize(std.mix(field, rings, ring) + d.vec2f(1e-4, 0));
  };

  /** The unit step along a ridge, in grid space, from its doubled direction. */
  const alongOf = (doubled: d.v2f) => {
    'use gpu';
    const angle = std.atan2(doubled.y, doubled.x) * 0.5;
    return d.vec2f(std.cos(angle), -std.sin(angle));
  };

  /** Turns each cell to the new pattern where it has spread, and smooths along the ridges. */
  const comb = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const p = pointOf(gid.xy);
      const here = std.textureLoad(read[0].$, gid.xy, 0);
      const spread = std.smoothstep(0, 0.5, pattern.$.touch.z - std.distance(p, pattern.$.touch.xy));
      const doubled = std.normalize(
        std.mix(here.yz, orientation(p), std.min(1, spread * 0.5)) + d.vec2f(1e-4, 0),
      );
      randf.seed3(d.vec3f(d.vec2f(gid.xy), pattern.$.weights.w));
      let sum = here.x + (randf.sample() * 2 - 1) * pattern.$.loosen * spread;
      let weight = d.f32(1);
      for (const side of tgpu.unroll([-1, 1])) {
        let at = d.vec2f(p);
        let heading = alongOf(doubled) * side;
        for (let k = 1; k <= ALONG; k++) {
          at += heading * STRIDE;
          const next = std.textureSampleLevel(read[0].$, linear.$, uvOf(at), 0);
          const turned = alongOf(next.yz);
          heading = turned * std.select(d.f32(-1), 1, std.dot(turned, heading) >= 0);
          const share = 1 - d.f32(k) / (ALONG + 1);
          sum += next.x * share;
          weight += share;
        }
      }
      std.textureStore(write[1].$, gid.xy, d.vec4f(sum / weight, doubled, 1));
    }),
  });

  /** Sharpens across the ridges into waves one period long. */
  const part = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const p = pointOf(gid.xy);
      const here = std.textureLoad(read[1].$, gid.xy, 0);
      const along = alongOf(here.yz);
      const across = d.vec2f(-along.y, along.x);
      let sum = d.f32(0);
      let mean = d.f32(0);
      let weight = d.f32(0);
      for (let k = -ACROSS; k <= ACROSS; k++) {
        const x = d.f32(k) / ACROSS;
        const bell = std.exp(-x * x * 3.2);
        const value = std.textureSampleLevel(
          read[1].$,
          linear.$,
          uvOf(p + across * (x * PERIOD * 1.25)),
          0,
        ).x;
        sum += value * bell * std.cos(x * 1.25 * Math.PI * 2);
        mean += value * bell;
        weight += bell;
      }
      const wave = std.tanh(((sum - mean * 0.12) / weight) * GAIN);
      const radius = std.distance(p, CORE) / PERIOD;
      const ring = std.cos(radius * Math.PI * 2 * 0.86);
      const kept = std.mix(ring, wave, std.smoothstep(RING.x, RING.y, radius));
      std.textureStore(write[0].$, gid.xy, d.vec4f(kept, here.yz, 1));
    }),
  });

  let finger = [0, 0] as readonly [number, number];
  return {
    /** The ridges in x, and their direction doubled in y and z. */
    ridges: read[0],
    /** Chooses a new pattern, which spreads from the finger at `x`, `z`. */
    choose(kind: Kind, seed: number, random: () => number, x: number, z: number) {
      const { loops, deltas, weights } = KINDS[kind];
      finger = [x, z];
      const near = (value: number, by: number) => value + (random() - 0.5) * by;
      pattern.write({
        // Fingertip-up coordinates become z
        loops: d.vec4f(
          near(loops[0], 0.3),
          CORE.y - near(loops[1], 0.3),
          near(loops[2], 0.3),
          CORE.y - near(loops[3], 0.3),
        ),
        deltas: d.vec4f(
          near(deltas[0], 0.8),
          CORE.y - near(deltas[1], 0.8),
          near(deltas[2], 0.8),
          CORE.y - near(deltas[3], 0.8),
        ),
        weights: d.vec4f(weights[0], weights[1], weights[2], seed),
        touch: d.vec3f(x, z, 0),
        loosen: 0,
      });
    },
    /** Spreads the new pattern to `radius`, with `loosen` of noise for it to grow from. */
    spread(radius: number, loosen: number) {
      pattern.patch({ loosen, touch: d.vec3f(finger[0], finger[1], radius) });
    },
    grow(pass: TgpuComputePass, rounds: number) {
      for (let i = 0; i < rounds; i++) {
        comb.with(pass).dispatchWorkgroups(GRID.x / 8, GRID.z / 8);
        part.with(pass).dispatchWorkgroups(GRID.x / 8, GRID.z / 8);
      }
    },
  };
}
export type Print = ReturnType<typeof createPrint>;

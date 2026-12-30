// The fish, described by a few numbers each: a body between nose (x = 1) and tail (x = -1), the fins
// on it, its eye and its colours

import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d } from 'typegpu';

export const Species = d.struct({
  /** Half the body's height and width, how blunt the nose is, and half the height of the tail stalk. */
  tall: d.f32,
  wide: d.f32,
  nose: d.f32,
  stalk: d.f32,
  /** Half the tail's height, how deep it forks, where the body ends, and the lower fin's height. */
  tail: d.f32,
  fork: d.f32,
  end: d.f32,
  anal: d.f32,
  /** The back fin: where it starts and ends, its height and how far it leans back. */
  dorsal: d.vec4f,
  /** The eye's x, its height as a share of the body's, its radius, and the pattern on the sides. */
  eye: d.vec4f,
  back: d.vec3f,
  side: d.vec3f,
  belly: d.vec3f,
  accent: d.vec3f,
});

/** Patterns, as `fish.ts` paints them. */
export const PATTERNS = { tuna: 0, bands: 1, blotches: 2, bars: 3, spots: 4, stripe: 5 } as const;

interface Look {
  readonly body: readonly [tall: number, wide: number, nose: number, stalk: number];
  readonly tail: readonly [height: number, fork: number, end: number];
  readonly dorsal: readonly [from: number, to: number, height: number, lean: number];
  readonly anal: number;
  readonly eye: readonly [x: number, height: number, radius: number];
  readonly pattern: keyof typeof PATTERNS;
  /** Back, side, belly and accent, and the colour its name has in the listing. */
  readonly colors: readonly [back: string, side: string, belly: string, accent: string];
  readonly name: string;
}

export const LOOKS = {
  tuna: {
    body: [0.3, 0.2, 0.6, 0.035],
    tail: [0.42, 0.62, -0.72],
    dorsal: [0.3, -0.18, 0.17, 0.2],
    anal: 0.15,
    eye: [0.74, 0.22, 0.062],
    pattern: 'tuna',
    colors: ['#2d63b8', '#9cc6e8', '#f4f7ff', '#ffd23e'],
    name: '#8fc3ff',
  },
  koi: {
    body: [0.27, 0.22, 0.5, 0.07],
    tail: [0.32, 0.4, -0.58],
    dorsal: [0.25, -0.35, 0.14, 0.1],
    anal: 0.13,
    eye: [0.76, 0.2, 0.06],
    pattern: 'blotches',
    colors: ['#fff1e2', '#fff4ea', '#ffffff', '#ff5a26'],
    name: '#ff8f66',
  },
  clown: {
    body: [0.38, 0.24, 0.48, 0.12],
    tail: [0.3, 0.12, -0.6],
    dorsal: [0.35, -0.5, 0.16, 0.05],
    anal: 0.2,
    eye: [0.68, 0.2, 0.09],
    pattern: 'bands',
    colors: ['#ff7a1c', '#ff8a24', '#ffb347', '#ffffff'],
    name: '#ffa64d',
  },
  angel: {
    body: [0.6, 0.15, 0.62, 0.09],
    tail: [0.36, 0.16, -0.5],
    dorsal: [0.2, -0.56, 0.5, 0.5],
    anal: 0.5,
    eye: [0.68, 0.1, 0.085],
    pattern: 'bars',
    colors: ['#ffe14a', '#fff08a', '#fff6c4', '#1c1a4a'],
    name: '#ffe873',
  },
  puffer: {
    body: [0.4, 0.36, 0.42, 0.08],
    tail: [0.24, 0.05, -0.62],
    dorsal: [-0.25, -0.52, 0.16, 0.1],
    anal: 0.12,
    eye: [0.6, 0.42, 0.12],
    pattern: 'spots',
    colors: ['#d8a13a', '#f0c668', '#fff7df', '#5a3a1c'],
    name: '#f2cc76',
  },
  sardine: {
    body: [0.27, 0.16, 0.6, 0.06],
    tail: [0.34, 0.5, -0.62],
    dorsal: [0.1, -0.15, 0.13, 0.15],
    anal: 0.1,
    eye: [0.7, 0.15, 0.1],
    pattern: 'stripe',
    colors: ['#4fb6c8', '#d6f7f4', '#ffffff', '#2b6f8a'],
    name: '#a6ece8',
  },
  eel: {
    body: [0.1, 0.09, 0.4, 0.05],
    tail: [0.085, 0, -0.9],
    dorsal: [0.6, -0.95, 0.055, 0],
    anal: 0.05,
    eye: [0.93, 0.3, 0.03],
    pattern: 'spots',
    colors: ['#7f5bd0', '#a884f0', '#dcc8ff', '#2a1552'],
    name: '#b79bf2',
  },
} satisfies Record<string, Look>;
export type SpeciesName = keyof typeof LOOKS;
export const SPECIES = Object.keys(LOOKS) as SpeciesName[];

export const linear = (hex: string) => srgbToLinear(hexToRgb(hex));

/** The table the shaders read, in the order of `SPECIES`. */
export const speciesTable = () =>
  SPECIES.map((name) => {
    const { body, tail, dorsal, anal, eye, pattern, colors }: Look = LOOKS[name];
    return {
      tall: body[0],
      wide: body[1],
      nose: body[2],
      stalk: body[3],
      tail: tail[0],
      fork: tail[1],
      end: tail[2],
      anal,
      dorsal: d.vec4f(...dorsal),
      eye: d.vec4f(...eye, PATTERNS[pattern]),
      back: linear(colors[0]),
      side: linear(colors[1]),
      belly: linear(colors[2]),
      accent: linear(colors[3]),
    };
  });

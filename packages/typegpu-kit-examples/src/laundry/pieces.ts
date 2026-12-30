// The washing: what each notification is cut from, how big, how fine and where it is pegged

import { std } from 'typegpu';

/** The cuts `outlineOf` knows. */
export const CUT = { cloth: 0, jersey: 1, boxers: 2, sock: 3, scarf: 4 } as const;

/** Where each piece stands in `PIECES`, front line first, the neighbours' own after the pillowcase. */
export const PIECE = {
  jersey: 0,
  nextJersey: 1,
  sheet: 2,
  boxers: 3,
  sock: 4,
  scarf: 5,
  towel: 6,
  pillowcase: 7,
  blanket: 8,
  curtain: 9,
  cloth: 10,
  dishcloth: 11,
} as const;

export interface Piece {
  readonly name: string;
  readonly cut: number;
  /** Metres across and down. */
  readonly width: number;
  readonly height: number;
  /** Metres between two particles. */
  readonly spacing: number;
  /** 2 sews a front and a back together along the outline. */
  readonly layers: 1 | 2;
  /** Where the pegs hold it, in metres from the middle of its top edge. */
  readonly pegs: readonly (readonly [u: number, v: number])[];
  /** Metres between its pegs against the cloth between them; less than 1 lets it drape. */
  readonly slack: number;
  /** Grams a dry square metre weighs against thin cotton, which is 1. */
  readonly weight: number;
  /** The share of sunlight a layer lets through. */
  readonly thin: number;
}

const jersey = {
  cut: CUT.jersey,
  width: 1.36,
  height: 1.16,
  spacing: 0.019,
  layers: 2,
  pegs: [
    [-0.36, -0.075],
    [0.36, -0.075],
  ],
  slack: 1,
  weight: 1,
  thin: 0.72,
} as const;

function linen(width: number, height: number) {
  const edge = width / 2 - 0.03;
  return {
    cut: CUT.cloth,
    width,
    height,
    spacing: 0.052,
    layers: 1,
    pegs: [
      [-edge, -0.02],
      [edge, -0.02],
    ],
    slack: 0.93,
    weight: 1,
    thin: 0.8,
  } as const;
}

/** The notifications, in the order of `PIECE`. Two jerseys, since the next call is hauled out as one goes. */
export const PIECES: readonly Piece[] = [
  { name: 'jersey', ...jersey },
  { name: 'next jersey', ...jersey },
  {
    name: 'sheet',
    cut: CUT.cloth,
    width: 1.92,
    height: 1.34,
    spacing: 0.0152,
    layers: 1,
    pegs: [
      [-0.92, -0.02],
      [-0.31, -0.02],
      [0.31, -0.02],
      [0.92, -0.02],
    ],
    slack: 0.86,
    weight: 0.9,
    thin: 0.85,
  },
  {
    name: 'boxers',
    cut: CUT.boxers,
    width: 0.86,
    height: 0.66,
    spacing: 0.018,
    layers: 2,
    pegs: [
      [-0.27, -0.02],
      [0.27, -0.02],
    ],
    slack: 0.98,
    weight: 0.9,
    thin: 0.75,
  },
  {
    name: 'sock',
    cut: CUT.sock,
    width: 0.66,
    height: 0.98,
    spacing: 0.0165,
    layers: 2,
    pegs: [
      [-0.23, -0.02],
      [0.03, -0.02],
    ],
    slack: 1,
    weight: 1.7,
    thin: 0.5,
  },
  {
    name: 'scarf',
    cut: CUT.scarf,
    width: 2.6,
    height: 0.4,
    spacing: 0.02,
    layers: 1,
    pegs: [
      [-1.16, -0.02],
      [-0.39, -0.02],
      [0.39, -0.02],
      [1.16, -0.02],
    ],
    slack: 0.92,
    weight: 1.6,
    thin: 0.42,
  },
  {
    name: 'towel',
    cut: CUT.cloth,
    width: 0.86,
    height: 1.3,
    spacing: 0.0195,
    layers: 1,
    pegs: [
      [-0.38, -0.02],
      [0.38, -0.02],
    ],
    slack: 0.96,
    weight: 1.8,
    thin: 0.5,
  },
  {
    name: 'pillowcase',
    cut: CUT.cloth,
    width: 1.04,
    height: 0.72,
    spacing: 0.0195,
    layers: 2,
    pegs: [
      [-0.48, -0.02],
      [0, -0.02],
      [0.48, -0.02],
    ],
    slack: 0.97,
    weight: 0.9,
    thin: 0.75,
  },
  // Other people's washing, further down the street
  { name: 'blanket', ...linen(1.3, 1) },
  { name: 'curtain', ...linen(1, 1.25) },
  { name: 'cloth', ...linen(1.2, 0.85) },
  { name: 'dishcloth', ...linen(0.8, 1.05) },
];

/** The pieces before the neighbours' own. */
export const NOTIFICATIONS = PIECE.blanket;

const slab = (u: number, v: number, halfWidth: number, halfHeight: number, round: number) => {
  'use gpu';
  const x = std.abs(u) - halfWidth + round;
  const y = std.abs(v) - halfHeight + round;
  const out = std.sqrt(std.max(x, 0) * std.max(x, 0) + std.max(y, 0) * std.max(y, 0));
  return out + std.min(std.max(x, y), 0) - round;
};

const melt = (a: number, b: number, k: number) => {
  'use gpu';
  const h = std.max(k - std.abs(a - b), 0) / k;
  return std.min(a, b) - h * h * k * 0.25;
};

const jerseyCut = (u: number, v: number, back: number) => {
  'use gpu';
  const x = std.abs(u);
  // The body flares a little towards its hem
  const body = slab(x - (-0.5 - v) * 0.025, v + 0.6, 0.37, 0.55, 0.02);
  const c = std.cos(0.62);
  const s = std.sin(0.62);
  const along = (x - 0.46) * c - (v + 0.26) * s;
  const over = (x - 0.46) * s + (v + 0.26) * c;
  const sleeve = slab(along, over, 0.2, 0.135, 0.015);
  const slope = (v + 0.02 + (x - 0.13) * 0.24) * 0.972;
  const sewn = std.max(melt(body, sleeve, 0.05), slope);
  const dip = v - std.mix(0.0, 0.07, back);
  const neck = 0.125 - std.sqrt(x * x + dip * dip * 0.75);
  return std.max(sewn, neck);
};

const boxersCut = (u: number, v: number) => {
  'use gpu';
  const x = std.abs(u);
  const band = slab(x, v + 0.12, 0.33, 0.12, 0.012);
  const tilt = x - 0.195 - (-0.34 - v) * 0.13;
  const leg = slab(tilt, v + 0.36, 0.185, 0.29, 0.012);
  return melt(band, leg, 0.06);
};

const sockCut = (u: number, v: number) => {
  'use gpu';
  const leg = slab(u + 0.1, v + 0.36, 0.2, 0.36, 0.012);
  // The foot, a capsule from the heel to the toes
  const x = u + 0.1;
  const y = v + 0.76;
  const t = std.clamp((x * 0.26 - y * 0.05) / 0.0701, 0, 1);
  const dx = x - t * 0.26;
  const dy = y + t * 0.05;
  const foot = std.sqrt(dx * dx + dy * dy) - 0.165 - t * 0.012;
  return melt(leg, foot, 0.1);
};

/**
 * Metres from a point of a piece to where it is cut, negative on the cloth. `u` runs right from
 * the middle and `v` up from the top edge; `back` is 1 on the back of a sewn piece. Runs on the
 * CPU to cut the particles and in shaders to cut the pixels.
 */
export const outlineOf = (
  cut: number,
  u: number,
  v: number,
  width: number,
  height: number,
  back: number,
) => {
  'use gpu';
  if (cut === CUT.jersey) {
    return jerseyCut(u, v, back);
  }
  if (cut === CUT.boxers) {
    return boxersCut(u, v);
  }
  if (cut === CUT.sock) {
    return sockCut(u, v);
  }
  const edge = slab(u, v + height * 0.5, width * 0.5, height * 0.5, 0.008);
  if (cut === CUT.scarf) {
    // Fringes, strands 26 mm apart, on the ends of the scarf
    const end = std.abs(u) - (width * 0.5 - 0.13);
    const strand = std.abs(std.fract(v / 0.026) - 0.5) * 0.026 - 0.0085;
    return std.max(edge, std.min(end, strand));
  }
  return edge;
};

/** Whether a sewn piece is open at a point of its outline: hems, cuffs, the neck, a waist. */
export function isOpen(cut: number, u: number, v: number): boolean {
  if (cut === CUT.jersey) {
    const cuff = (Math.abs(u) - 0.46) * Math.cos(0.62) - (v + 0.26) * Math.sin(0.62) > 0.17;
    return v < -1.1 || cuff || (Math.abs(u) < 0.13 && v > -0.2);
  }
  if (cut === CUT.boxers) return v > -0.04 || v < -0.6;
  if (cut === CUT.sock) return v > -0.03;
  return u > 0.48;
}

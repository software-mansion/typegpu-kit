// Which tiles fit beside which, and compact 18-bit road-state encoding for WFC (16 road shapes +
// 2 crosswalks; rivers are fixed by hydrology and map cleanly onto states 0/1/2)

import { d, std, tgpu } from 'typegpu';
import { TILE_NAMES, TILES, type TileName, type Traits } from './tiles.ts';

export const GROUND = 0.18333;
export const ROAD = 0.01667;
export const SIDES = 4;

export interface Variant {
  readonly tile: TileName;
  readonly turn: number;
  readonly roads: number;
  readonly rivers: number;
}

const turned = (sides: number, turn: number) => ((sides << turn) | (sides >>> (SIDES - turn))) & 15;
const same = (a: Variant, b: Variant) => a.roads === b.roads && a.rivers === b.rivers;

export const VARIANTS = TILE_NAMES.flatMap((tile) => {
  const { roads = 0, rivers = 0 }: Traits = TILES[tile];
  const turns = Array.from({ length: SIDES }, (_, turn): Variant => {
    return { tile, turn, roads: turned(roads, turn), rivers: turned(rivers, turn) };
  });
  return turns.filter((a, i) => turns.findIndex((b) => same(a, b)) === i);
});

export const DRY_COUNT = VARIANTS.findIndex((v) => v.rivers !== 0);
export const RIVER_COUNT = VARIANTS.length - DRY_COUNT;
export const ALL_DRY = (1 << DRY_COUNT) - 1;
export const MAY_RIVER = 1 << DRY_COUNT;
export const BRIDGE_FIRST = VARIANTS.findIndex((v) => v.tile === 'grass-river-bridge');

export const RIVER_VARIANT = Array.from({ length: 16 }, (_, mask) =>
  mask === 0 ? 0 : VARIANTS.findIndex((v) => v.rivers === mask && v.roads === 0),
);
const RIVER_OF = tgpu.const(d.arrayOf(d.u32, 16), RIVER_VARIANT);
const ROADS = tgpu.const(
  d.arrayOf(d.u32, VARIANTS.length),
  VARIANTS.map(({ roads }) => roads),
);

const dryMask = (f: (r: number) => boolean) =>
  VARIANTS.slice(0, DRY_COUNT).reduce((m, { roads }, i) => (f(roads) ? m | (1 << i) : m), 0);

/** For each side, the 18-bit mask of dry road states that have a road on that side. */
export const HAS_ROAD = tgpu.const(
  d.arrayOf(d.u32, SIDES),
  [0, 1, 2, 3].map((s) => dryMask((r) => ((r >>> s) & 1) !== 0)),
);
/** For each 4-bit road mask (0..15), the 18-bit mask of matching dry road states. */
export const ROADS_OF = tgpu.const(
  d.arrayOf(d.u32, 16),
  Array.from({ length: 16 }, (_, k) => dryMask((r) => r === k)),
);

export const roadsOf = (variant: number) => {
  'use gpu';
  return ROADS.$[variant];
};

export const nthBit = (bits: number, n: number) => {
  'use gpu';
  let left = d.u32(bits);
  for (let k = d.u32(n); k > 0 && left !== 0; k--) left = left & (left - 1);
  return std.select(d.u32(0), std.firstTrailingBit(left), left !== 0);
};

export const riverMask = (rivers: number) => {
  'use gpu';
  if (rivers === 0) return d.u32(ALL_DRY);
  return d.u32(1) | std.select(d.u32(0), 4, rivers === 5) | std.select(d.u32(0), 2, rivers === 10);
};

export const variantOf = (state: number, rivers: number) => {
  'use gpu';
  if (rivers === 0) return state;
  return std.select(d.u32(BRIDGE_FIRST) + d.u32(state === 2), RIVER_OF.$[rivers], state === 0);
};

export const stateOf = (variant: number) => {
  'use gpu';
  if (variant < DRY_COUNT) return variant;
  return std.select(d.u32(0), variant - d.u32(BRIDGE_FIRST) + 1, variant >= BRIDGE_FIRST);
};

/** Narrows `opt` against a neighbour's 18-bit mask `nb` on side `s`. */
export const narrowEdge = (opt: number, nb: number, s: number) => {
  'use gpu';
  const opp = HAS_ROAD.$[s ^ 2];
  let next = d.u32(opt);
  if ((nb & opp) === 0) next = next & ~HAS_ROAD.$[s];
  if ((nb & (ALL_DRY ^ opp)) === 0) next = next & HAS_ROAD.$[s];
  return next;
};

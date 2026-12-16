// Which tiles fit beside which, and compact 18-bit road-state encoding for WFC (16 road shapes +
// 2 crosswalks; rivers are fixed by hydrology and map cleanly onto states 0/1/2)

import { d, std, tgpu } from 'typegpu';
import { TILE_NAMES, TILES, type TileName, type Traits } from './tiles.ts';

/** The top of the ground every tile has at its edges, and how far roads stand out of it. */
export const GROUND = 0.18333;
export const ROAD = 0.01667;

/** Sides in the order a quarter turn moves them: towards −z, +x, +z and −x. */
export const SIDES = 4;

/** A tile turned, as a cell holds it. */
export interface Variant {
  readonly tile: TileName;
  /** Quarter turns clockwise, seen from above. */
  readonly turn: number;
  /** The sides its road crosses, a bit each, and those its river does. */
  readonly roads: number;
  readonly rivers: number;
}

const turned = (sides: number, turn: number) => ((sides << turn) | (sides >>> (SIDES - turn))) & 15;
const same = (a: Variant, b: Variant) => a.roads === b.roads && a.rivers === b.rivers;

/** Every turn of every tile. One that looks the same turned is listed once. */
export const VARIANTS = TILE_NAMES.flatMap((tile) => {
  const { roads = 0, rivers = 0 }: Traits = TILES[tile];
  const turns = Array.from({ length: SIDES }, (_, turn): Variant => {
    return { tile, turn, roads: turned(roads, turn), rivers: turned(rivers, turn) };
  });
  return turns.filter((a, i) => turns.findIndex((b) => same(a, b)) === i);
});

/** Number of dry variants (0..17); river variants follow at 18..34. */
export const DRY_COUNT = VARIANTS.findIndex((v) => v.rivers !== 0);
export const RIVER_COUNT = VARIANTS.length - DRY_COUNT;
export const ALL_DRY = (1 << DRY_COUNT) - 1;
/** Replay flag bit indicating river variants are still unrevealed on this cell. */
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

/** The sides that a variant's road crosses, a bit each. */
export const roadsOf = (variant: number) => {
  'use gpu';
  return ROADS.$[variant];
};

/** Index of the `n`th set bit in a 32-bit mask, or 0 when empty. */
export const nthBit = (bits: number, n: number) => {
  'use gpu';
  let left = d.u32(bits);
  for (let k = d.u32(n); k > 0 && left !== 0; k--) left = left & (left - 1);
  return std.select(d.u32(0), std.firstTrailingBit(left), left !== 0);
};

/** Allowed 18-bit road states for a cell with `rivers` mask (plain river, plus bridge on straights). */
export const riverMask = (rivers: number) => {
  'use gpu';
  if (rivers === 0) return d.u32(ALL_DRY);
  if (rivers === 5) return d.u32(1 | (1 << 2));
  if (rivers === 10) return d.u32(1 | (1 << 1));
  return d.u32(1);
};

/** Maps a road state (0..17) and river mask (0..15) to its full variant index (0..34). */
export const variantOf = (state: number, rivers: number) => {
  'use gpu';
  if (rivers === 0) return state;
  if (state === 0) return RIVER_OF.$[rivers];
  return d.u32(BRIDGE_FIRST) + d.u32(state === 2);
};

/** Maps a full variant index (0..34) back to its 18-bit road state (0..17). */
export const stateOf = (variant: number) => {
  'use gpu';
  if (variant < DRY_COUNT) return variant;
  if (variant >= BRIDGE_FIRST) return variant - d.u32(BRIDGE_FIRST) + 1;
  return d.u32(0);
};

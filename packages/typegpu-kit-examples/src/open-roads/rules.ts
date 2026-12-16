// Which tiles fit beside which. A road only goes on as a road and a river as a river, so a tile is
// the sides that each of them crosses

import { d, tgpu } from 'typegpu';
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

const CROSSED = tgpu.const(
  d.arrayOf(d.u32, VARIANTS.length),
  VARIANTS.map(({ roads, rivers }) => roads | (rivers << 4)),
);

/** The sides that a variant's road crosses, a bit each. */
export const roadsOf = (variant: number) => {
  'use gpu';
  return CROSSED.$[variant] & 15;
};

/** The sides that a variant's river crosses, a bit each. */
export const riversOf = (variant: number) => {
  'use gpu';
  return CROSSED.$[variant] >>> 4;
};

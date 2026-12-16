// The tiles the map is made of, and how likely each one is where

/** What a tile's weight adds up from: one number per field of the map's climate. */
export interface Traits {
  /** The natural log of the tile's weight on its own. */
  readonly weight: number;
  /** How much more likely it is where the town is dense. Default 0. */
  readonly town?: number;
  /** How much more likely it is where the land is wet. Default 0. */
  readonly wet?: number;
}

interface Tile extends Traits {
  /** The heights it is laid at, in steps of a hill. Default the lowest alone. */
  readonly levels?: readonly number[];
}

/** Ground at every height, and slopes from all but the highest. Rivers keep to those too. */
const GROUND = { levels: [0, 1, 2] };
const SLOPE = { levels: [0, 1] };

/**
 * Each tile by the name of its model. Dead ends are unlikely but there, as a road that can't go
 * on needs one.
 */
export const TILES = {
  'terrain-grass': { ...GROUND, weight: 2.6 },

  'grass-road': { ...GROUND, weight: 1, town: 2 },
  'grass-road-pedestrian': { ...GROUND, weight: -1.6, town: 2 },
  'grass-road-corner': { ...GROUND, weight: -1.5, town: 2 },
  'grass-road-junction': { ...GROUND, weight: -1, town: 2.4 },
  'grass-road-crossing': { ...GROUND, weight: -0.8, town: 2.6 },
  'grass-road-end-round': { ...GROUND, weight: -5, town: 1 },

  'dirt-path-straight': { ...GROUND, weight: -0.4, town: -2 },
  'dirt-path-corner': { ...GROUND, weight: -2.4, town: -2 },
  'dirt-path-junction': { ...GROUND, weight: -3, town: -2 },
  'dirt-path-crossing': { ...GROUND, weight: -4, town: -2 },
  'dirt-path-end': { ...GROUND, weight: -4.5, town: -2 },

  'terrain-grass-hill': { ...SLOPE, weight: -1.5 },
  'terrain-grass-corner-a': { ...SLOPE, weight: -2.5 },
  'terrain-grass-corner-b': { ...SLOPE, weight: -2.5 },
  'terrain-grass-corner-c': { ...SLOPE, weight: -2.5 },
  'grass-road-hill': { ...SLOPE, weight: -1.5, town: 2 },
  'dirt-path-hill': { ...SLOPE, weight: -2, town: -2 },

  'grass-river': { ...SLOPE, weight: 0.2, wet: 1 },
  'grass-river-corner': { ...SLOPE, weight: -1.8, wet: 1 },
  'grass-river-split': { ...SLOPE, weight: -3, wet: 1 },
  'grass-river-crossing': { ...SLOPE, weight: -4, wet: 1 },
  'grass-river-end-round': { ...SLOPE, weight: -5, wet: 1 },
  'grass-river-bridge': { ...SLOPE, weight: 0.5, wet: 1, town: 1.5 },
  'grass-river-hill': { weight: -2, wet: 1 },

  water: { weight: 2, wet: 3 },
  'water-coast-side': { weight: -1.5, wet: 1 },
  'water-coast-side-pier': { weight: -4.5, wet: 1 },
  'water-coast-corner': { weight: -2.5, wet: 1 },
  'water-coast-corner-outer': { weight: -2.5, wet: 1 },
} as const satisfies Readonly<Record<string, Tile>>;

export type TileName = keyof typeof TILES;

/** What grows on open ground. */
export const PLANTS = [
  'tree',
  'tree-tall',
  'tree-pine',
  'tree-pine-tall',
  'grass',
  'rocks',
] as const;

/** Every model in `models/tiles.glb`, tiles first. */
export const MODELS = [...(Object.keys(TILES) as TileName[]), ...PLANTS] as const;
export type ModelName = (typeof MODELS)[number];

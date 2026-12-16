// The tiles the map is made of, and how likely each one is where

/** What a tile's weight adds up from: one number per thing a cell's surroundings ask for. */
export interface Traits {
  /** The natural log of the tile's weight on its own. */
  readonly weight: number;
  /** How much more likely it is where the town is dense. Default 0. */
  readonly town?: number;
  /** How much more likely it is where the ground is steep. Default 0. */
  readonly steep?: number;
}

/** Streets keep off slopes. */
const STREET = { town: 2, steep: -5 };

/**
 * Each tile by the name of its model. Which sides a river crosses comes from the land, so its tiles
 * have no weights to speak of. Dead ends are there for roads that can't go on.
 */
export const TILES = {
  'terrain-grass': { weight: 2.6 },

  'grass-road': { ...STREET, weight: 1 },
  'grass-road-pedestrian': { ...STREET, weight: -1.6 },
  'grass-road-corner': { ...STREET, weight: -1.5 },
  'grass-road-junction': { ...STREET, weight: -1, town: 2.4 },
  'grass-road-crossing': { ...STREET, weight: -0.8, town: 2.6 },
  'grass-road-end-round': { weight: -5, town: -1 },

  'grass-river': { weight: 0 },
  'grass-river-corner': { weight: 0 },
  'grass-river-split': { weight: 0 },
  'grass-river-crossing': { weight: 0 },
  'grass-river-end-round': { weight: 0 },
  'grass-river-bridge': { weight: 0.5, town: 1.5 },
} as const satisfies Readonly<Record<string, Traits>>;

export type TileName = keyof typeof TILES;

/** The tiles drawn in place of others where a town is dense, which have the same road on them. */
export const PAVED = {
  'terrain-grass': 'terrain-sand',
  'grass-road': 'pavement-road',
  'grass-road-pedestrian': 'pavement-road-pedestrian',
  'grass-road-corner': 'pavement-road-corner',
  'grass-road-junction': 'pavement-road-junction',
  'grass-road-crossing': 'pavement-road-crossing',
  'grass-road-end-round': 'pavement-road-end-round',
  'grass-river': 'pavement-river',
  'grass-river-corner': 'pavement-river-corner',
  'grass-river-split': 'pavement-river-split',
  'grass-river-crossing': 'pavement-river-crossing',
  'grass-river-end-round': 'pavement-river-end-round',
  'grass-river-bridge': 'pavement-river-bridge',
} as const satisfies Partial<Record<TileName, string>>;

/** What grows on open ground: leaves, pines, what lies between, and what stands the heat. */
export const PLANTS = [
  'tree',
  'tree-tall',
  'tree-pine',
  'tree-pine-tall',
  'grass',
  'rocks',
  'cactus',
  'cactus-tall',
  'palm',
  'palm-short',
] as const;

/** What is built on lots beside a road, by district. Each faces −z, centred on its lot. */
export const BUILDINGS = {
  houses: ['house-a', 'house-c', 'house-h', 'house-j', 'house-l', 'house-p'],
  shops: ['shop-a', 'shop-b', 'shop-c', 'shop-d', 'shop-f', 'shop-h'],
  towers: ['tower-m', 'tower-a', 'tower-c'],
  works: ['works-h', 'works-j', 'works-n'],
} as const;
const PROPS = ['lamp', 'windmill', 'tent', 'sloop', 'ketch'] as const;
/** What drives on the roads, towards +z. */
export const CARS = [
  'sedan',
  'suv',
  'taxi',
  'van',
  'truck',
  'delivery',
  'police',
  'hatchback',
] as const;

export const TILE_NAMES = Object.keys(TILES) as TileName[];
export const GROUNDS = [...TILE_NAMES, ...Object.values(PAVED)];
export const STANDING = [...PLANTS, ...Object.values(BUILDINGS).flat(), ...PROPS];

/** Every model the scene draws, in the order its rows number them. */
export const MODELS = [...GROUNDS, ...STANDING, ...CARS];
export type ModelName = (typeof MODELS)[number];

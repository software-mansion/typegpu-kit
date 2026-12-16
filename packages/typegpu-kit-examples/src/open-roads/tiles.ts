// The tiles the map is made of, what crosses each and how likely it is where

/** What crosses a tile, and what its weight adds up from. */
export interface Traits {
  /** The sides its road crosses, a bit each from −z clockwise, and those its river does. Default 0. */
  readonly roads?: number;
  readonly rivers?: number;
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

  'grass-road': { ...STREET, roads: 0b0101, weight: 1 },
  'grass-road-pedestrian': { ...STREET, roads: 0b0101, weight: -1.6 },
  'grass-road-corner': { ...STREET, roads: 0b0110, weight: -1.5 },
  'grass-road-junction': { ...STREET, roads: 0b1011, weight: -1, town: 2.4 },
  'grass-road-crossing': { ...STREET, roads: 0b1111, weight: -0.8, town: 2.6 },
  'grass-road-end-round': { roads: 0b0001, weight: -5, town: -1 },

  'grass-river': { rivers: 0b0101, weight: 0 },
  'grass-river-corner': { rivers: 0b0110, weight: 0 },
  'grass-river-split': { rivers: 0b1101, weight: 0 },
  'grass-river-crossing': { rivers: 0b1111, weight: 0 },
  'grass-river-end-round': { rivers: 0b0001, weight: 0 },
  'grass-river-bridge': { roads: 0b0101, rivers: 0b1010, weight: 0.5, town: 1.5 },
} as const satisfies Readonly<Record<string, Traits>>;

export type TileName = keyof typeof TILES;

/** The tiles drawn in place of others where a town is dense, which have the same road on them. */
export const PAVED_TILES = {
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
} as const satisfies Record<TileName, string>;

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
export const GROUNDS = [...TILE_NAMES, ...Object.values(PAVED_TILES)];
export const STANDING = [...PLANTS, ...Object.values(BUILDINGS).flat(), ...PROPS];

/** Every model the scene draws, in the order its rows number them. */
export const MODELS = [...GROUNDS, ...STANDING, ...CARS];
export type ModelName = (typeof MODELS)[number];

/** What each draws from afar, with the detail gathered up that is finer than a pixel there. */
const afar = <N extends string>(names: readonly N[]) =>
  names.map((name) => `${name} afar` as const);
/** Every mesh in `kit.glb`, in the order they are drawn from it. The last is the cards of a deck. */
export const MESHES = [
  ...GROUNDS,
  ...STANDING,
  ...afar(STANDING),
  ...CARS,
  ...afar(CARS),
  'deck',
] as const;

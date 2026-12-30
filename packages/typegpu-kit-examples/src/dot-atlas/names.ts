// What the map calls the worlds and lengths you pass

import { WORLDS } from './geodesic.ts';

/** Names by world number, whose remainder by 4 is its kind. World 0 is the one you know. */
const NAMES = [
  'Earth Verra Pangle Oldshore Tessaly Marl Brack Inland Fenn Wold Moraine Strand Holt Dale Lea Tarn',
  'Swirl Bandolier Humbug Gale Marbling Cirro Roil Tiger Squall Mistral Zephyr Eddy Whirl Drift Ribbon Hush',
  'Rime Crackle Floe Shard Glaze Nip Verglas Craze Frazil Serac Firn Hoar Sleet Brine Crevasse Icing',
  'Pock Cinder Dimple Dent Pumice Thimble Colander Divot Basalt Crumpet Sponge Scoria Tuff Pebble Golf Moth',
].map((names) => names.split(' '));

export const nameOf = (world: number) => NAMES[world % 4][Math.floor((world % WORLDS) / 4)];

/**
 * What the scale bar measures on the way from one world to the next, and the share of the way at
 * which each begins. The last ones hold for half a second, long enough to be read twice.
 */
const LENGTHS = [
  ['4000 km', -0.13],
  ['500 km', 0.13],
  ['20 km', 0.24],
  ['200 m', 0.32],
  ['1 giraffe', 0.41],
  ['1 hair', 0.58],
  ['1 atom', 0.69],
  ['4000 km', 0.87],
  ['500 km', 1.13],
] as const;

/** The scale bar's unit `zoomed` worlds down, and how far it has grown to the next. */
export function lengthAt(zoomed: number) {
  const share = zoomed - Math.floor(zoomed);
  const next = LENGTHS.findIndex(([, start]) => start > share);
  const [unit, start] = LENGTHS[next - 1];
  return { unit, growth: (share - start) / (LENGTHS[next][1] - start) };
}

/** A dot's number, as an address would give it: the same for the same place. */
export const numberOf = ([x, y, z]: ArrayLike<number> & Iterable<number>) =>
  Math.floor(((Math.abs(x * 7919 + y * 3571 + z * 1409) * 131) % 1) * 899_999 + 100_000);

export const grouped = (n: number) => `${Math.floor(n / 1000)},${`${n % 1000}`.padStart(3, '0')}`;

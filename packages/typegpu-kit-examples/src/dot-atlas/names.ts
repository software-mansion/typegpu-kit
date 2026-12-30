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

/** What the scale bar measures on the way from one world to the next. */
const LENGTHS = [
  '4000 km',
  '1000 km',
  '200 km',
  '20 km',
  '1 km',
  '50 m',
  '1 giraffe',
  '1 cm',
  '1 hair',
  '9 atoms',
  '1 atom',
];
export const STEPS = LENGTHS.length;

/** The scale bar's unit after `steps` of them, and how far it has grown to the next. */
export function lengthAt(steps: number) {
  const step = Math.floor(steps);
  return { unit: LENGTHS[((step % STEPS) + STEPS) % STEPS], growth: steps - step };
}

/** A dot's number, as an address would give it: the same for the same place. */
export const numberOf = ([x, y, z]: ArrayLike<number> & Iterable<number>) =>
  Math.floor(((Math.abs(x * 7919 + y * 3571 + z * 1409) * 131) % 1) * 899_999 + 100_000);

export const grouped = (n: number) => `${Math.floor(n / 1000)},${`${n % 1000}`.padStart(3, '0')}`;

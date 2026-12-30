// The creatures as files, how each is built and swims, and the grid of characters each card has

import type { Grid } from './cards.ts';
import { LOOKS, type SpeciesName } from './species.ts';
import { SARDINES, type FileKey } from './terminal.ts';

export interface Kind {
  readonly file: FileKey;
  readonly name: string;
  readonly family: 'fish' | 'turtle';
  readonly species: SpeciesName | 'turtle';
  /** Half its length, columns of its grid and its cruising speed. */
  readonly size: number;
  readonly columns: number;
  readonly speed: number;
  /** Where in depth it likes to swim. */
  readonly depth: readonly [number, number];
  /** Where it goes first: x as a share of the glass, and y; and the seconds it hangs back. */
  readonly debut: readonly [number, number, number];
}

const kind = (
  species: Kind['species'],
  file: FileKey,
  name: string,
  [size, columns, speed]: readonly [number, number, number],
  depth: readonly [number, number],
  debut: readonly [number, number, number],
): Kind => ({
  family: species === 'turtle' ? 'turtle' : 'fish',
  species,
  file,
  name,
  size,
  columns,
  speed,
  depth,
  debut,
});

const SCHOOL = Array.from({ length: SARDINES }, (_, i) =>
  kind('sardine', 'sardines', `0${i + 1}`, [0.19, 14, 0.56], [0.35, 1.3], [0.84, 0.16, 0.9]),
);
export const KINDS: readonly Kind[] = [
  kind('tuna', 'tuna', 'tuna.mov', [0.86, 46, 0.5], [0.3, 0.75], [0.34, 0.36, 0]),
  kind('koi', 'koi', 'koi.json', [0.43, 30, 0.42], [0.2, 1.2], [0.8, -0.3, 0.15]),
  kind('clown', 'clown', 'clown.gif', [0.34, 24, 0.46], [0.15, 0.9], [0.12, -0.42, 1]),
  kind('angel', 'angel', 'angel.svg', [0.34, 24, 0.34], [0.7, 1.7], [0.95, 0.66, 1.3]),
  kind('puffer', 'puffer', 'puffer.zip', [0.35, 28, 0.27], [0.3, 1.1], [0.72, -0.72, 0.6]),
  kind('eel', 'env', '.env', [0.52, 36, 0.24], [1.35, 1.6], [0.95, -0.5, 1.6]),
  ...SCHOOL,
  kind('turtle', 'turtle', 'turtle.sh', [0.6, 38, 0.3], [0.9, 1.7], [0.1, 0.1, 1.9]),
];

/** Room round a creature in its tile, in half-lengths. */
export const MARGIN = 1.1;
/** Half the height a creature takes up, in half-lengths. */
const extent = (species: Kind['species']) => {
  if (species === 'turtle') return 0.62;
  if (species === 'puffer') return 1;
  if (species === 'eel') return 0.24;
  const { body, tail, dorsal, anal } = LOOKS[species];
  return Math.max(tail[0], body[0] + Math.max(dorsal[2], anal) * 0.95) + 0.03;
};
const rowsOf = ({ species, columns }: Kind) =>
  Math.max(3, Math.ceil((columns / 2) * (extent(species) / MARGIN)));

/** The weeds: x as a share of the glass, depth, height, and how far their foot is sunk. */
export const WEEDS = [
  [1, 0.1, 1.9, 0.35],
  [0.56, 1.5, 1.5, 0],
  [0.84, 1.15, 1.9, 0.05],
  [-0.9, 1.6, 1.7, 0],
  [0.12, 2.1, 1.3, 0],
  [-1.04, 0.25, 1.35, 0.3],
] as const;
export const WEED = { columns: 20, rows: 40 };
export const WALL = { columns: 220, rows: 42, cell: 0.084 };
export const FLOOR = { columns: 220, rows: 32 };
export const CRAB = { columns: 30, rows: 13, size: 0.23 };

/** Every card's grid: the fish come first, in the order of the kinds. */
export const GRIDS: readonly Grid[] = [
  ...KINDS.map((each) => ({
    family: each.family,
    columns: each.columns,
    rows: rowsOf(each),
    name: each.name,
  })),
  { family: 'crab', columns: CRAB.columns, rows: CRAB.rows },
  ...WEEDS.map(() => ({ family: 'weed', ...WEED }) as const),
  { family: 'wall', columns: WALL.columns, rows: WALL.rows },
  { family: 'sand', columns: FLOOR.columns, rows: FLOOR.rows },
];

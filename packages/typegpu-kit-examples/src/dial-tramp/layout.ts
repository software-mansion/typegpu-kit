// Where the keys, the display and the case stand, for wide and for tall pictures

/** The keys by index: the ten digits at their own number, then star, hash and call. */
export const STAR = 10;
export const HASH = 11;
export const CALL = 12;
export const KEYS = 13;

/** What a landing on each key types. */
export const FACES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '*', '#', ''] as const;
/** The letters printed under each digit. */
export const LETTERS = [
  '+',
  '',
  'ABC',
  'DEF',
  'GHI',
  'JKL',
  'MNO',
  'PQRS',
  'TUV',
  'WXYZ',
  '',
  '',
  '',
] as const;

/** Column and row of each key but the call key. */
const CELLS: readonly (readonly [column: number, row: number])[] = [
  [1, 3],
  [0, 0],
  [1, 0],
  [2, 0],
  [0, 1],
  [1, 1],
  [2, 1],
  [0, 2],
  [1, 2],
  [2, 2],
  [0, 3],
  [2, 3],
];

/** The ring's middle and the thickness of its tube, in radii of its fabric. */
export const RING = { middle: 1.17, tube: 0.1 };
/** Heights in world units, with the resting fabric at 0. */
export const HEIGHT = { deck: -0.42, floor: -1.35, table: -2.3 };

export interface Key {
  readonly x: number;
  readonly z: number;
  /** The fabric's radius at rest. */
  readonly radius: number;
}

export interface Layout {
  readonly name: 'wide' | 'tall';
  readonly keys: readonly Key[];
  /** The case's middle and size, seen from above. */
  readonly deck: { readonly x: number; readonly z: number; readonly w: number; readonly d: number };
  /** The display's middle, the side of one of its pixels, and how far it leans back in radians. */
  readonly display: {
    readonly x: number;
    readonly y: number;
    readonly z: number;
    readonly pixel: number;
    readonly lean: number;
  };
}

const grid = (
  columns: readonly number[],
  rows: readonly number[],
  call: Key,
): readonly Key[] => [
  ...CELLS.map(([column, row]) => ({ x: columns[column]!, z: rows[row]!, radius: 1 })),
  call,
];

export const WIDE: Layout = {
  name: 'wide',
  keys: grid([-5.15, -2.6, -0.05], [-3.45, -0.95, 1.55, 4.05], { x: 4.2, z: 1.75, radius: 2.3 }),
  deck: { x: 0.18, z: 0.2, w: 14.2, d: 10.7 },
  display: { x: 0.18, y: 1.75, z: -5.5, pixel: 0.117, lean: 0.3 },
};

export const TALL: Layout = {
  name: 'tall',
  keys: grid([-2.55, 0, 2.55], [-5, -2.5, 0, 2.5], { x: 0, z: 6.15, radius: 1.95 }),
  deck: { x: 0, z: 0.9, w: 8.3, d: 14.6 },
  display: { x: 0, y: 1.35, z: -6.95, pixel: 0.073, lean: 0.35 },
};

/** The key whose fabric or ring holds a point of the deck, or -1. */
export function keyAt(layout: Layout, x: number, z: number, slack = RING.middle + RING.tube) {
  return layout.keys.findIndex((key) => Math.hypot(x - key.x, z - key.z) < key.radius * slack);
}

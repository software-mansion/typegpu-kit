/**
 * The species and the matrices of who likes whom. A row is one species' taste for each of the
 * others, from 1 for drawn to it to -1 for driven off. They are not symmetric, and everything
 * that chases, wraps or flees on the screen comes from that.
 */

/** The small dots of interface life, in sRGB: the badge, unread, online, away and typing. */
export const KINDS = [
  { name: 'badge', color: 0xff2a2a, share: 0.5, size: 1.08 },
  { name: 'unread', color: 0x1e74f5, share: 0.17, size: 0.98 },
  { name: 'online', color: 0x1fae5a, share: 0.12, size: 0.98 },
  { name: 'away', color: 0xffb414, share: 0.11, size: 0.94 },
  { name: 'typing', color: 0xc3ccd6, share: 0.1, size: 0.86 },
] as const;

/** Every shade a dot of a kind keeps to, as `[red, unread, online, away, typing]` per row. */
export type Matrix = readonly (readonly number[])[];

/** The matrices by name, chosen by eye. */
export const MATRICES = {
  cells: [
    [1, -0.2, -0.2, 0.35, 0.5],
    [0.7, 0.7, -0.6, -0.5, 0],
    [0.7, 0.6, 0.6, -0.4, 0],
    [-0.8, 0.5, 0.5, 0.8, 0],
    [1, -0.4, -0.4, -0.2, -0.6],
  ],
  worms: [
    [0.9, 0.55, -0.4, -0.5, 0.2],
    [-0.35, 1, 0.6, -0.4, 0.2],
    [-0.4, -0.35, 1, 0.65, 0.2],
    [0.75, -0.4, -0.35, 0.9, 0.2],
    [0.5, 0.2, 0.5, -0.5, 0.3],
  ],
  hunters: [
    [0.85, -0.65, 0.2, -0.3, 0.3],
    [1, 0.8, -0.6, 0.1, -0.2],
    [0.3, 0.9, 0.7, -0.6, -0.2],
    [0.2, -0.4, 1, 0.6, 0.5],
    [0.7, -0.6, -0.2, 0.4, 0.1],
  ],
} as const satisfies Record<string, Matrix>;
export type MatrixName = keyof typeof MATRICES;
export const NAMES = Object.keys(MATRICES) as MatrixName[];

/** `base` with every taste but a kind's for itself nudged by up to `by`. */
export function mutate(base: Matrix, by: number, random: () => number): Matrix {
  return base.map((row, a) =>
    row.map((taste, b) => {
      const next = taste + (random() * 2 - 1) * by * (a === b ? 0.3 : 1);
      return Math.max(-1, Math.min(1, next));
    }),
  );
}

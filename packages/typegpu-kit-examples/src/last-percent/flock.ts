// Where each bird of the flock flies while they spell the warning

/** `20%` as the birds hold it, a bird per mark. */
const ROWS = [
  ' xx   xx  x  x',
  'x  x x  x   x ',
  '  x  x  x  x  ',
  ' x   x  x x   ',
  'xxxx  xx x   x',
];
const STEP = [0.062, 0.066] as const;

/** Offsets from the flock's middle, in the panorama's radians and tangents. */
export const FLOCK: readonly (readonly [number, number])[] = ROWS.flatMap((row, y) =>
  [...row].flatMap((mark, x) =>
    mark === 'x' ? [[(x - 6.5) * STEP[0], (2 - y) * STEP[1]] as const] : [],
  ),
);

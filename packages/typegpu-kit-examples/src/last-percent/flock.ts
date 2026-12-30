// Where each bird of the flock flies while they spell the warning

/** `20%` as the birds hold it, a bird per mark. */
const ROWS = [
  ' xxx   xxx   xx   x',
  'x   x x   x  xx  x ',
  '   x  x   x     x  ',
  '  x   x   x    x   ',
  ' x    x   x   x  xx',
  'xxxxx  xxx   x   xx',
];
const STEP = [0.05, 0.058] as const;

/** Offsets from the flock's middle, in the panorama's radians and tangents. */
export const FLOCK: readonly (readonly [number, number])[] = ROWS.flatMap((row, y) =>
  [...row].flatMap((mark, x) =>
    mark === 'x' ? [[(x - 9) * STEP[0], (2.5 - y) * STEP[1]] as const] : [],
  ),
);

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
const STEP = [0.058, 0.066] as const;

/** Offsets from the flock's middle, in the panorama's radians and tangents. */
export const FLOCK: readonly (readonly [number, number])[] = ROWS.flatMap((row, y) =>
  [...row].flatMap((mark, x) =>
    mark === 'x' ? [[(x - 9) * STEP[0], (2.5 - y) * STEP[1]] as const] : [],
  ),
);

/** Seconds of the flight: in from the right, `HELD` while they spell it, and away to the left. */
const FORMED = 1.35;
const HELD = 1.75;
export const FLIGHT = FORMED + HELD + 2.4;

/** Where the flock's middle is `seconds` into the flight, and how well it holds its shape. */
export function flockAt(seconds: number): readonly [x: number, formed: number] {
  if (seconds < FORMED) {
    const t = 1 - seconds / FORMED;
    return [0.63 + 1.5 * t * t, 1 - t * t];
  }
  const after = seconds - FORMED - HELD;
  const held = 0.63 - 0.02 * (seconds - FORMED);
  if (after < 0) return [held, 1];
  return [held - 0.62 * after * after, Math.max(0, 1 - after * 1.1)];
}

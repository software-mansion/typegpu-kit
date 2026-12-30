// The charge as a time of day, on the CPU: where the sun stands and what the camera's exposure is

/** The picture inside the battery: the azimuth it spans in radians, and tan(elevation) at its edges. */
export const SPAN = 2.79;
export const TOP = 0.8525;
export const BOTTOM = -0.31;
/** Where along the picture the sun stands when empty and when full, from 0 to 1. */
const EMPTY = 0.07;
const FULL = 0.93;

type Keys = readonly (readonly [at: number, value: number])[];

/** Charge in per cent to the sun's elevation in degrees. */
const ELEVATION: Keys = [
  [0, -13],
  [1, -10.5],
  [3, -7],
  [5, -4.2],
  [8, -0.9],
  [10, 0.8],
  [15, 3.4],
  [20, 6],
  [40, 15],
  [70, 29],
  [100, 36],
];

/** The sun's elevation in degrees to the binary logarithm of the exposure. */
const EXPOSURE: Keys = [
  [-13, 14.4],
  [-10.5, 13.6],
  [-7, 11.6],
  [-4.2, 9.4],
  [-0.9, 6.9],
  [0.8, 5.9],
  [3.4, 4.9],
  [6, 4.3],
  [15, 3.6],
  [36, 3.2],
];

export const clamp = (x: number, low: number, high: number) => Math.min(Math.max(x, low), high);
export const smooth = (from: number, to: number, x: number) => {
  const t = clamp((x - from) / (to - from), 0, 1);
  return t * t * (3 - 2 * t);
};

/** Reads `keys` at `at`, joined by monotone cubics, so the sun never jerks. */
function read(keys: Keys, at: number): number {
  const last = keys.length - 1;
  if (at <= keys[0]![0]) return keys[0]![1];
  if (at >= keys[last]![0]) return keys[last]![1];
  let k = 0;
  while (keys[k + 1]![0] < at) k++;
  const slope = (i: number) => (keys[i + 1]![1] - keys[i]![1]) / (keys[i + 1]![0] - keys[i]![0]);
  const tangent = (i: number) => {
    if (i === 0) return slope(0);
    if (i === last) return slope(last - 1);
    const [a, b] = [slope(i - 1), slope(i)];
    return a * b <= 0 ? 0 : (2 * a * b) / (a + b);
  };
  const [x0, y0] = keys[k]!;
  const [x1, y1] = keys[k + 1]!;
  const h = x1 - x0;
  const t = (at - x0) / h;
  return (
    y0 * (1 + 2 * t) * (1 - t) ** 2 +
    tangent(k) * h * t * (1 - t) ** 2 +
    y1 * t * t * (3 - 2 * t) +
    tangent(k + 1) * h * t * t * (t - 1)
  );
}

export const elevationOf = (charge: number) => (read(ELEVATION, charge) * Math.PI) / 180;
export const exposureOf = (charge: number) => read(EXPOSURE, read(ELEVATION, charge));

/** Where along the picture the sun stands, from 0 to 1, and back. */
export const sunAlong = (charge: number) => EMPTY + (FULL - EMPTY) * (charge / 100);
export const chargeAlong = (along: number) =>
  clamp(((along - EMPTY) / (FULL - EMPTY)) * 100, 1, 100);

/** A unit vector to the sun, with the picture's middle along -z. */
export function sunOf(charge: number): readonly [number, number, number] {
  const azimuth = (sunAlong(charge) - 0.5) * SPAN;
  const elevation = elevationOf(charge);
  return [
    Math.sin(azimuth) * Math.cos(elevation),
    Math.sin(elevation),
    -Math.cos(azimuth) * Math.cos(elevation),
  ];
}

/** Optical depth of the air straight up, by Rayleigh and Mie scattering and ozone. */
const DEPTH = [0.075, 0.155, 0.286] as const;

/** The sun's light through the air, per channel, fading as its disc goes under the horizon. */
export function sunlightOf(elevation: number): readonly number[] {
  const degrees = Math.max((elevation * 180) / Math.PI, 0);
  // Kasten and Young's air mass
  const mass = 1 / (Math.sin((degrees * Math.PI) / 180) + 0.50572 * (degrees + 6.07995) ** -1.6364);
  const shown = smooth(-0.055, 0.02, elevation);
  return DEPTH.map((depth) => Math.exp(-depth * mass) * shown);
}

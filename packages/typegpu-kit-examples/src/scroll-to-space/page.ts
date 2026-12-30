import { d } from 'typegpu';

/** 0 before `from` and 1 after `to`, either way round, and smooth between them. */
export function ease(from: number, to: number, x: number) {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
}

/** Vertical field of view, and metres from the eye to the page. */
export const FOV = 0.9;
export const PAGE = 16;
const TAN = Math.tan(FOV / 2);
/** Metres of page that fill the screen from bottom to top. */
export const SCREEN = 2 * PAGE * TAN;
/** The eye's height in the street, in metres. */
export const EYE = 3.9;

/** Screens scrolled from the bottom of the page, and the metres above the street they reach. */
const RISE: readonly (readonly [number, number])[] = [
  [1, EYE + SCREEN],
  [1.6, 46],
  [2.6, 170],
  [3.6, 700],
  [4.5, 1600],
  [5.2, 2500],
  [5.9, 3900],
  [7, 11_000],
  [8, 21_000],
  [9, 38_000],
  [10.3, 74_000],
  [11.1, 100_000],
  [12.1, 230_000],
  [13.1, 408_000],
  [14.3, 420_000],
];
/** Screens from the bottom of the page to the top. */
export const TALL = 14.3;

/** Tangents that keep the climb between the steps free of overshoot, after Fritsch and Carlson. */
const logs = RISE.map(([, metres]) => Math.log(metres));
const tangents = RISE.map((_, k) => {
  const slope = (a: number) => (logs[a + 1]! - logs[a]!) / (RISE[a + 1]![0] - RISE[a]![0]);
  if (k === 0) return SCREEN / RISE[0]![1];
  if (k === RISE.length - 1) return 0.01;
  const [a, b] = [slope(k - 1), slope(k)];
  return (2 * a * b) / (a + b);
});

/** The eye's height in metres where the page is scrolled `screens` up from its bottom. */
export function heightAt(screens: number) {
  if (screens <= 1) return EYE + Math.max(screens, -0.1) * SCREEN;
  let k = 0;
  while (k < RISE.length - 2 && screens > RISE[k + 1]![0]) k++;
  const width = RISE[k + 1]![0] - RISE[k]![0];
  const t = Math.min((screens - RISE[k]![0]) / width, 1);
  const t2 = t * t;
  const t3 = t2 * t;
  return Math.exp(
    logs[k]! * (2 * t3 - 3 * t2 + 1) +
      logs[k + 1]! * (3 * t2 - 2 * t3) +
      width * (tangents[k]! * (t3 - 2 * t2 + t) + tangents[k + 1]! * (t3 - t2)),
  );
}

/** The screens scrolled where the eye is `metres` high. */
export function screensAt(metres: number) {
  let [low, high] = [0, TALL];
  for (let i = 0; i < 24; i++) {
    const middle = (low + high) / 2;
    if (heightAt(middle) < metres) low = middle;
    else high = middle;
  }
  return low;
}

/** The bearing that the page faces, and the street's latitude and the season, in radians. */
const FACING = (303 * Math.PI) / 180;
const LATITUDE = (48 * Math.PI) / 180;
const SEASON = (14 * Math.PI) / 180;

/**
 * A unit vector towards the sun at an hour of the day, where the page faces -z. A tall page turns
 * a little, to keep the evening sun in its picture.
 */
export function towardsSun(hour: number, aspect: number) {
  const turn = ((hour - 12) * Math.PI) / 12;
  const up =
    Math.sin(LATITUDE) * Math.sin(SEASON) + Math.cos(LATITUDE) * Math.cos(SEASON) * Math.cos(turn);
  const south =
    Math.sin(LATITUDE) * Math.cos(SEASON) * Math.cos(turn) - Math.cos(LATITUDE) * Math.sin(SEASON);
  const west = Math.cos(SEASON) * Math.sin(turn);
  const bearing = Math.atan2(west, south) + Math.PI - FACING + 0.17 * ease(1.1, 0.6, aspect);
  const flat = Math.hypot(south, west);
  return d.vec3f(Math.sin(bearing) * flat, up, -Math.cos(bearing) * flat);
}

/**
 * Metres that the middle of the picture lies above the eye, on the page: the lens shifts up in the
 * street, to stand the footer at the bottom, and down in space, to keep the limb in the picture.
 */
export function shiftAt(screens: number) {
  return 2.7 * (1 - ease(0.2, 2, screens)) - 2.6 * ease(8.5, 13, screens);
}

/** Where along the page each stop is in the middle of the screen, in screens from the bottom. */
export const STOPS = {
  kite: 2.3,
  geese: 3.35,
  clouds: 5.75,
  plane: 6.85,
  frog: 7.95,
  edge: 11.2,
  station: 12.55,
  top: TALL,
} as const;

/** The layer of the air that a height in metres is in, as the address of the page names it. */
export function layerAt(metres: number) {
  if (metres < 60) return 'street';
  if (metres < 12_000) return 'troposphere';
  if (metres < 50_000) return 'stratosphere';
  if (metres < 85_000) return 'mesosphere';
  if (metres < 410_000) return 'thermosphere';
  return 'top';
}

export function readable(metres: number) {
  if (metres < 1000) return `${Math.round(metres)} m`;
  return `${(metres / 1000).toFixed(metres < 100_000 ? 1 : 0)} km`;
}

// The cat as the page sees it: where it is, how much of it shows and what it looks at

import { d } from 'typegpu';
import { ROW } from './layout.ts';
import { HEAD, mouthOf, onPage, pose, type Pose, type Stance, type Vec } from './pose.ts';

export interface Point {
  readonly x: number;
  readonly y: number;
}
export interface Box {
  readonly left: number;
  readonly top: number;
  readonly right: number;
  readonly bottom: number;
}

export const ease = (dt: number, rate: number) => 1 - Math.exp(-dt * rate);
export const smooth = (t: number) => {
  const s = Math.min(1, Math.max(0, t));
  return s * s * (3 - 2 * s);
};
export const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));

export interface Cat {
  readonly stance: Stance;
  /** Where its feet are, and points to one of its units. */
  x: number;
  y: number;
  scale: number;
  /** How much of its body shows, and of its eyes. */
  ink: number;
  glow: number;
  /**
   * Before it has eyes, two cells of the sheet stand in for them: how much of those shows, how open
   * their slits are, and how far they have become round eyes.
   */
  lit: number;
  slit: number;
  round: number;
  /** Where on the page it looks, and its pupils from straight ahead. */
  focus: Point;
  gaze: { x: number; y: number };
  pupil: number;
  pose: Pose;
}

/** A cat that nobody has seen yet. */
export function createCat(): Cat {
  const stance: Stance = {
    yaw: 0.75,
    gait: 0,
    stride: 0,
    crouch: 0.8,
    wiggle: 0,
    leap: 0,
    air: 0,
    look: 1,
    nod: 0,
    tilt: 0,
    jaw: 0,
    eyes: 0,
    belly: 0,
    sway: 0,
    lash: 0.5,
    tuck: 0,
  };
  return {
    stance,
    x: 0,
    y: 0,
    scale: 1,
    ink: 0,
    glow: 0,
    lit: 0,
    slit: 0,
    round: 0,
    focus: { x: 0, y: 0 },
    gaze: { x: 0, y: 0 },
    pupil: 0.5,
    pose: pose(stance),
  };
}

/** How quickly each part of a stance gets to where its mind wants it. */
const RATES = {
  crouch: 9,
  leap: 26,
  air: 30,
  wiggle: 40,
  jaw: 28,
  tilt: 10,
  eyes: 34,
  lash: 10,
  tuck: 10,
};
type Part = keyof typeof RATES;
const PARTS = Object.keys(RATES) as Part[];

/** Moves a cat's stance towards one, with a head that shakes in haste. */
export function settle({ stance }: Cat, to: Record<Part, number>, dt: number, shakes: boolean) {
  for (const part of PARTS) {
    const rate = shakes && part === 'tilt' ? 40 : RATES[part];
    stance[part] += (to[part] - stance[part]) * ease(dt, rate);
  }
}

/** Where on the page a point of the cat is. */
export const seen = (cat: Cat, p: Vec): Point => {
  const { x, y } = onPage(p);
  return { x: cat.x + x * cat.scale, y: cat.y - y * cat.scale };
};

/** The nearest place to `x` and `y` for the feet of a cat of this scale to have all of it in a box. */
export function within({ left, top, right, bottom }: Box, scale: number, x: number, y: number) {
  const room = Math.min(1.65 * scale, (right - left) / 2);
  const lowest = bottom - 0.16 * scale;
  return {
    x: room < 1 ? (left + right) / 2 : clamp(x, left + room, right - room),
    y: clamp(y, Math.min(top + 2.05 * scale, lowest), lowest),
  };
}

/** The middles of its eyes on the page, from left to right, and how big they are. */
export function eyesOf(cat: Cat) {
  const { at: middle, forward, up, right } = cat.pose.head;
  const eye = (side: number) =>
    seen(
      cat,
      [0, 1, 2].map(
        (n) => middle[n]! + (forward[n]! * 0.76 + up[n]! * 0.12 + right[n]! * side) * HEAD,
      ) as unknown as Vec,
    );
  const [near, far] = [eye(-0.4), eye(0.4)];
  const at: [Point, Point] = near.x < far.x ? [near, far] : [far, near];
  return { at, size: 0.28 * HEAD * cat.scale };
}

/**
 * The two cells or the eyes that they turn into, with the middle and half the size of each.
 * `cells` are the boxes of the cells.
 */
export function standIns(cat: Cat, cells: readonly d.v4f[]) {
  const eyes = eyesOf(cat);
  const mix = (a: number, b: number) => a + (b - a) * cat.round;
  return cells.map((cell, k) => {
    const eye = eyes.at[k]!;
    return d.vec4f(
      mix((cell.x + cell.z) / 2, eye.x),
      mix((cell.y + cell.w) / 2, eye.y),
      mix((cell.z - cell.x) / 2, eyes.size),
      mix(ROW / 2, eyes.size * Math.max(0.06, cat.stance.eyes)),
    );
  });
}

/** Where a flag stands that leaves the first cell with the cat, for the top of its head. */
export function over(cat: Cat, cell: d.v4f): Point {
  const head = seen(cat, cat.pose.head.at);
  const mix = (a: number, b: number) => a + (b - a) * cat.round;
  return { x: mix(cell.x, head.x - 50), y: mix(cell.y, head.y - 0.8 * cat.scale) };
}

/** The least that its head turns from the page's plane: both eyes always show. */
const ASIDE = 0.78;
/** Its heading as it faces right, a little towards the reader. */
const HEADING = 0.3;
export const headingOf = (way: number) => (way > 0 ? HEADING : Math.PI - HEADING);
/** Units from its mouth to its prey as it bites. */
const SHORT = 0.42;

/** Where its feet are as it bites what is at a point of the page at the end of a leap. */
export function landingOf(cat: Cat, at: Point, way: number): Point {
  const bite = pose({
    ...cat.stance,
    yaw: headingOf(way),
    leap: 0.55,
    crouch: 0.35,
    air: 0,
    wiggle: 0,
    look: way > 0 ? ASIDE : Math.PI - ASIDE,
    nod: -0.25,
    tilt: 0,
  });
  const mouth = onPage(mouthOf(bite));
  return { x: at.x - (mouth.x + way * SHORT) * cat.scale, y: at.y + mouth.y * cat.scale };
}

/** Turns its head and pupils to a point of the page `depth` units in front of it, or to the reader. */
export function lookAt(cat: Cat, at: Point | 'reader', depth: number, dt: number) {
  const { stance } = cat;
  const head = seen(cat, cat.pose.head.at);
  const reader = at === 'reader';
  const target = at === 'reader' ? head : at;
  cat.focus = target;
  const [dx, dy] = [(target.x - head.x) / cat.scale, (head.y - target.y) / cat.scale];
  const long = Math.hypot(dx, dy, depth);
  const want: Vec = [dx / long, dy / long + (reader ? 0.22 : 0.1), depth / long];
  let look = Math.atan2(want[2], want[0]);
  look = clamp(look, ASIDE, Math.PI - ASIDE);
  const nod = clamp(Math.asin(clamp(want[1], -1, 1)), -0.42, 0.5);
  // A head turns in one quick move, not at an even pace
  const quick = ease(dt, reader ? 20 : 11);
  stance.look += (look - stance.look) * quick;
  stance.nod += (nod - stance.nod) * quick;
  const { forward, right, up } = cat.pose.head;
  const off = (axis: Vec) =>
    (want[0] - forward[0]) * axis[0] +
    (want[1] - forward[1]) * axis[1] +
    (want[2] - forward[2]) * axis[2];
  const sharp = ease(dt, 22);
  cat.gaze.x += (clamp(off(right) * 1.1, -0.5, 0.5) - cat.gaze.x) * sharp;
  cat.gaze.y += (clamp(off(up) * 0.6, -0.16, 0.2) - cat.gaze.y) * sharp;
}

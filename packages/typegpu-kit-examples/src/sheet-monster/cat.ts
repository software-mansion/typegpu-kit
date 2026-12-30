// The cat as the page sees it: where it is, how much of it shows and what it looks at

import { onPage, pose, type Pose, type Stance, type Vec } from './pose.ts';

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
    sit: 0,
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
  };
  return {
    stance,
    x: 0,
    y: 0,
    scale: 1,
    ink: 0,
    glow: 0,
    gaze: { x: 0, y: 0 },
    pupil: 0.5,
    pose: pose(stance),
  };
}

/** Where on the page a point of the cat is. */
export const seen = (cat: Cat, p: Vec): Point => {
  const { x, y } = onPage(p);
  return { x: cat.x + x * cat.scale, y: cat.y - y * cat.scale };
};

/** Turns its head and pupils to a point of the page `depth` units in front of it, or to the reader. */
export function lookAt(cat: Cat, at: Point | 'reader', depth: number, dt: number) {
  const { stance } = cat;
  const head = seen(cat, cat.pose.head.at);
  const reader = at === 'reader';
  const target = at === 'reader' ? head : at;
  const [dx, dy] = [(target.x - head.x) / cat.scale, (head.y - target.y) / cat.scale];
  const long = Math.hypot(dx, dy, depth);
  const want: Vec = [dx / long, dy / long + (reader ? 0.22 : 0.1), depth / long];
  let look = Math.atan2(want[2], want[0]);
  look = clamp(look, stance.yaw - 1.75, stance.yaw + 1.75);
  const nod = clamp(Math.asin(clamp(want[1], -1, 1)), -0.7, 0.75);
  // A head turns in one quick move, not at an even pace
  const quick = ease(dt, reader ? 9 : 11);
  stance.look += (look - stance.look) * quick;
  stance.nod += (nod - stance.nod) * quick;
  const { forward, right, up } = cat.pose.head;
  const off = (axis: Vec) =>
    (want[0] - forward[0]) * axis[0] +
    (want[1] - forward[1]) * axis[1] +
    (want[2] - forward[2]) * axis[2];
  const sharp = ease(dt, 22);
  cat.gaze.x += (clamp(off(right) * 1.1, -0.5, 0.5) - cat.gaze.x) * sharp;
  cat.gaze.y += (clamp(off(up) * 0.8, -0.3, 0.3) - cat.gaze.y) * sharp;
}

// How nobody moves: poses as functions of time, each writing the whole body

import { vec3, type Vec3 } from 'math';
import type { Pose } from './body.ts';

const TAU = Math.PI * 2;
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const ramp = (from: number, to: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
};
const set = (out: Vec3, x: number, y: number, z: number) => {
  out[0] = x;
  out[1] = y;
  out[2] = z;
};

/** Metres of a full walking cycle, two steps. */
export const STRIDE = 1.16;
/** Ankle height standing, and half the way between the feet. */
const [ANKLE, APART] = [0.09, 0.1];

export const stand = (): Pose => ({
  x: 0,
  z: 0,
  turn: 0,
  hips: [0, -0.01, 0],
  tilt: [0, 0, 0],
  bend: [0, 0, 0],
  nod: [0, 0, 0],
  handL: [0.25, -0.27, 0.04],
  handR: [-0.25, -0.27, 0.04],
  elbowL: [0.5, -0.1, -1],
  elbowR: [-0.5, -0.1, -1],
  footL: [APART, ANKLE, 0],
  footR: [-APART, ANKLE, 0],
  pitchL: 0,
  pitchR: 0,
  grasp: [0, 1, 0],
  grasping: 0,
  hands: 0,
  breath: 0,
});

/** Arms hanging, a little away from the body. */
function hang(pose: Pose, t: number) {
  const drift = Math.sin(t * 1.3) * 0.012;
  set(pose.handL, 0.27, -0.26, 0.05 + drift);
  set(pose.handR, -0.27, -0.26, 0.05 - drift);
  set(pose.elbowL, 0.6, 0, -1);
  set(pose.elbowR, -0.6, 0, -1);
}
/** A hand on the hip of `side`, 1 for the wearer's left, its elbow out. */
function akimbo(pose: Pose, side: 1 | -1) {
  set(side > 0 ? pose.handL : pose.handR, side * 0.232, -0.185, 0.03);
  set(side > 0 ? pose.elbowL : pose.elbowR, side, 0.15, -0.32);
}

/** All the weight on one leg: the hip pushed out over it, the shoulders tipped the other way. */
function lean(pose: Pose, side: number, depth = 1) {
  set(pose.hips, side * 0.062 * depth, -0.018, 0.012);
  set(pose.tilt, -0.02, -side * 0.1 * depth, side * 0.13 * depth);
  set(pose.bend, -0.03, side * 0.12 * depth, -side * 0.2 * depth);
  set(pose.nod, 0, side * 0.1, side * 0.06);
  const free = -side;
  const standing = side > 0 ? pose.footL : pose.footR;
  const resting = side > 0 ? pose.footR : pose.footL;
  set(standing, side * 0.055, ANKLE, 0);
  set(resting, free * 0.15, ANKLE + 0.012, 0.15 * depth);
  pose.pitchL = side > 0 ? 0 : 0.16;
  pose.pitchR = side > 0 ? 0.16 : 0;
}

/** Breathing, weight on one hip and a hand on it, now and then changing over. */
export function idle(pose: Pose, t: number) {
  const shift = Math.sin(t * 0.62 + 1.7);
  const side = Math.sign(shift || 1) * Math.min(1, Math.abs(shift) * 3.2);
  lean(pose, -side);
  hang(pose, t);
  akimbo(pose, side > 0 ? -1 : 1);
  pose.tilt[1] += Math.sin(t * 0.9) * 0.03;
}

/** Ways of walking: on, backwards, or with a kick and a landing in the first step. */
export type Gait = 'walk' | 'back' | 'strut';

/** A catwalk step, `done` full strides in, the feet almost on one line. */
export function walk(pose: Pose, done: number, gait: Gait) {
  const back = gait === 'back';
  // Sets off as the left foot leaves the floor
  const cycles = done + 0.55;
  const kick = gait === 'strut' ? 1 - ramp(0.42, 0.62, done) : 0;
  const landing = gait === 'strut' ? Math.exp(-(((done - 0.54) / 0.1) ** 2)) : 0;
  const swing = Math.sin(cycles * TAU);
  const feet = (offset: number, side: 1 | -1, out: Vec3) => {
    const p = (((cycles + offset) % 1) + 1) % 1;
    const stance = 0.58;
    const half = (STRIDE * stance) / 2;
    if (p < stance) {
      set(out, side * 0.035, ANKLE, mix(half, -half, p / stance));
      return Math.max(0, p / stance - 0.72) * 1.6;
    }
    const s = (p - stance) / (1 - stance);
    const lift = Math.sin(s * Math.PI);
    set(
      out,
      side * (0.035 + lift * 0.035),
      ANKLE + lift * (0.1 + kick * 0.17),
      mix(-half, half, ramp(0, 1, s)),
    );
    out[2] += lift * ramp(0.1, 0.6, s) * kick * 0.36;
    return mix(0.6, -0.25 - kick * 0.35, s);
  };
  pose.pitchL = feet(0, 1, pose.footL);
  pose.pitchR = feet(0.5, -1, pose.footR);
  if (back) {
    pose.pitchL *= 0.4;
    pose.pitchR *= 0.4;
  }
  // Over the leg that bears the weight: p 0.29 is the middle of the left one's stance
  const over = Math.cos((cycles - 0.29) * TAU);
  set(
    pose.hips,
    over * 0.055,
    -0.034 + Math.cos((cycles - 0.29) * 2 * TAU) * 0.024 - landing * 0.05,
    0.01,
  );
  set(pose.tilt, 0.02 - kick * 0.08, -swing * 0.16 - Math.cos(cycles * TAU) * 0.12, over * 0.13);
  set(
    pose.bend,
    -0.05,
    (swing * 0.12 + Math.cos(cycles * TAU) * 0.26) * (1 - kick * 0.7),
    -over * 0.15,
  );
  set(pose.nod, 0, 0, 0);
  const arm = Math.cos(cycles * TAU);
  const reach = 0.2 + kick * 0.12;
  const rise = Math.abs(arm) * (0.03 + kick * 0.05) - 0.25;
  set(pose.handL, 0.265 + kick * 0.05, rise, 0.03 - arm * reach);
  set(pose.handR, -0.265 - kick * 0.05, rise, 0.03 + arm * reach);
  set(pose.elbowL, 0.55, 0, -1);
  set(pose.elbowR, -0.55, 0, -1);
}

/** On one toe, arms rising as a skirt does, `u` through the spin. */
export function twirl(pose: Pose, u: number) {
  const up = ramp(0, 0.25, u) * (1 - ramp(0.82, 1, u));
  set(pose.hips, -0.03, -0.03 + up * 0.075, 0);
  set(pose.tilt, -0.02, 0, -0.04);
  set(pose.bend, -0.08, 0.14, 0.05);
  set(pose.nod, 0, 0.3, 0);
  set(pose.footR, -0.03, ANKLE + up * 0.07, 0);
  set(pose.footL, mix(0.12, 0.05, up), ANKLE + up * 0.16, mix(0.1, -0.05, up));
  pose.pitchR = up * 0.6;
  pose.pitchL = up * 0.8;
  // One arm curved up over the head, the other before the body
  set(pose.handL, 0.4 - up * 0.2, -0.12 + up * 0.6, 0.16);
  set(pose.handR, -0.38 + up * 0.08, -0.14 + up * 0.08, 0.16 + up * 0.14);
  set(pose.elbowL, 1, -0.7 + up * 0.6, -0.5);
  set(pose.elbowR, -0.3, -0.7, -0.7);
}

/**
 * An editorial pose held still: a hip far out, one hand on it, the other to the unseen hair, `on`
 * of the way there with the arms wide.
 */
export function vogue(pose: Pose, t: number, on: number) {
  lean(pose, -1, 1.25);
  akimbo(pose, -1);
  set(pose.handL, 0.19, 0.42 + Math.sin(t * 1.4) * 0.006, 0.08);
  set(pose.elbowL, 1, 0.35, 0.1);
  const wide = 1 - on;
  pose.handR[0] -= wide * 0.24;
  pose.handR[1] += wide * 0.16;
  pose.handL[0] += Math.sin(on * Math.PI) * 0.25;
  pose.handL[1] -= wide * 0.3;
  pose.bend[0] = -0.1;
}

/** Both hands smooth the skirt down over the thighs, twice, `u` through it. */
export function smoothDown(pose: Pose, u: number) {
  const stroke = ((u * 2) % 1) * 1.15;
  const down = ramp(0.1, 0.8, stroke);
  const bow = ramp(0, 0.12, u) * (1 - ramp(0.86, 1, u));
  pose.hands = Math.sin(down * Math.PI);
  set(pose.hips, Math.sin(u * TAU) * 0.02, -0.03, -0.05 * bow);
  set(pose.tilt, 0.1 * bow, Math.sin(u * TAU * 2) * 0.1, 0);
  set(pose.bend, 0.24 * bow, 0, Math.sin(u * TAU) * 0.05);
  set(pose.nod, 0.4 * bow, 0, 0);
  const out = 0.02 * Math.sin(down * Math.PI);
  set(pose.handL, 0.17 + out, mix(-0.12, -0.36, down), 0.16);
  set(pose.handR, -0.17 - out, mix(-0.12, -0.36, down), 0.16);
  set(pose.elbowL, 0.9, 0, -0.6);
  set(pose.elbowR, -0.9, 0, -0.6);
  set(pose.footL, 0.08, ANKLE, 0.02);
  set(pose.footR, -0.08, ANKLE, -0.02);
  pose.pitchL = pose.pitchR = 0;
}

/** Waits for an apology: both hands on the hips and a toe tapping, `t` seconds in. */
export function huff(pose: Pose, t: number) {
  lean(pose, 1, 1.1);
  akimbo(pose, 1);
  akimbo(pose, -1);
  const tap = Math.max(0, Math.sin(t * TAU * 2.4));
  pose.pitchR = 0.1 - tap * 0.45;
  pose.footR[1] += tap * 0.03;
  set(pose.nod, 0.05, 0.25, 0.1);
}

/** Takes a coat by its lapels and settles it on the shoulders with two short tugs, `u` through. */
export function lapels(pose: Pose, u: number) {
  lean(pose, 1, 0.7);
  const on = ramp(0, 0.25, u) * (1 - ramp(0.82, 1, u));
  const tug = Math.max(0, Math.sin(u * TAU * 2 - 1.4)) ** 2 * on;
  set(pose.handL, mix(0.27, 0.085, on), mix(-0.26, 0.11, on) - tug * 0.05, mix(0.05, 0.175, on));
  set(pose.handR, mix(-0.27, -0.085, on), mix(-0.26, 0.11, on) - tug * 0.05, mix(0.05, 0.175, on));
  set(pose.elbowL, 1, -0.5, -0.2);
  set(pose.elbowR, -1, -0.5, -0.2);
  pose.bend[0] = -0.06 + tug * 0.05;
  pose.nod[0] = -0.12 * on;
}

/** A bounce from foot to foot with pumping arms, for a hoodie. */
export function groove(pose: Pose, t: number) {
  const beat = t * TAU * 0.95;
  const s = Math.sin(beat);
  const dip = Math.cos(beat * 2);
  set(pose.hips, s * 0.09, -0.075 + dip * 0.045, 0);
  set(pose.tilt, 0.06, s * 0.3, s * 0.12);
  set(pose.bend, 0.08 + dip * 0.07, -s * 0.45, -s * 0.14);
  set(pose.nod, 0.12 + dip * 0.16, -s * 0.2, s * 0.1);
  const left = Math.max(0, -s);
  const right = Math.max(0, s);
  set(pose.footL, 0.17 + left * 0.03, ANKLE + left * 0.12, 0.02 + left * 0.1);
  set(pose.footR, -0.17 - right * 0.03, ANKLE + right * 0.12, 0.02 + right * 0.1);
  pose.pitchL = left * 0.4;
  pose.pitchR = right * 0.4;
  set(pose.handL, 0.26 + left * 0.06, -0.02 + s * 0.17, 0.27 + s * 0.08);
  set(pose.handR, -0.26 - right * 0.06, -0.02 - s * 0.17, 0.27 - s * 0.08);
  set(pose.elbowL, 0.9, -0.8, -0.5);
  set(pose.elbowR, -0.9, -0.8, -0.5);
}

/** Arms straight up, wriggling into something that comes down over them, `u` through it. */
export function putOn(pose: Pose, u: number) {
  const up = 1 - ramp(0.62, 0.95, u);
  const wriggle = Math.sin(u * TAU * 3.5) * ramp(0.35, 0.5, u) * (1 - ramp(0.85, 1, u));
  set(pose.hips, wriggle * 0.05, -0.012, 0);
  set(pose.tilt, 0, 0, wriggle * 0.14);
  set(pose.bend, 0, wriggle * 0.1, -wriggle * 0.22);
  set(pose.nod, 0, 0, 0);
  set(
    pose.handL,
    mix(0.27, 0.25, up),
    mix(-0.26, 0.58, up),
    mix(0.05, 0.02, up) + Math.sin(up * Math.PI) * 0.2,
  );
  set(
    pose.handR,
    mix(-0.27, -0.25, up),
    mix(-0.26, 0.58, up),
    mix(0.05, 0.02, up) + Math.sin(up * Math.PI) * 0.2,
  );
  set(pose.elbowL, 1, 0, -0.4);
  set(pose.elbowR, -1, 0, -0.4);
  set(pose.footL, 0.09, ANKLE, 0);
  set(pose.footR, -0.09, ANKLE, 0);
  pose.pitchL = pose.pitchR = 0;
}

/** A small curtsy, holding the skirt out, `u` through it. */
export function curtsy(pose: Pose, u: number) {
  const dip = Math.sin(ramp(0, 1, u) * Math.PI);
  set(pose.hips, 0, -0.015 - dip * 0.13, -0.02);
  set(pose.tilt, 0.06 * dip, 0, 0);
  set(pose.bend, 0.16 * dip, 0, 0.1 * dip);
  set(pose.nod, 0.35 * dip, 0, 0.12 * dip);
  set(pose.footL, 0.06, ANKLE, 0.1 * dip);
  set(pose.footR, -0.03, ANKLE + 0.04 * dip, -0.22 * dip);
  pose.pitchL = 0;
  pose.pitchR = 0.7 * dip;
  set(pose.handL, 0.27 + dip * 0.14, -0.26 + dip * 0.06, 0.05);
  set(pose.handR, -0.27 - dip * 0.14, -0.26 + dip * 0.06, 0.05);
  set(pose.elbowL, 0.7, 0.2, -0.8);
  set(pose.elbowR, -0.7, 0.2, -0.8);
}

/** Looks down at what is worn, arms out of its way, `u` through it. */
export function looksDown(pose: Pose, u: number, t: number) {
  idle(pose, 2 + t * 0.4);
  const look = Math.sin(Math.min(1, u * 1.15) * Math.PI);
  pose.bend[0] += look * 0.14;
  pose.nod[0] += look * 0.5;
  const spread = ramp(0.1, 0.4, u) * (1 - ramp(0.7, 1, u));
  pose.handL[0] = mix(pose.handL[0], 0.38, spread);
  pose.handR[0] = mix(pose.handR[0], -0.38, spread);
  pose.handL[1] = mix(pose.handL[1], -0.12, spread);
  pose.handR[1] = mix(pose.handR[1], -0.12, spread);
}

/** Can't breathe in it: elbows in, stiff little wriggles, then a breath let go, `u` through it. */
export function squeezed(pose: Pose, u: number, t: number) {
  const on = ramp(0, 0.15, u) * (1 - ramp(0.76, 0.84, u));
  const gasp = ramp(0.78, 0.84, u) * (1 - ramp(0.9, 1, u));
  const wriggle = Math.sin(t * 21) * on;
  idle(pose, 2);
  set(pose.hips, wriggle * 0.014, on * 0.02 - gasp * 0.05, 0);
  set(pose.tilt, 0, wriggle * 0.09, 0);
  set(pose.bend, gasp * 0.3 - on * 0.1, -wriggle * 0.1, wriggle * 0.03);
  set(pose.handL, 0.2 + gasp * 0.12, -0.3, 0.1);
  set(pose.handR, -0.2 - gasp * 0.12, -0.3, 0.1);
  set(pose.elbowL, 0.25, 0, -1);
  set(pose.elbowR, -0.25, 0, -1);
  pose.breath = on - gasp;
}

/** Lost in it: looks down, then holds up one long sleeve and shakes it, `u` through it. */
export function swamped(pose: Pose, u: number, t: number) {
  idle(pose, 2 + t * 0.4);
  const look = Math.sin(Math.min(1, u * 1.15) * Math.PI);
  pose.bend[0] += look * 0.12;
  pose.nod[0] += look * 0.5;
  const up = ramp(0.22, 0.42, u) * (1 - ramp(0.84, 1, u));
  const shake = Math.sin(t * 19) * ramp(0.45, 0.52, u) * (1 - ramp(0.74, 0.82, u));
  pose.handL[0] = mix(pose.handL[0], 0.36, up);
  pose.handL[1] = mix(pose.handL[1], 0.14 + shake * 0.05, up);
  pose.handL[2] = mix(pose.handL[2], 0.24, up);
  pose.elbowL[1] = mix(pose.elbowL[1], -0.8, up);
}

const LIMBS = [
  'hips',
  'tilt',
  'bend',
  'nod',
  'handL',
  'handR',
  'elbowL',
  'elbowR',
  'footL',
  'footR',
] as const satisfies readonly (keyof Pose)[];

/** Moves `pose` a share `by` of the way to `goal`, but for where it stands and faces. */
export function ease(pose: Pose, goal: Pose, by: number) {
  for (const limb of LIMBS) {
    for (let k = 0; k < 3; k++) pose[limb][k] = mix(pose[limb][k]!, goal[limb][k]!, by);
  }
  vec3.copy(pose.grasp, goal.grasp);
  pose.grasping = mix(pose.grasping, goal.grasping, by);
  pose.hands = goal.hands;
  pose.pitchL = mix(pose.pitchL, goal.pitchL, by);
  pose.pitchR = mix(pose.pitchR, goal.pitchR, by);
}

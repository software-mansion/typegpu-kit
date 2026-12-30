// Moves the nine colleagues: a pose for everything someone may be up to, small habits on top, and
// springs between them, so a fast drag knocks people over and wakes them again

import { clock, type Scope } from '@typegpu/kit';
import { d } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { Pose, POSE_FLOATS } from './body.ts';
import type { Act } from './cast.ts';
import { COUNT } from './window.ts';

/** Where each part starts among a pose's floats. */
const AT = {
  head: 0,
  eyes: 3,
  turn: 4,
  chest: 8,
  mouth: 11,
  left: 12,
  smile: 15,
  right: 16,
  shades: 19,
  leftElbow: 20,
  cap: 23,
  rightElbow: 24,
  hat: 27,
  mug: 28,
  tilt: 31,
  lamp: 32,
  screen: 33,
  sink: 34,
  dog: 35,
} as const;

const SPRING = { stiffness: 130, damping: 14 };
/** An arm's upper half, about as long as its lower. */
const ARM = 0.52;

type Point = readonly [number, number, number];

export interface Role {
  act: Act;
  /** How dark it is outside, from 0 to 1. */
  night: number;
}

/** Writes the pose of `act` at `t` seconds of someone's own time into `out`. */
function pose(out: Float32Array, { act, night }: Role, t: number, who: number) {
  const put = (at: number, [x, y, z]: Point) => {
    out[at] = x;
    out[at + 1] = y;
    out[at + 2] = z;
  };
  const face = (yaw: number, pitch: number, roll: number) =>
    out.set(quat.fromEuler(pitch, yaw, roll, 'yxz'), AT.turn);
  const { sin, max, abs } = Math;
  const breath = sin(t * 1.9) * 0.012;

  // At work: upright, eyes on the screen, typing in bursts
  const typing = max(0, sin(t * 0.9 + who)) > 0.25 ? 1 : 0;
  put(AT.head, [sin(t * 0.7) * 0.03, 1.36 + breath, -0.24]);
  face(sin(t * 0.55) * 0.28, 0.1 + sin(t * 1.1) * 0.05, sin(t * 0.8) * 0.06);
  put(AT.chest, [0, 0.44 + breath, -0.5]);
  put(AT.left, [-0.27, 0.17 + typing * max(0, sin(t * 17)) * 0.08, 0.36]);
  put(AT.right, [0.27, 0.17 + typing * max(0, sin(t * 17 + 2.6)) * 0.08, 0.36]);
  put(AT.mug, [-0.98, 0.17, 0.3]);
  out[AT.tilt] = 0;
  out[AT.eyes] = (t * 0.31 + who * 0.37) % 1 < 0.035 ? 0 : 1;
  out[AT.mouth] = 0;
  out[AT.smile] = 0.7;
  out[AT.shades] = out[AT.cap] = out[AT.hat] = out[AT.sink] = out[AT.dog] = 0;
  out[AT.lamp] = night;
  out[AT.screen] = 0.25 + night * 0.75;

  if (act === 'asleep') {
    const snore = sin(t * 1.9) * 0.5 + 0.5;
    const side = who % 2 ? 1 : -1;
    put(AT.head, [0.08 * side, 0.64 + snore * 0.025, 0.3]);
    face(0.12 * side, -0.12, side * -1.28);
    put(AT.chest, [-0.1 * side, 0.32 + snore * 0.03, -0.42]);
    put(AT.left, [-0.74, 0.15, 0.3]);
    put(AT.right, [0.74, 0.15, 0.36]);
    out[AT.eyes] = 0;
    out[AT.mouth] = snore > 0.35 ? 0.42 * snore : 0.31;
    out[AT.smile] = 0;
    out[AT.cap] = 1;
    // Two of them never got as far as the switch
    out[AT.lamp] = night * (who === 1 || who === 7 ? 1 : 0.4);
    out[AT.screen] = night * 1.25;
  } else if (act === 'yawn') {
    const gape = max(0, sin(t * 1.25)) ** 0.5;
    put(AT.head, [0.04, 1.3 + gape * 0.05 + breath, -0.2]);
    face(sin(t * 0.5) * 0.12, 0.16 - gape * 0.38, 0.16 + sin(t * 0.6) * 0.08);
    put(AT.right, [0.42 + gape * 0.18, 0.2 + gape * 1.45, 0.3 - gape * 0.45]);
    out[AT.eyes] = 0.5 - gape * 0.5;
    out[AT.mouth] = gape;
    out[AT.smile] = 0;
    out[AT.cap] = 1;
  } else if (act === 'coffee') {
    const sip = max(0, sin(t * 1.4)) ** 0.6;
    put(AT.right, [0.44 - sip * 0.12, 0.55 + sip * 0.38, 0.34]);
    put(AT.mug, [0.25 - sip * 0.13, 0.6 + sip * 0.44, 0.42 + sip * 0.02]);
    out[AT.tilt] = sip * -0.3;
    face(-0.05, 0.05 - sip * 0.24, 0.05);
    out[AT.eyes] = 0.72 - sip * 0.5;
    out[AT.smile] = 0.5;
  } else if (act === 'shades') {
    put(AT.head, [sin(t * 0.8) * 0.04, 1.34 + abs(sin(t * 2.4)) * 0.03, -0.32]);
    face(sin(t * 0.8) * 0.3, -0.12, sin(t * 1.2) * 0.1);
    out[AT.shades] = 1;
    out[AT.smile] = 1;
  } else if (act === 'party') {
    const hop = abs(sin(t * 4.2));
    put(AT.head, [sin(t * 4.2) * 0.12, 1.24 + hop * 0.12, -0.26]);
    face(sin(t * 2.1) * 0.3, -0.05, sin(t * 4.2) * 0.2);
    put(AT.chest, [sin(t * 4.2) * 0.05, 0.42 + hop * 0.12, -0.5]);
    put(AT.left, [-0.86 + sin(t * 4.2) * 0.12, 1.5 + hop * 0.22, -0.2]);
    put(AT.right, [0.86 + sin(t * 4.2) * 0.12, 1.5 + (1 - hop) * 0.22, -0.2]);
    out[AT.mouth] = 0.55 + hop * 0.3;
    out[AT.smile] = 1;
    out[AT.hat] = 1;
  } else if (act === 'dog') {
    out[AT.sink] = 1;
    out[AT.dog] = 1 + sin(t * 9) * 0.012;
  } else if (act === 'cheers') {
    const lift = sin(t * 2.2) * 0.06;
    put(AT.head, [-0.05, 1.36 + breath, -0.3]);
    face(0.2, -0.1, 0.12 + sin(t * 1.1) * 0.06);
    put(AT.right, [0.74, 1.12 + lift, 0.1]);
    put(AT.mug, [0.62, 1.24 + lift, 0.26]);
    out[AT.eyes] = 0;
    out[AT.smile] = 1;
    out[AT.lamp] = 0;
  } else if (act === 'free') {
    // Feet up, or as good as
    put(AT.head, [sin(t * 1.3) * 0.05, 1.36 + breath, -0.36]);
    face(sin(t * 0.8) * 0.22, -0.16, sin(t * 1.3) * 0.12);
    put(AT.left, [-0.62, 1.32, -0.62]);
    put(AT.right, [0.62, 1.32, -0.62]);
    out[AT.eyes] = 0;
    out[AT.smile] = 1;
    out[AT.screen] = 0;
    out[AT.lamp] = 0;
  }
}

/** Bends an elbow between a shoulder and a hand, out and down. */
function bend(out: Float32Array, hand: number, elbow: number, side: number) {
  const s = [out[AT.chest]! + 0.4 * side, out[AT.chest + 1]! + 0.06, out[AT.chest + 2]! + 0.04];
  const way = [out[hand]! - s[0]!, out[hand + 1]! - s[1]!, out[hand + 2]! - s[2]!];
  const far = Math.hypot(...way);
  const slack = Math.sqrt(Math.max(0.01, ARM * ARM - (far * far) / 4));
  // Raised hands push the elbow outwards more than down
  const raised = Math.min(1, Math.max(0, way[1]!));
  const hang = [side * (0.7 + raised * 0.4), -0.75 + raised * 0.6, 0.1];
  const along = (hang[0]! * way[0]! + hang[1]! * way[1]! + hang[2]! * way[2]!) / (far * far + 1e-4);
  const off = hang.map((h, i) => h - along * way[i]!);
  const size = Math.hypot(...off) + 1e-4;
  for (let i = 0; i < 3; i++) out[elbow + i] = s[i]! + way[i]! / 2 + (off[i]! / size) * slack;
}

export function createActing(root: Scope) {
  const poses = root.createBuffer(d.arrayOf(Pose, COUNT)).$usage('uniform');
  const shown = new Float32Array(COUNT * POSE_FLOATS);
  const target = new Float32Array(POSE_FLOATS);
  const actors = Array.from({ length: COUNT }, (_, i) => ({
    now: shown.subarray(i * POSE_FLOATS, (i + 1) * POSE_FLOATS),
    spring: undefined as ReturnType<typeof clock.spring<Float32Array>> | undefined,
  }));

  return {
    poses,
    /** Moves everyone `dt` seconds towards what their role asks for. */
    update(roles: readonly Role[], seconds: number, dt: number) {
      actors.forEach((actor, i) => {
        pose(target, roles[i]!, seconds + i * 1.7, i);
        const { now } = actor;
        if (actor.spring) actor.spring.step(target, dt);
        else {
          now.set(target);
          actor.spring = clock.spring({ ...SPRING, value: now });
        }
        const turn = now.subarray(AT.turn, AT.turn + 4);
        quat.normalize(turn, turn);
        // Eyes blink faster than a head turns, and nothing overshoots into the desk
        now[AT.eyes] = target[AT.eyes]!;
        now[AT.head + 1] = Math.max(now[AT.head + 1]!, 0.58);
        bend(now, AT.left, AT.leftElbow, -1);
        bend(now, AT.right, AT.rightElbow, 1);
      });
      poses.write(shown.buffer);
    },
  };
}

export type { Act };

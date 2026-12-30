// The shape of the invisible body under the sheet: a head, a skirt and two arms, as cones

import { clock } from '@typegpu/kit';
import { HEAD, type Vec3 } from './layout.ts';

export interface Body {
  /** The middle of its head. */
  readonly head: Vec3;
  /** Its size, 1 when it is full of itself, and how much wider its skirt is than that. */
  readonly size: number;
  readonly swell: number;
  /** How far it leans to its right and away from us, and its turn, all in radians. */
  readonly tilt: number;
  readonly pitch: number;
  readonly yaw: number;
  /** How far each arm is lifted, from 0 to 1, and where in a wave a lifted one is. */
  readonly arms: readonly number[];
  readonly wave: number;
}

/** A place on the body: down from the head, to its side and out of its front. */
const placeOn = (body: Body, far: number, side = 0, front = 0): Vec3 => {
  const { head, size, tilt, pitch, yaw } = body;
  const right = side * Math.cos(yaw) + front * Math.sin(yaw);
  const out = front * Math.cos(yaw) - side * Math.sin(yaw);
  return [
    head[0] + (right - tilt * far) * size,
    head[1] - far * size,
    head[2] + (out - pitch * far) * size,
  ];
};

const armOf = (body: Body, side: number, lifted: number) => {
  const { size, wave } = body;
  const down = 1.35 - lifted * 1.35 + wave * lifted * side;
  const hand = placeOn(body, down, side * (0.8 + lifted * 0.85), 0.3 + lifted * 0.15);
  return { a: [...placeOn(body, 0.95, side * 0.55), 0.3 * size], b: [...hand, 0.24 * size] };
};

/** The cones the sheet lies over: the head, the skirt, and the arms. */
export const conesOf = (body: Body) => {
  const { head, size, swell, arms } = body;
  return [
    { a: [...head, HEAD * size], b: [...placeOn(body, 0.1), HEAD * size] },
    {
      a: [...placeOn(body, 0.6), 0.74 * size * swell],
      b: [...placeOn(body, 2), 0.92 * size * swell],
    },
    armOf(body, -1, arms[0]),
    armOf(body, 1, arms[1]),
  ];
};

/** How the body holds itself, on top of where it looks and goes. */
export function createPosture() {
  const arms = [0, 0];
  let lifted: readonly [number, number] = [0, 0];
  let turn = 0;
  let lean = 0;
  let leaning = 0;
  return {
    /** How far its left and right arm are lifted now. */
    arms,
    /** How far it means to turn away, and how far it leans now, in radians. */
    get turn() {
      return turn;
    },
    get lean() {
      return leaning;
    },
    /** Lifts its left and right arm, each from 0 to 1. */
    raise(left: number, right = left) {
      lifted = [left, right];
    },
    /** Turns it away by `away` and leans it by `over`, in radians. */
    shrink(away: number, over: number) {
      turn = away;
      lean = over;
    },
    step(dt: number) {
      for (const k of [0, 1]) arms[k] += (lifted[k] - arms[k]) * clock.ease(dt, 8);
      leaning += (lean - leaning) * clock.ease(dt, 6);
    },
  };
}

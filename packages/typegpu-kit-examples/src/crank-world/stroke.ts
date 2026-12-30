import type { cameras } from '@typegpu/kit';
import type { Crank } from './crank.ts';
import { ARM, HUB } from './device.ts';

const TAU = Math.PI * 2;
/** Seconds the middle of a free circle takes to follow the pointer. */
const FOLLOW = 0.45;
/** The least radius a stroke turns about, as a share of the picture's height. */
const LEAST = 0.05;
/** Pointer moves a second, about, for the middle of a free circle. */
const MOVES = 60;

const nearest = (angle: number) => angle - TAU * Math.round(angle / TAU);

/**
 * Turns strokes into the crank's. One that starts at the crank moves its grip along the circle it
 * makes in the picture. One that starts elsewhere turns it by going round in circles of any size.
 */
export function createStroke(view: Pick<cameras.CpuView, 'projectAt'>, crank: Crank) {
  const hub = [0, 0, 0];
  const top = [0, 0, 0];
  const front = [0, 0, 0];
  const middle = { x: 0, y: 0 };
  const last = { x: 0, y: 0, angle: 0 };
  let gripped = false;

  /** The crank angle whose grip lies nearest under a point, and how far out it is in arms. */
  const onCrank = (x: number, y: number, aspect: number) => {
    const [hx, hy, hz] = HUB;
    const seen =
      view.projectAt([hx + 0.4, hy, hz], hub) &&
      view.projectAt([hx + 0.4, hy + ARM, hz], top) &&
      view.projectAt([hx + 0.4, hy, hz + ARM], front);
    if (!seen) return { angle: 0, reach: Infinity };
    const ax = (top[0]! - hub[0]!) * aspect;
    const ay = top[1]! - hub[1]!;
    const bx = (front[0]! - hub[0]!) * aspect;
    const by = front[1]! - hub[1]!;
    const px = (x - hub[0]!) * aspect;
    const py = y - hub[1]!;
    const det = ax * by - ay * bx;
    // A crank seen edge on cannot be followed round
    if (Math.abs(det) < 1e-5) return { angle: 0, reach: Infinity };
    const up = (px * by - py * bx) / det;
    const out = (ax * py - ay * px) / det;
    return { angle: Math.atan2(out, up), reach: Math.hypot(up, out) };
  };

  return {
    drag(x: number, y: number, start: boolean, aspect: number) {
      const at = onCrank(x, y, aspect);
      const px = x * aspect;
      if (start) {
        gripped = at.reach < 2.1;
        middle.x = px;
        middle.y = y;
        last.x = px;
        last.y = y;
        last.angle = at.angle;
        crank.hold();
        return;
      }
      if (gripped) {
        crank.turn(nearest(at.angle - last.angle));
        last.angle = at.angle;
      } else {
        const rx = last.x - middle.x;
        const ry = last.y - middle.y;
        const r = Math.max(Math.hypot(rx, ry), LEAST);
        // Counter-clockwise in the picture is forwards, as seen from the crank's side
        crank.turn((ry * (px - last.x) - rx * (y - last.y)) / (r * r));
        const ease = 1 - Math.exp(-1 / (FOLLOW * MOVES));
        middle.x += (px - middle.x) * ease;
        middle.y += (y - middle.y) * ease;
      }
      last.x = px;
      last.y = y;
    },
    end() {
      crank.release();
    },
    /** A tap gives the crank a flick. */
    tap(_x: number, _y: number) {
      crank.flick(1);
    },
  };
}

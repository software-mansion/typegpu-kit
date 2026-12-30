import { angleOf, hourOf, NIGHT, NOON, paceAt } from './day.ts';
import type { View } from './view.ts';

/** Seconds without a touch before the show goes on by itself, and that it takes to wind back. */
const PATIENCE = 6;
const REWIND = 1.5;
/** The show: seconds and the angle of the sun, which a finger drags, lets sink and drags on. */
const DAY: readonly (readonly [number, number])[] = [
  [0, 80],
  [0.35, 80],
  [1.5, 42],
  [2.5, 15],
  [3.0, 8.6],
  [5.2, 5.2],
  [6.4, 3.6],
  [7.6, -1.6],
  [9.2, -9],
  [10.6, -11],
];
const LOOP = 10.6 + REWIND;
const SHOTS = [
  { from: 3.9, to: 5.0 },
  { from: 9.4, to: 9.7 },
] as const;
const DRAGS = [
  { from: 0, to: 3.2 },
  { from: 6.5, to: 9.1 },
] as const;

const ease = (t: number) => t * t * (3 - 2 * t);

function scripted(at: number) {
  const k = DAY.findIndex(([seconds]) => seconds > at);
  if (k < 1) return DAY[k < 0 ? DAY.length - 1 : 0]![1];
  const [t0, a0] = DAY[k - 1]!;
  const [t1, a1] = DAY[k]!;
  return a0 + (a1 - a0) * ((at - t0) / (t1 - t0));
}

/**
 * The hour of the day, and who moves it: a finger on the sun or the dial, time itself, or the show
 * that runs while nobody touches the camera.
 */
export function createPlay(shoot: () => void) {
  let grip: { on: 'sun' | 'dial' | 'shutter'; from: number; at: number } | undefined;
  let idle = PATIENCE + 1;
  /** Seconds into the show, below 0 while it winds back to noon. */
  let show = 0;
  let wound = NOON;
  let angle = DAY[0]![1];
  const finger = { x: 0, y: 0, shown: 0 };

  const clamp = (value: number) => Math.min(Math.max(value, NIGHT), NOON);

  const play = {
    /** Where a finger is, for the show's own, in points, and how far it can be seen. */
    finger,
    /** How long the shutter has been held, or 0. */
    held: 0,
    get angle() {
      return angle;
    },
    set angle(value: number) {
      angle = clamp(value);
      idle = 0;
    },
    /** Whether the sun is being moved by hand, by the show's or by the visitor's. */
    get dragging() {
      return grip ? grip.on !== 'shutter' : idle > PATIENCE && DRAGS.some((s) => show > s.from && show < s.to);
    },
    /** A stroke at a point of the picture, in points. */
    drag(view: View, x: number, y: number, start: boolean) {
      idle = 0;
      if (start) {
        const { shutter, dial } = view;
        const on =
          Math.hypot(x - shutter.x, y - shutter.y) < shutter.r + 16
            ? 'shutter'
            : Math.abs(y - dial.y) < 34 && Math.abs(x - dial.x) < dial.half + 20
              ? 'dial'
              : 'sun';
        grip = {
          on,
          from: on === 'dial' ? hourOf(angle) + x / dial.hour : view.rail.yOf(angle) - y,
          at: 0,
        };
        return;
      }
      if (grip?.on === 'dial') angle = clamp(angleOf(grip.from - x / view.dial.hour));
      if (grip?.on === 'sun') angle = view.rail.angleAt(grip.from + y);
    },
    /** A tap where strokes do not reach. */
    press(view: View, x: number, y: number) {
      idle = 0;
      const { shutter } = view;
      if (!grip && Math.hypot(x - shutter.x, y - shutter.y) < shutter.r + 16) shoot();
    },
    end() {
      if (grip?.on === 'shutter') shoot();
      grip = undefined;
      idle = 0;
    },
    update(dt: number, view: View, pace: number) {
      const before = idle;
      if (!grip) idle += dt;
      play.held = grip?.on === 'shutter' ? play.held + dt : 0;
      if (idle <= PATIENCE) {
        finger.shown = Math.max(finger.shown - dt * 6, 0);
        if (!grip && idle > 0.25) angle = clamp(angle - paceAt(angle) * pace * dt);
        return;
      }
      if (before <= PATIENCE) {
        show = -REWIND;
        wound = angle;
      }
      const last = show;
      show += dt;
      if (show >= LOOP - REWIND) {
        show -= LOOP;
        wound = angle;
      }
      if (show < 0) {
        angle = wound + (DAY[0]![1] - wound) * ease(1 + show / REWIND);
      } else {
        angle = scripted(show);
      }
      const shot = SHOTS.find(({ from, to }) => show >= from && show < to);
      if (shot) play.held = show - shot.from;
      if (SHOTS.some(({ to }) => last < to && show >= to)) shoot();
      // The show's finger, on the sun or on its way to the shutter
      const near = SHOTS.find(({ from, to }) => show > from - 0.6 && show < to + 0.25);
      const share = near ? ease(Math.min((show - near.from + 0.6) / 0.5, 1)) : 0;
      const sun = { x: view.rail.x, y: view.rail.yOf(angle) };
      finger.x = sun.x + (view.shutter.x - sun.x) * share;
      finger.y = sun.y + (view.shutter.y - sun.y) * share;
      const goal = play.dragging || near ? 1 : 0;
      finger.shown += (goal - finger.shown) * (1 - Math.exp(-dt * 14));
    },
  };
  return play;
}

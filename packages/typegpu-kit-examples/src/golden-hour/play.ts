import { angleOf, hourOf, NIGHT, NOON, paceAt } from './day.ts';
import type { View } from './view.ts';

/** Seconds without a touch before the show goes on by itself, and that it takes to wind back. */
const PATIENCE = 6;
const REWIND = 1.5;
/**
 * The show: seconds and the angle of the sun. A finger drags it into the gold, back out to see the
 * sitter fall apart, and in again, and holds the shutter while it stands still.
 */
const DAY: readonly (readonly [number, number])[] = [
  [0, 32],
  [0.3, 26],
  [0.6, 8.6],
  [1.1, 4.8],
  [2.4, 4.4],
  [2.9, 62],
  [3.5, 60],
  [4, 26],
  [4.7, 24],
  [5.1, 6],
  [5.6, 4],
  [7.2, 4],
  [7.9, 0.4],
  [8.3, -4.6],
  [8.7, -9.5],
  [12, -10.5],
];
const LOOP = DAY.at(-1)![0] + REWIND;
const SHOTS = [
  { from: 5.6, to: 7.2 },
  { from: 9.4, to: 9.6 },
] as const;
const DRAGS = [
  { from: -REWIND, to: 5.1 },
  { from: 7.6, to: 8.8 },
] as const;

const clamp = (value: number) => Math.min(Math.max(value, NIGHT), NOON);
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
export function createPlay(events: { shoot(): void; restart(): void }) {
  let grip: { on: 'sun' | 'dial' | 'shutter'; from: number; at: number } | undefined;
  let idle = PATIENCE + 1;
  /** Seconds since the last picture. */
  let rested = 1;
  /** Seconds into the show, below 0 while it winds back to noon. */
  let show = 0;
  let wound = NOON;
  let angle = DAY[0]![1];
  const finger = { x: 0, y: 0, shown: 0 };

  const play = {
    /** Where a finger is, for the show's own, in points, and how far it can be seen. */
    finger,
    /** How long the shutter has been held, or 0. */
    held: 0,
    get angle() {
      return angle;
    },
    /** Whether the sun is being moved by hand, by the show's or by the visitor's. */
    get dragging() {
      return grip
        ? grip.on !== 'shutter'
        : idle > PATIENCE && DRAGS.some((s) => show > s.from && show < s.to);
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
      // Some hosts send a tap after the stroke that it was
      const again = grip !== undefined || rested < 0.4;
      if (!again && Math.hypot(x - shutter.x, y - shutter.y) < shutter.r + 16) events.shoot();
    },
    end() {
      if (grip?.on === 'shutter') {
        events.shoot();
        rested = 0;
      }
      grip = undefined;
      idle = 0;
    },
    update(dt: number, view: View, pace: number) {
      const before = idle;
      rested += dt;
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
        events.restart();
      }
      if (show < 0) {
        angle = wound + (DAY[0]![1] - wound) * ease(1 + show / REWIND);
      } else {
        angle = scripted(show);
      }
      const shot = SHOTS.find(({ from, to }) => show >= from && show < to);
      if (shot) play.held = show - shot.from;
      if (SHOTS.some(({ to }) => last < to && show >= to)) events.shoot();
      // The show's finger, on the sun or on its way to the shutter
      const near = SHOTS.find(({ from, to }) => show > from - 0.6 && show < to + 0.25);
      const share = near ? ease(Math.min((show - near.from + 0.6) / 0.5, 1)) : 0;
      const sun = { x: view.rail.x, y: view.rail.yOf(angle) };
      // It holds the sun by its lower edge, not to hide it
      finger.x = sun.x + 12 + (view.shutter.x - sun.x - 12) * share;
      finger.y = sun.y + 32 + (view.shutter.y - sun.y - 32) * share;
      const goal = play.dragging || near ? 1 : 0;
      finger.shown += (goal - finger.shown) * (1 - Math.exp(-dt * 14));
    },
  };
  return play;
}

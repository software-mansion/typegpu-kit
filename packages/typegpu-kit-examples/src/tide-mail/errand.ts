// What the crab does, on the CPU: it waits for the sea to take the words, then takes the full stop

import { d } from 'typegpu';
import type { Plan } from './beach.ts';
import { KIND, type Mark } from './strokes.ts';

type Point = readonly [number, number];

/** Metres a second it scuttles, and flees. */
const PACE = 0.85;
const FLIGHT = 1.05;
/** Seconds of standing still over the shell. */
const PAUSE = 0.85;
/** Seconds of them it lifts the shell for. */
const LIFTING = 0.35;
/** Metres of a finger that frighten it. */
const FRIGHT = 0.34;
/** Metres between the marks its feet leave, and how far to its sides. */
const STEP = 0.05;
const SPREAD = 0.18;

export function createErrand(events: { press(mark: Mark): void }) {
  let at: Point = [9, 9];
  let shell: Point | undefined;
  let goal: Point | undefined;
  let carrying = false;
  let pause = 0;
  let pace = PACE;
  let stride = 0;
  let walked = 0;
  let facing = 0;
  let cheer = 0;
  let seconds = 0;
  let away: Point = [-9, 0];

  return {
    /** Sets the shell down as a message's full stop, or takes it away. */
    place(point: Point | undefined) {
      // One on its way out with the last shell keeps it
      if (carrying && goal && !point) return;
      // And one that came too late goes home without
      if (goal && !point) {
        shell = undefined;
        pause = 0;
        pace = FLIGHT;
        goal = away;
        return;
      }
      shell = point;
      carrying = false;
      goal = undefined;
      pause = cheer = 0;
    },
    /** Sends the crab in from the right for the shell. */
    send(plan: Plan) {
      if (!shell) return;
      const edge = plan.halfWidthAt(shell[1]) + 0.3;
      at = [edge, shell[1] - 0.2];
      goal = [shell[0] + 0.01, shell[1] - 0.15];
      away = [-edge - 0.1, shell[1] + 0.16];
      pace = PACE;
    },
    /** A finger came down: a crab near it runs. */
    fright(point: Point) {
      if (goal && Math.hypot(point[0] - at[0], point[1] - at[1]) < FRIGHT) {
        pause = 0;
        pace = FLIGHT;
        goal = [at[0] < point[0] ? -Math.abs(away[0]) : Math.abs(away[0]), at[1] + 0.1];
      }
    },

    step(dt: number) {
      seconds += dt;
      if (!goal) return;
      if (pause > 0) {
        pause -= dt;
        cheer = Math.min(1, cheer + dt * 5);
        if (pause <= 0) {
          carrying = true;
          goal = away;
          pace = FLIGHT;
        }
        return;
      }
      cheer = carrying ? 0.8 : Math.max(0, cheer - dt * 5);
      const [x, y] = [goal[0] - at[0], goal[1] - at[1]];
      const left = Math.hypot(x, y);
      if (left < 0.012) {
        if (carrying || pace === FLIGHT) {
          goal = undefined;
          if (carrying) shell = undefined;
          carrying = false;
        } else pause = PAUSE;
        return;
      }
      // It scuttles in bursts, sideways, so it faces across its way
      const burst = 0.55 + 0.45 * Math.sign(Math.sin(seconds * 5.2) + 0.55);
      const far = Math.min(left, pace * burst * dt);
      at = [at[0] + (x / left) * far, at[1] + (y / left) * far];
      facing = Math.atan2(y, x) + (x < 0 ? Math.PI : 0) + Math.sin(seconds * 3) * 0.08;
      stride += far * 125;
      walked += far;
      if (walked > STEP) {
        walked = 0;
        const side = Math.sin(stride) > 0 ? 1 : -1;
        for (const back of [-0.042, 0.017]) {
          // No two steps land alike
          const [ahead, aside] = [
            Math.sin(stride * 3.7 + back * 90),
            Math.sin(stride * 5.3 + back),
          ];
          const foot = d.vec2f(
            at[0] + back + side * 0.017 + ahead * 0.016,
            at[1] + side * SPREAD * 0.55 + back + aside * 0.014,
          );
          events.press({
            a: foot,
            b: foot,
            radius: 0.0075,
            depth: 0.004 + aside * 0.0012,
            level: 0,
            kind: KIND.dent,
            lean: 0,
            tail: 0,
          });
        }
      }
    },

    /** Where it is with the shell in its claw, if it has it. */
    get carrier() {
      return carrying && goal ? at : undefined;
    },

    /** Its feet on the sand, for the sound of them. */
    get clicks() {
      return goal && pause <= 0 && Math.sin(stride * 2) > 0.75 ? 1 : 0;
    },

    /** What to draw. */
    get state() {
      // Over its right claw
      const [cos, sin] = [Math.cos(facing), Math.sin(facing)];
      const claw: Point = [at[0] + cos * 0.087 - sin * 0.151, at[1] + sin * 0.087 + cos * 0.151];
      const held = carrying && goal !== undefined;
      const lying = shell !== undefined && !carrying;
      const from: Point = shell ?? [9, 9];
      const lifting = pause > 0 ? Math.min(1, Math.max(0, 1 - pause / LIFTING)) : 0;
      const grip = held ? 1 : lifting * lifting * (3 - 2 * lifting);
      return {
        at: d.vec2f(...at),
        facing,
        stride,
        shell: d.vec2f(from[0] + (claw[0] - from[0]) * grip, from[1] + (claw[1] - from[1]) * grip),
        lift: 0.123 * grip,
        turned: 0.5 + (facing - 0.5) * grip,
        shown: d.vec2f(goal ? 1 : 0, held || lying ? 1 : 0),
        cheer,
      };
    },
  };
}

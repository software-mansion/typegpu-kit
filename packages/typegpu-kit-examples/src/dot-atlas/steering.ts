// Who drives: the dive goes on by itself, and a pointer steers it, stops it, turns the world or
// zooms either way. Left alone, it dives again

import { clock } from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import type { Dive } from './dive.ts';
import type { Vec } from './geodesic.ts';

/** Seconds after a drag or a zoom before the dive goes on, and to get back up to speed. */
const REST = { drag: 0.45, zoom: 1 };
const REGAIN = { idle: 3.5, pressed: 9 };
/** A press becomes a stroke past this share of the surface, or after this many seconds. */
const STROKE = { length: 0.012, hold: 0.25 };
/** Seconds a still pointer goes on steering. */
const ATTENTION = 4;
/** How fast a zoom is taken up, a second, and how a thrown world slows. */
const TAKE_UP = 11;
const FRICTION = 3;
/** Speed of a dive to a pressed point, against the idle dive's. */
const HURRY = 2.1;
/** E-foldings a zoom button zooms. */
const BUTTON = 1.1;
/** How strongly a dive draws its goal to the middle, an e-folding. */
const PULL = 1.5;

export interface SteeringOptions {
  /** Which zoom button is at a point: 1 in, -1 out, 0 none. */
  readonly buttonAt: (x: number, y: number) => number;
  /** The camera's ray through a point of the surface, and tangents of half the view. */
  readonly rayAt: (x: number, y: number) => { readonly eye: Vec; readonly ray: Vec };
  readonly spread: () => readonly [across: number, down: number];
  /** Runs at each press and stroke. */
  readonly touched: () => void;
}

export function createSteering(dive: Dive, options: SteeringOptions) {
  const { buttonAt, rayAt, spread, touched } = options;
  let pointer: readonly [x: number, y: number] | undefined;
  let still = 0;
  let grip: readonly [x: number, y: number] | undefined;
  let stroke = [0, 0];
  /** How far and how long the grip has moved the world, which tells a stroke from a press. */
  let travel = 0;
  let held = 0;
  let thrown = [0, 0];
  let wait = 0;
  let going = 1;
  /** The world a pressed dot is on, until the dive is past it. */
  let hurry: number | undefined;
  let steered = false;
  let pending = 0;

  const aimAt = (x: number, y: number, pressed = false) => {
    const { eye, ray } = rayAt(x, y);
    return dive.aim(eye, ray, pressed);
  };

  const stroking = () => travel > STROKE.length || held > STROKE.hold;

  const pointing: Pointing = {
    move(x, y) {
      pointer = buttonAt(x, y) === 0 ? [x, y] : undefined;
      still = 0;
    },
    leave() {
      pointer = undefined;
    },
    press(x, y) {
      touched();
      steered = true;
      const button = buttonAt(x, y);
      if (button !== 0) {
        pending += button * BUTTON;
        hurry = undefined;
        wait = REST.zoom;
        return;
      }
      hurry = aimAt(x, y, true);
      pointer = undefined;
      thrown = [0, 0];
      wait = 0;
    },
    drag(x, y, start) {
      if (start) {
        touched();
        travel = held = 0;
        stroke = [0, 0];
      } else if (grip) {
        stroke[0] += x - grip[0];
        stroke[1] += y - grip[1];
        travel += Math.hypot(x - grip[0], y - grip[1]);
      }
      grip = [x, y];
      pointer = undefined;
      if (travel > STROKE.length) {
        hurry = undefined;
        steered = true;
      }
    },
    end() {
      grip = undefined;
      // A press may come before the end of its own stroke, or after
      if (hurry === undefined && stroking()) wait = Math.max(wait, REST.drag);
      travel = held = 0;
    },
    zoom(by) {
      steered = true;
      pending -= Math.log(by);
      wait = REST.zoom;
      hurry = undefined;
    },
  };

  /** Turns the world so that the ground follows a stroke over the surface. */
  const turnBy = ([x, y]: readonly number[]) => {
    const [across, down] = spread();
    const reach = Math.min(dive.reach, 1.4);
    dive.turn(-x * 2 * across * reach, y * 2 * down * reach);
  };

  return {
    pointing,
    /** Whether anyone has touched the map yet. */
    get steered() {
      return steered;
    },

    /** Drives the dive `dt` seconds on, at `seconds` a world. */
    update(dt: number, seconds: number) {
      if (grip) held += dt;
      const gripped = grip !== undefined && stroking();
      if (gripped) {
        turnBy(stroke);
        const blend = clock.ease(dt, 18);
        thrown = thrown.map((speed, k) => speed + (stroke[k] / Math.max(dt, 1e-3) - speed) * blend);
        stroke = [0, 0];
        going = 0;
      } else if (Math.hypot(...thrown) > 1e-3) {
        turnBy(thrown.map((speed) => speed * dt));
        thrown = thrown.map((speed) => speed * Math.exp(-dt * FRICTION));
      }

      wait = gripped ? wait : Math.max(wait - dt, 0);
      const goal = gripped || wait > 0 ? 0 : 1;
      going +=
        (goal - going) *
        clock.ease(dt, goal ? REGAIN[hurry === undefined ? 'idle' : 'pressed'] : 12);
      if (goal && going > 0.995) going = 1;

      // The dot to dive to: the one under a pointer, or after a stroke the one in the middle
      still += dt;
      if (hurry !== undefined) still = ATTENTION;
      else if (pointer && still < ATTENTION) aimAt(...pointer);
      else if (travel > STROKE.length || Math.hypot(...thrown) > 1e-3) aimAt(0.5, 0.5);

      const taken = pending * clock.ease(dt, TAKE_UP);
      pending -= taken;
      // Among the balls the camera first turns to the one pressed, or it would leave the view
      const speed = hurry === undefined ? 1 : dive.glided ** 2 * HURRY;
      dive.zoom(taken + dive.step(dt, seconds) * going * speed, dt, PULL);
      if (hurry !== undefined && dive.level.depth > hurry) hurry = undefined;
    },
  };
}

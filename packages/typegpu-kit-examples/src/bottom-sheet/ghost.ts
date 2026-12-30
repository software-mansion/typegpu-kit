// The invisible body: where it is, how full of itself it is, and what holds the sheet. It runs on
// the CPU in the sheet's own fixed steps and gives the cloth a pose for each

import { clock } from '@typegpu/kit';
import { conesOf, createPosture, type Body } from './body.ts';
import { STEP, type PoseInput } from './cloth.ts';
import type { Sound } from './audio.ts';
import { createFace } from './face.ts';
import { HEAD, HOUSE, RAIL, roofOf, SIDE, type Stage, type Vec3 } from './layout.ts';

/** How far past its stop the sheet stretches before something under it stands up. */
const GIVES = 0.55;
/** How far the finger must get ahead of the body to pull the sheet off it. */
const COMES_OFF = 2.1;
/** The height its head floats at, over a picture of the usual height. */
export const HOME = 4.75;
/** The height of that picture, in units. */
const USUAL = 8.3;
/** The body's grip on the sheet: the share of the depth it pushes that slides back. */
const GRIP = 0.6;
/** How fast a falling sheet finds its fold again, per second, and the seconds before it does. */
const GATHERS = 1.7;
const LINGERS = 0.38;
/** How far the body swells as it bursts up, and the seconds until it is its own size. */
const SWELLS = { by: 0.3, until: 0.55 };
/** Breaths a second as it sleeps, and its size at the least and the most. */
const SLEEPS = { rate: 0.45, least: 0.26, most: 0.42 };
/** The width of the hung sheet as a share of the cloth's. */
const HUNG = 0.965;

/**
 * - `sheet`: it hangs from its fold, and nothing is under it
 * - `out`: the body stands under it
 * - `draped`: the body has let go over the house
 * - `off`: a finger has pulled it off
 */
export type Mode = 'sheet' | 'out' | 'draped' | 'off';

/** How firmly the back of the sheet is tucked in for the fold's strength, or -1 over the roof. */
const TUCK: Record<Mode, (strength: number) => number> = {
  sheet: (strength) => (strength > 0 ? 0.5 + 4.5 * strength : 0),
  out: () => 0,
  draped: () => -1,
  off: () => 0,
};
/** How far it turns its body to look aside, in radians. */
const TURNS = 0.5;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (x: number, low: number, high: number) => Math.min(Math.max(x, low), high);

/** Makes the ghost and the fold its sheet hangs from. */
export function createGhost(stageNow: () => Stage, play: (sound: Sound) => void) {
  let mode: Mode = 'sheet';
  /** Seconds since the mode changed, and since the start. */
  let since = 0;
  let time = 0;

  const rail = { x: 0, y: RAIL.rest, z: RAIL.z, speed: 0, strength: 1, lag: 0, row: 0, rowGoal: 0 };
  const head: Vec3 = [0, RAIL.rest, RAIL.z];
  const drift = clock.spring({ value: head, stiffness: 42, damping: 9 });
  const goal: Vec3 = [0, HOME, RAIL.z];
  /** Whether it is on its way over the house. */
  let calling = false;
  /** Where it floats: level with the house. */
  const home = () => HOME + (stageNow().ground - USUAL / 2) * 0.8;
  /** How full the body is, which overshoots as it pops up. */
  const breath = clock.spring({ stiffness: 130, damping: 13 });
  let full = 0;
  /** What is left of the burst it comes up with, from 1. */
  let burst = 0;
  let crown = 0;
  /** Its turn about the upright axis, in radians, and that of the last step. */
  let yaw = 0;
  let spin = 0;
  const posture = createPosture();
  let hop = 0;
  /** How fast a finger moves the sheet it pulled off, in units a second. */
  let rush = 0;
  /** How much faster than usual the sheet falls, so that from any height it lands in time. */
  let haste = 1;

  const face = createFace();

  /** The finger on the cloth, where on the body or the fold it took hold, and its pull. */
  const finger = { down: false, at: [0, 0, 0] as Vec3, grip: [0, 0, 0] as Vec3, strength: 0 };
  /** How hard the finger strains the fold past its stop, from 0 to 1. */
  let strain = 0;

  const enter = (next: Mode) => {
    mode = next;
    since = 0;
  };

  /** Lets the sheet fall from wherever it is and hang from its fold again. */
  const drop = () => {
    const y = Math.max(head[1] + HEAD * 0.6, RAIL.rest);
    haste = Math.max(1, (y - RAIL.rest) / 4.4);
    // For a moment it only falls, still in the shape it had
    const strength = -LINGERS * GATHERS;
    Object.assign(rail, {
      x: head[0],
      y,
      z: head[2],
      speed: 0,
      strength,
      row: 1.1,
      rowGoal: 0,
      lag: 0,
    });
    full = 0;
    crown = 0;
    posture.raise(0);
    posture.shrink(0, 0);
    face.blank();
    play('whoosh');
    enter('sheet');
  };

  const rise = () => {
    head[0] = rail.x;
    head[1] = rail.y - 0.35;
    head[2] = rail.z;
    drift.velocity.fill(0);
    drift.velocity[1] = 3.5;
    breath.value = 0.05;
    breath.velocity = 0;
    burst = 1;
    full = 1;
    yaw = 0;
    goal[0] = 0;
    goal[1] = home();
    calling = false;
    goal[2] = RAIL.z;
    face.feel();
    play('pop');
    enter('out');
    if (finger.down) {
      finger.grip = [finger.at[0] - head[0], finger.at[1] - HOME, 0.9];
      finger.grip[0] = clamp(finger.grip[0], -1, 1);
      finger.grip[1] = clamp(finger.grip[1], -1.2, 0.4);
    }
  };

  const roofTop = () => roofOf(stageNow());

  const hang = (dt: number) => {
    // It falls until the fold's strength catches it, then settles with a small bounce
    rail.strength = Math.min(1, rail.strength + dt * GATHERS);
    rail.row = mix(rail.row, rail.rowGoal, clock.ease(dt, 7));
    let target: number = RAIL.rest;
    let past = 0;
    if (finger.down) {
      const wish = finger.at[1] - finger.grip[1];
      past = Math.max(wish - RAIL.stop, 0);
      target = Math.max(wish - past, RAIL.rest - 1.2) + past * 0.28;
      if (past > GIVES) return rise();
    }
    const stiffness = finger.down ? 700 : 120;
    const damping = finger.down ? 48 : 15;
    rail.speed += clamp((target - rail.y) * stiffness, finger.down ? -200 : -42 * haste, 400) * dt;
    rail.speed *= Math.exp(-damping * dt);
    rail.y += rail.speed * dt;
    rail.x *= Math.exp(-6 * dt);
    rail.z = mix(rail.z, RAIL.z, clock.ease(dt, 6));
    strain = clamp(past / GIVES, 0, 1);
    const lag = clamp(rail.speed * 0.06, 0, 0.25) * (finger.down ? 1 : 0) + strain * 0.7;
    rail.lag = mix(rail.lag, lag, clock.ease(dt, finger.down ? 9 : 5));
  };

  const hover = (dt: number) => {
    rail.strength = Math.max(0, rail.strength - dt * 4.5);
    rail.row = mix(rail.row, 0.7, clock.ease(dt, 6));
    rail.y = mix(rail.y, head[1] + HEAD, clock.ease(dt, 10));
    crown = Math.min(1, crown + dt * 5);

    const bob = Math.sin(time * 2.3) * 0.09;
    const to: Vec3 = [goal[0] + Math.sin(time * 1.1) * 0.05, goal[1] + bob + hop, goal[2]];
    // It rises at one pace, however high the picture lets it float
    to[1] = Math.min(to[1], head[1] + 1.8);
    if (calling) {
      // Up in front of the house first, then back over its roof
      const [, ridge, depth] = roofTop();
      const above = clamp((head[1] - ridge + 0.5) / 0.7, 0, 1);
      to[1] = ridge + 0.75 - above * clamp(1 - Math.abs(head[2] - depth) * 1.2, 0, 1) * 0.9;
      to[2] = mix(RAIL.z + 0.5, depth + 0.05, above);
      // At an unhurried pace, so that the sheet hangs and does not stream
      for (let k = 0; k < 2; k++) to[k] = head[k] + clamp(to[k] - head[k], -0.75, 0.75);
    }
    if (finger.down) {
      for (let k = 0; k < 2; k++) to[k] = finger.at[k] - finger.grip[k];
      const ahead = Math.hypot(to[0] - head[0], to[1] - head[1]);
      if (since > 0.5 && ahead > COMES_OFF) {
        full = 0;
        crown = 0;
        face.blank();
        play('eep');
        return enter('off');
      }
    }
    drift.step(to, dt);
    hop *= Math.exp(-5 * dt);
    const off = face.gaze[0] * TURNS + posture.turn - yaw;
    const turning = off * clock.ease(dt, 5);
    spin = turning;
    yaw += turning;
  };

  const advance = (dt: number) => {
    time += dt;
    since += dt;
    if (mode === 'sheet') hang(dt);
    if (mode === 'out') hover(dt);
    if (mode === 'draped') {
      // Breathes out, then in and out in its sleep, under the front of the roof
      const air = 0.5 + 0.5 * Math.sin(since * SLEEPS.rate * Math.PI * 2);
      full = Math.max(mix(SLEEPS.least, SLEEPS.most, air), full - dt * 2.2);
      const [x, y, z] = roofTop();
      Object.assign(rail, { x, y: y + 0.05, z });
      goal[0] = x;
      goal[1] = stageNow().ground + 1.2;
      goal[2] = z + 0.6;
      crown = Math.max(0, crown - dt * 2.5);
      // The ridge holds the sheet by its middle, so that the face stays on the front
      rail.strength = Math.min(0.4, rail.strength + dt);
      drift.step(goal, dt);
    }
    if (mode === 'off') {
      rail.strength = 0;
      if (!finger.down) drop();
      else {
        const moved = Math.hypot(finger.at[0] - head[0], finger.at[1] - head[1]) / dt;
        rush = mix(rush, moved, clock.ease(dt, 12));
        for (let k = 0; k < 3; k++) head[k] = finger.at[k];
      }
    }

    breath.step(full, dt);
    burst = Math.max(0, burst - dt / SWELLS.until);
    posture.step(dt);
    finger.strength = mix(finger.strength, finger.down ? 1 : 0, clock.ease(dt, 30));
    face.step(dt);
  };

  /** The body and the holds on the sheet now, as the cloth reads them. */
  const pose = (): PoseInput => {
    const size = Math.max(breath.value, 0);
    /** How far it has come to rest in its sheet since it burst up, from 0 to 1. */
    const calm = clamp(1 - burst * 2, 0, 1);
    const [vx, , vz] = drift.velocity;
    const [x, y, z] = head;
    const body: Body = {
      head,
      size,
      swell: 1 + SWELLS.by * Math.min(burst * 2, 1),
      // It leans into where it goes, and its lower body trails
      tilt: clamp(vx * 0.05, -0.35, 0.35) + posture.lean,
      pitch: clamp(vz * 0.05, -0.3, 0.3),
      yaw,
      arms: posture.arms,
      wave: Math.sin(time * 9) * 0.12,
    };
    return {
      cones: conesOf(body),
      crown: [x + body.tilt * 0.6, y + HEAD * size + 0.03, z, crown],
      right: [Math.cos(yaw), 0, -Math.sin(yaw), mode === 'out' ? spin : 0],
      rail: [rail.x, rail.y, rail.z, Math.max(rail.strength, 0)],
      fold: [rail.lag, rail.row, TUCK[mode](Math.max(rail.strength, 0)), HUNG],
      // A finger holds the cloth over the body, never inside it. A body follows the finger by
      // itself, so the cloth needs only a light pinch, which leaves its face alone
      hold: [
        finger.at[0],
        finger.at[1],
        Math.max(finger.at[2], mode === 'out' ? z + HEAD * size + 0.12 : 0),
        finger.strength * (mode === 'sheet' ? strain * 0.5 : mode === 'out' ? 0.2 * calm : 1),
      ],
      // A sheet that drops takes the air down with it, or its front would blow over its fold
      wind: [
        Math.sin(time * 0.9) * 0.3,
        mode === 'sheet' ? Math.min(rail.speed, 0) : 0,
        Math.sin(time * 1.7) * 0.25,
        // Slippery as it rises, so that the sheet slides over its head and never bags round it
        GRIP * calm,
      ],
    } as PoseInput;
  };

  return {
    look: face.look,
    head,
    /** The height it floats at. */
    get home() {
      return home();
    },
    /** How full the body is, 0 when nothing is under the sheet. */
    get full() {
      return Math.max(breath.value, 0);
    },
    get mode() {
      return mode;
    },
    /** How fast the sheet is being moved, in units a second. */
    get quick() {
      if (mode === 'sheet') return Math.abs(rail.speed);
      if (mode === 'off') return rush;
      return Math.hypot(drift.velocity[0], drift.velocity[1]) + Math.abs(spin / STEP) * 1.5;
    },
    /** How far a finger has pulled the sheet towards its stop, from 0 to 1. */
    get pulled() {
      if (mode !== 'sheet' || !finger.down) return 0;
      return clamp((rail.y - RAIL.rest) / (RAIL.stop - RAIL.rest), 0, 1);
    },
    /** Whether the sheet hangs still at its rest. */
    get settled() {
      return mode === 'sheet' && rail.strength === 1 && Math.abs(rail.y - RAIL.rest) < 0.05;
    },
    advance,
    pose,

    /** Whether a point in the sheet's plane is on the sheet, about. */
    covers([x, y]: Vec3) {
      if (mode === 'sheet') return Math.abs(x) < SIDE && y < rail.y + 0.3;
      const [cx, cy] = mode === 'draped' ? [rail.x, rail.y - 1.5] : [head[0], head[1] - 0.9];
      return Math.hypot((x - cx) / 1.6, (y - cy) / 2.3) < 1;
    },

    /** A finger lands on the sheet, at a point in the world. */
    press(at: Vec3) {
      finger.down = true;
      finger.at = [...at];
      if (mode === 'draped') this.wake();
      const anchor = mode === 'out' ? head : [0, rail.y, 0];
      finger.grip = [at[0] - anchor[0], at[1] - anchor[1], at[2] - anchor[2]];
      // A sheet caught as it falls is not one pulled past its stop
      if (mode === 'sheet') finger.grip[1] = Math.max(finger.grip[1], at[1] - RAIL.stop);
    },
    drag(at: Vec3) {
      finger.at = [...at];
    },
    release() {
      if (finger.down && mode === 'out') {
        calling = false;
        goal[0] = head[0];
        goal[2] = RAIL.z;
        goal[1] = clamp(head[1], since < 1 ? home() : 3.9, stageNow().height - 1.5);
      }
      finger.down = false;
    },

    /** Goes over the house. */
    visit() {
      goal[0] = HOUSE.x;
      calling = true;
    },
    /** Whether it has come over the house, and may nap. */
    get arrived() {
      const [x, y, z] = roofTop();
      return Math.hypot(head[0] - x, head[1] - y, head[2] - z) < 0.45;
    },
    /** Lets go of its shape, so that the sheet falls over the house. */
    nap() {
      if (mode !== 'out') return;
      calling = false;
      Object.assign(rail, { strength: 0, lag: 0, row: 1.05 });
      enter('draped');
    },
    /** Fills the sheet again where it lies. */
    wake() {
      if (mode !== 'draped') return;
      full = 1;
      const [x, y, z] = roofTop();
      Object.assign(head, [x, y - 0.1, z]);
      rail.strength = 0;
      drift.velocity.fill(0);
      crown = 0.6;
      goal[0] = x;
      goal[1] = y + 0.15;
      goal[2] = z + 0.4;
      drift.velocity[1] = 2;
      enter('out');
    },
    /** Drops the sheet as if nothing had ever been under it. */
    flee() {
      if (mode === 'sheet') return;
      drop();
    },
    /** Slides the sheet over its fold by `row`, which brings the eyes to the front. */
    peek(row: number) {
      rail.rowGoal = row;
    },
    /** Cheers with both arms up, and hops by `height`. */
    cheer(height: number) {
      play('hello');
      hop = height;
      posture.raise(1);
      posture.shrink(0, 0);
      face.feel({ smile: 1.2, glee: 1 });
    },
    raise: posture.raise,
    shrink: posture.shrink,
    feel: face.feel,
    blank: face.blank,
  };
}

export type Ghost = ReturnType<typeof createGhost>;

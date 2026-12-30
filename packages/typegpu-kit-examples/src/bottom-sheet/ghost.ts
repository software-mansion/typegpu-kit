// The invisible body: where it is, how full of itself it is, and what holds the sheet. It runs on
// the CPU in the sheet's own fixed steps and gives the cloth a pose for each

import { clock } from '@typegpu/kit';
import { STEP, type PoseInput } from './cloth.ts';
import type { Sound } from './audio.ts';
import { HEAD, HOUSE, RAIL, SIDE, type Stage, type Vec3 } from './layout.ts';

/** How far past its stop the sheet stretches before something under it stands up. */
const GIVES = 0.55;
/** How far the finger must get ahead of the body to pull the sheet off it. */
const COMES_OFF = 2.1;
/** The height its head floats at, over a picture of the usual height. */
export const HOME = 4.75;
/** The body's grip on the sheet: the share of the depth it pushes that slides back. */
const GRIP = 0.6;
/** The width of the hung sheet as a share of the cloth's. */
const HUNG = 0.965;

/**
 * - `sheet`: it hangs from its fold, and nothing is under it
 * - `out`: the body stands under it
 * - `draped`: the body has let go over the house
 * - `off`: a finger has pulled it off
 */
export type Mode = 'sheet' | 'out' | 'draped' | 'off';

/** How the embroidered face looks. Eyes run from 0, shut, to 1. */
export interface Look {
  left: number;
  right: number;
  /** How far the lower lids rise, from 0 to 1, as in a grin. */
  glee: number;
  /** Which way the eyes look, each axis from -1 to 1. */
  gaze: [number, number];
  /** The handle's bend into a smile, below 0 for a frown, and how far it rounds into an o. */
  smile: number;
  gasp: number;
}

const PLAIN: Look = { left: 0, right: 0, glee: 0, gaze: [0, 0], smile: 0, gasp: 0 };
/** Awake, it smiles just enough to keep its mouth level over the curve of its head. */
const AWAKE: Look = { ...PLAIN, left: 1, right: 1, smile: 0.35 };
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
  const home = () => HOME + (stageNow().ground - 4.15) * 0.8;
  /** How full the body is, which overshoots as it pops up. */
  const breath = clock.spring({ stiffness: 130, damping: 13 });
  let full = 0;
  let crown = 0;
  /** Turns about the upright axis, in radians, and those still to make. */
  let yaw = 0;
  let turns = 0;
  let spin = 0;
  /** How far each arm is lifted, left and right, and will be. */
  const arms = [0, 0];
  let armsGoal: readonly [number, number] = [0, 0];
  /** A turn away and a lean to its right, in radians, on top of where it looks and goes. */
  const shy = { turn: 0, lean: 0, leaning: 0 };
  let hop = 0;

  const look: Look = { ...PLAIN, gaze: [0, 0] };
  let wanted: Look = PLAIN;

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
    rail.x = head[0];
    rail.y = Math.max(head[1] + HEAD * 0.6, RAIL.rest);
    rail.z = head[2];
    rail.speed = 0;
    rail.strength = 0;
    rail.row = 1.1;
    rail.rowGoal = 0;
    rail.lag = 0;
    full = 0;
    crown = 0;
    armsGoal = [0, 0];
    shy.turn = 0;
    shy.lean = 0;
    play('whoosh');
    enter('sheet');
  };

  const rise = () => {
    head[0] = rail.x;
    head[1] = rail.y - 0.35;
    head[2] = rail.z;
    drift.velocity.fill(0);
    drift.velocity[1] = 5;
    breath.value = 0.05;
    breath.velocity = 0;
    full = 1;
    yaw = 0;
    turns = 0;
    goal[0] = 0;
    goal[1] = home();
    calling = false;
    goal[2] = RAIL.z;
    wanted = AWAKE;
    play('pop');
    enter('out');
    if (finger.down) {
      finger.grip = [finger.at[0] - head[0], finger.at[1] - HOME, 0.9];
      finger.grip[0] = clamp(finger.grip[0], -1, 1);
      finger.grip[1] = clamp(finger.grip[1], -1.2, 0.4);
    }
  };

  const roofTop = (): Vec3 => {
    const { ground } = stageNow();
    return [HOUSE.x, ground + HOUSE.roof[2] + HOUSE.rise, HOUSE.z];
  };

  const hang = (dt: number) => {
    // It falls until the fold's strength catches it, then settles with a small bounce
    rail.strength = Math.min(1, rail.strength + dt * 1.7);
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
    rail.speed += clamp((target - rail.y) * stiffness, finger.down ? -200 : -42, 400) * dt;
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
    crown = Math.min(1, crown + dt * 4);

    const bob = Math.sin(time * 2.3) * 0.09;
    const to: Vec3 = [goal[0] + Math.sin(time * 1.1) * 0.05, goal[1] + bob + hop, goal[2]];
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
        wanted = PLAIN;
        play('eep');
        return enter('off');
      }
    }
    drift.step(to, dt);
    hop *= Math.exp(-5 * dt);
    let turning = Math.sign(turns) * Math.min(Math.abs(turns), dt * (1.6 + Math.abs(turns)));
    turns -= turning;
    if (turns === 0) {
      const off = wanted.gaze[0] * TURNS + shy.turn - yaw;
      turning += (off - Math.PI * 2 * Math.round(off / (Math.PI * 2))) * clock.ease(dt, 5);
    }
    spin = turning;
    yaw += turning;
  };

  const advance = (dt: number) => {
    time += dt;
    since += dt;
    if (mode === 'sheet') hang(dt);
    if (mode === 'out') hover(dt);
    if (mode === 'draped') {
      // Breathes out slowly, over wherever the house is now
      full = Math.max(0, full - dt * 2.2);
      const [x, y, z] = roofTop();
      Object.assign(rail, { x, y: y + 0.05, z });
      goal[0] = x;
      goal[1] = y - 0.15;
      goal[2] = z;
      crown = Math.max(0, crown - dt * 2.5);
      // The ridge holds the sheet by its middle, so that the face stays on the front
      rail.strength = Math.min(0.4, rail.strength + dt);
      drift.step(goal, dt);
    }
    if (mode === 'off') {
      rail.strength = 0;
      if (!finger.down) drop();
      else for (let k = 0; k < 3; k++) head[k] = finger.at[k];
    }

    breath.step(full, dt);
    for (let k = 0; k < 2; k++) arms[k] = mix(arms[k], armsGoal[k], clock.ease(dt, 8));
    shy.leaning = mix(shy.leaning, shy.lean, clock.ease(dt, 6));
    finger.strength = mix(finger.strength, finger.down ? 1 : 0, clock.ease(dt, 30));
    const quick = clock.ease(dt, 14);
    look.left = mix(look.left, wanted.left, quick);
    look.right = mix(look.right, wanted.right, quick);
    look.glee = mix(look.glee, wanted.glee, quick);
    look.smile = mix(look.smile, wanted.smile, quick);
    look.gasp = mix(look.gasp, wanted.gasp, quick);
    for (let k = 0; k < 2; k++) look.gaze[k] = mix(look.gaze[k], wanted.gaze[k], quick);
  };

  /** The body and the holds on the sheet now, as the cloth reads them. */
  const pose = (): PoseInput => {
    const size = Math.max(breath.value, 0);
    const [vx, , vz] = drift.velocity;
    const [x, y, z] = head;
    // It leans into where it goes, and its lower body trails
    const tilt = clamp(vx * 0.05, -0.35, 0.35) + shy.leaning;
    const pitch = clamp(vz * 0.05, -0.3, 0.3);
    const down: Vec3 = [-tilt, -1, -pitch];
    const along = (far: number, side = 0, front = 0): Vec3 => {
      const right = side * Math.cos(yaw) + front * Math.sin(yaw);
      const out = front * Math.cos(yaw) - side * Math.sin(yaw);
      return [
        x + (down[0] * far + right) * size,
        y + down[1] * far * size,
        z + (down[2] * far + out) * size,
      ];
    };
    const arm = (side: number, lifted: number) => {
      const wave = Math.sin(time * 9) * 0.12 * lifted;
      return {
        a: [...along(0.95, side * 0.55), 0.3 * size],
        b: [
          ...along(
            1.35 - lifted * 1.35 + wave * side,
            side * (0.8 + lifted * 0.85),
            0.3 - lifted * 0.1,
          ),
          0.24 * size,
        ],
      };
    };
    return {
      cones: [
        { a: [x, y, z, HEAD * size], b: [...along(0.1), HEAD * size] },
        { a: [...along(0.6), 0.74 * size], b: [...along(2), 0.92 * size] },
        arm(-1, arms[0]),
        arm(1, arms[1]),
      ],
      crown: [x + tilt * 0.6, y + HEAD * size + 0.03, z, crown],
      right: [Math.cos(yaw), 0, -Math.sin(yaw), mode === 'out' ? spin : 0],
      rail: [rail.x, rail.y, rail.z, rail.strength],
      fold: [rail.lag, rail.row, mode === 'sheet' ? 0.5 + 4.5 * rail.strength : 0, HUNG],
      // A finger holds the cloth over the body, never inside it. A body follows the finger by
      // itself, so the cloth needs only a light pinch, which leaves its face alone
      hold: [
        finger.at[0],
        finger.at[1],
        Math.max(finger.at[2], mode === 'out' ? z + HEAD * size + 0.12 : 0),
        finger.strength * (mode === 'sheet' ? strain * 0.5 : mode === 'out' ? 0.2 : 1),
      ],
      // A sheet that drops takes the air down with it, or its front would blow over its fold
      wind: [
        Math.sin(time * 0.9) * 0.3,
        mode === 'sheet' ? Math.min(rail.speed, 0) : 0,
        Math.sin(time * 1.7) * 0.25,
        // Slippery as it rises, so that the sheet slides over its head and never bags round it
        GRIP * clamp(since * 2 - 0.6, 0, 1),
      ],
    } as PoseInput;
  };

  return {
    look,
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
      return Math.hypot(drift.velocity[0], drift.velocity[1]) + Math.abs(spin / STEP) * 1.5;
    },
    /** Height of the fold. */
    get fold() {
      return rail.y;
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

    rise,
    /** Goes off to a place, given for its head. */
    go(x: number) {
      goal[0] = x;
      goal[1] = home();
      goal[2] = RAIL.z;
      calling = false;
    },
    /** Goes over the house. */
    visit() {
      goal[0] = HOUSE.x;
      calling = true;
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
      head[1] = roofTop()[1] - 0.1;
      drift.velocity.fill(0);
      crown = 0.6;
      goal[1] = roofTop()[1] + 0.6;
      goal[2] = RAIL.z;
      drift.velocity[1] = 6;
      drift.velocity[2] = 3;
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
    twirl(count = 1) {
      play('hello');
      shy.turn = 0;
      shy.lean = 0;
      turns += Math.PI * 2 * count;
      drift.velocity[1] += 3.5;
    },
    jump(height: number) {
      hop = height;
    },
    /** Lifts its left and right arm, each from 0 to 1. */
    raise(left: number, right = left) {
      armsGoal = [left, right];
    },
    /** Turns away by `turn` and leans by `lean`, in radians. */
    shrink(turn: number, lean: number) {
      shy.turn = turn;
      shy.lean = lean;
    },
    /** Sets the face, from a plain one with both eyes open. */
    feel(change: Partial<Look>) {
      wanted = { ...AWAKE, ...change };
    },
    blank() {
      wanted = PLAIN;
    },
  };
}

export type Ghost = ReturnType<typeof createGhost>;

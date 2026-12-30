// The small life inside the battery, on the CPU: where somebody is at each charge, and how they stand

import { std } from 'typegpu';
import { clamp, smooth } from './day.ts';

/** The hill's height in metres. Runs on the CPU and the GPU. */
export const hillAt = (x: number, z: number) => {
  'use gpu';
  const back = std.max(-z - 9.5, 0);
  return 0.2 * std.sin(x * 0.42 + 0.6) + 0.07 * std.sin(z * 0.7 + x * 0.3) - 0.03 * back * back;
};

/** The house, its door and the tree with the swing, in metres from the eye. */
export const HOUSE = [3.0, -8.5] as const;
export const DOOR = [3.7, -7.25] as const;
export const TREE = [-1.35, -7.9] as const;
export const SWING = { x: -2.65, z: -7.55, height: 3.15, rope: 2.35 } as const;
/** Half the way between the swing's ropes, across and in depth. */
export const APART = [0.36, 0.05] as const;
const MEADOW = [0.2, -7.0] as const;
const LOOKOUT = [0.1, -7.1] as const;
const JUMP = [0.0, -6.5] as const;

/** Hip, chest, head, two hands and two feet, each a point and a radius. */
export const JOINTS = 7;
const [HIP, CHEST, HEAD, LEFT, RIGHT, LEFT_FOOT, RIGHT_FOOT] = [0, 1, 2, 3, 4, 5, 6] as const;
const RADII = [0.17, 0.13, 0.185, 0.05, 0.05, 0.06, 0.06] as const;
/** Metres a second at a walk and at a run, and per stride. */
const WALK = 1.5;
const RUN = 6;
const STRIDE = 0.75;

type Doing = 'kite' | 'swing' | 'watch' | 'home' | 'cheer';

export function createLife() {
  const joints = new Float32Array(JOINTS * 4);
  RADII.forEach((radius, i) => (joints[i * 4 + 3] = radius));
  let x: number = SWING.x;
  let z: number = SWING.z;
  let facing = -1;
  let walked = 0;
  let inside = 0;
  let kite = 0;
  let swinging = 1;
  let angle = 0;
  let cheer = 0;
  let last = 0;
  /** On the swing at the last step, and how high above the ground a leap off it still is. */
  let rode = false;
  let leap = 0;

  const put = (joint: number, px: number, py: number, pz: number) => {
    joints[joint * 4] = px;
    joints[joint * 4 + 1] = py;
    joints[joint * 4 + 2] = pz;
  };

  return {
    joints,
    /** 1 while in the house, seen through the window. */
    get inside() {
      return inside;
    },
    /** 1 while the kite is up. */
    get kite() {
      return kite;
    },
    /** The swing's angle from hanging straight, in radians. */
    get swing() {
      return angle;
    },

    update(now: number, dt: number, charge: number, since: number) {
      const dawning = since < 3.7;
      let doing: Doing = 'swing';
      if (dawning) doing = 'cheer';
      else if (charge > 52) doing = 'kite';
      else if (charge < 5.4) doing = 'home';
      else if (charge < 13) doing = 'watch';
      if (rode && doing !== 'swing') {
        x = joints[HIP * 4]!;
        leap = Math.max(0, joints[HIP * 4 + 1]! - hillAt(x, z) - 0.5);
        rode = false;
      }
      const to = {
        kite: MEADOW,
        swing: [SWING.x, SWING.z],
        watch: LOOKOUT,
        home: DOOR,
        cheer: JUMP,
      }[doing] as readonly [number, number];

      const away = Math.hypot(to[0] - x, to[1] - z);
      const falling = dt > 0 && (last - charge) / dt > 1 ? 1 : 0;
      last = charge;
      // Nobody leaves the house before the light has reached it
      const waiting = dawning && since < 0.55;
      const pace = dawning ? RUN : clamp(away * 1.4, WALK, WALK + falling * 2.2);
      const step = waiting ? 0 : Math.min(away, pace * dt);
      const moving = step > 1e-4;
      if (moving) {
        x += ((to[0] - x) / away) * step;
        z += ((to[1] - z) / away) * step;
        walked += step;
        if (Math.abs(to[0] - x) > 0.05) facing = to[0] > x ? 1 : -1;
      } else if (doing === 'watch' || doing === 'swing') facing = -1;
      const there = away - step < 0.03;
      inside = doing === 'home' && there ? 1 : waiting ? inside : 0;
      const ease = (value: number, goal: number, rate: number) =>
        value + (goal - value) * (1 - Math.exp(-rate * dt));
      kite = ease(kite, doing === 'kite' && there ? 1 : 0, 2.5);
      const sits = doing === 'swing' && there;
      swinging = ease(swinging, sits ? 1 : 0.12, sits ? 1.2 : 0.7);
      angle = Math.sin(now * 2.05) * 0.52 * swinging;
      cheer = ease(cheer, doing === 'cheer' && there ? 1 : 0, 12);

      if (sits) {
        rode = true;
        const down = [Math.sin(angle), -Math.cos(angle)] as const;
        const top = hillAt(SWING.x, SWING.z) + SWING.height;
        const at = (along: number, across: number) =>
          [
            SWING.x + down[0] * along - down[1] * across,
            top + down[1] * along + down[0] * across,
          ] as const;
        // Leaning back with the legs out on the way forward, tucked in on the way back
        const kick = Math.cos(now * 2.05) * -0.75;
        const seat = at(SWING.rope - 0.2, 0.02);
        const chest = at(SWING.rope - 0.52, 0.12 + kick * 0.16);
        const head = at(SWING.rope - 0.84, 0.13 + kick * 0.28);
        const grip = at(SWING.rope - 0.78, 0);
        const feet = at(SWING.rope - 0.02 - kick * 0.16, -0.5 - kick * 0.16);
        put(HIP, seat[0], seat[1], z);
        put(CHEST, chest[0], chest[1], z);
        put(HEAD, head[0], head[1], z);
        put(LEFT, grip[0] - APART[0], grip[1], z - APART[1]);
        put(RIGHT, grip[0] + APART[0], grip[1], z + APART[1]);
        put(LEFT_FOOT, feet[0], feet[1], z - 0.08);
        put(RIGHT_FOOT, feet[0] + 0.05, feet[1] - 0.05, z + 0.08);
        return;
      }

      const phase = (walked / STRIDE) * Math.PI;
      const gait = moving ? 1 : 0;
      const jump = cheer * Math.abs(Math.sin(now * 6.2)) * 0.75;
      leap = ease(leap, 0, 9);
      const ground = hillAt(x, z) + jump + leap;
      const bob = gait * Math.abs(Math.sin(phase)) * 0.05 + Math.sin(now * 2.2) * 0.008;
      const lean = facing * gait * 0.07;
      const swing = Math.sin(phase) * gait;
      const tuck = smooth(0.1, 0.6, jump) * 0.16;
      put(HIP, x, ground + 0.5 + bob, z);
      put(CHEST, x + lean, ground + 0.84 + bob, z);
      put(HEAD, x + lean * 1.6 + facing * 0.02, ground + 1.17 + bob, z);
      const flying = doing === 'kite' && there ? 1 : 0;
      const wave = Math.sin(now * 13) * 0.08 * cheer;
      const raise = (side: number, up: number) =>
        [
          x + lean + side * (0.2 + 0.12 * up) + swing * side * facing * 0.2 * (1 - up) + wave,
          ground + 0.52 + bob + up * 0.95,
        ] as const;
      const left = raise(-1, Math.max(cheer, flying * 0.85));
      const right = raise(1, Math.max(cheer, flying * 0.5));
      put(LEFT, left[0], left[1], z + 0.1);
      put(RIGHT, right[0], right[1], z + 0.1);
      put(LEFT_FOOT, x - 0.09 + swing * 0.24, ground + 0.06 + Math.max(swing, 0) * 0.1 + tuck, z);
      put(RIGHT_FOOT, x + 0.09 - swing * 0.24, ground + 0.06 + Math.max(-swing, 0) * 0.1 + tuck, z);
    },
  };
}

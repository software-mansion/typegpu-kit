// The sitter's temper: what it does with its head, eyes, face, girth and wig

import { clock } from '@typegpu/kit';
import { d } from 'typegpu';
import { LOOP } from './idle.ts';
import type { Pose } from './toad.ts';
import { HATLESS } from './wig.ts';

/** Radians a second of its breathing: three breaths to a turn of the idle loop. */
const BREATH = (Math.PI * 2 * 3) / LOOP;

/** The hat's fall: from how high, how fast it gathers speed and how much a bounce keeps. */
const [DROP, GRAVITY, BOUNCE] = [1.4, 17, 0.36];

/** What the scene tells the sitter to do; its springs do the moving. */
export interface Wish {
  /** Turn and tilt of the head in radians, right and up. */
  yaw: number;
  pitch: number;
  /** Where the eyes look, right and up of the head's front. */
  lookX: number;
  lookY: number;
  /** The share of the note's most it has, 0 to 1. */
  wealth: number;
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);
const smooth = (low: number, high: number, value: number) => {
  const t = clamp((value - low) / (high - low), 0, 1);
  return t * t * (3 - 2 * t);
};

/** The axes of a frame turned by yaw, then pitched up, then rolled to its left. */
function axes(yaw: number, pitch: number, roll: number) {
  const [sy, cy, sp, cp, sr, cr] = [
    Math.sin(yaw),
    Math.cos(yaw),
    Math.sin(pitch),
    Math.cos(pitch),
    Math.sin(roll),
    Math.cos(roll),
  ];
  const forward = d.vec3f(sy * cp, sp, cy * cp);
  const right = [cy, 0, -sy] as const;
  const up = [-sy * sp, cp, -cy * sp] as const;
  const turned = (a: readonly number[], b: readonly number[], s: number) =>
    d.vec3f(a[0]! * cr + b[0]! * s, a[1]! * cr + b[1]! * s, a[2]! * cr + b[2]! * s);
  return { right: turned(right, up, sr), up: turned(up, right, -sr), forward };
}

/** How far a blink `t` seconds old has the lids shut. */
const blinkAt = (t: number, long = 0.24) =>
  t < 0 || t > long ? 0 : Math.min(Math.sin((t / long) * Math.PI) * (long / 0.24), 1);

export function createSitter(start: Wish) {
  const soft = { stiffness: 70, damping: 13 };
  const yaw = clock.spring({ value: start.yaw, stiffness: 42, damping: 10.5 });
  const pitch = clock.spring({ value: start.pitch, ...soft });
  const lookX = clock.spring({ value: start.lookX, stiffness: 420, damping: 34 });
  const lookY = clock.spring({ value: start.lookY, stiffness: 420, damping: 34 });
  const girth = clock.spring({ value: start.wealth, stiffness: 60, damping: 7 });
  const slip = clock.spring({ value: 0, stiffness: 90, damping: 9 });
  const throat = clock.spring({ value: 0, stiffness: 55, damping: 9 });
  const smile = clock.spring({ value: 0, stiffness: 90, damping: 13 });
  const lid = clock.spring({ value: 0.2, stiffness: 160, damping: 20 });

  /** Pleased above 0 and cross below, fading to calm. */
  let temper = 0;
  /** Seconds since money last moved. */
  let noticed = 9;
  /** Seconds since the last blink began, and until the next one does. */
  let blinked = 9;
  let winked = 9;
  let nextBlink = 3;
  let time = 0;
  /** Its hat: whether it has one, how high above the wig that is and how fast it rises. */
  const hat = { worn: false, lifted: HATLESS, speed: 0 };
  /** Seconds the wig has been too big. */
  let loose = 0;

  return {
    /** Tells it that money came, above 0, or went. */
    notice(amount: number) {
      temper = amount > 0 ? 1 : -1;
      noticed = 0;
      // Pleased, it shuts its eyes a moment. Cross, it does not so much as blink
      blinked = amount > 0 ? -0.5 : 9;
      nextBlink = 3.3;
    },

    /** Drops a hat on its wig, or whips it away. */
    wear(worn: boolean) {
      if (worn === hat.worn) return;
      Object.assign(hat, { worn, speed: 0 });
      if (worn) hat.lifted = DROP;
    },

    /** Shuts one eye at you. */
    wink() {
      winked = 0;
    },

    update(dt: number, wish: Wish): d.InferInput<typeof Pose> {
      time += dt;
      blinked += dt;
      noticed += dt;
      winked += dt;
      if ((nextBlink -= dt) < 0) {
        blinked = 0;
        nextBlink = 2.6 + Math.random() * 2.5;
      }
      temper *= Math.exp(-dt * 0.55);
      const cross = Math.max(-temper, 0);
      const proud = Math.max(temper, 0);

      const w = girth.step(wish.wealth, dt);
      loose = wish.wealth < 0.4 ? loose + dt : 0;
      // It sets its wig straight before it turns its back on you
      const facing = Math.abs(wish.yaw) < 2 ? 1 : 0;
      const big = smooth(0.42, 0.18, wish.wealth) * smooth(0.1, 0.18, loose) * facing;
      const fallen = slip.step(big, dt);
      const full = throat.step(smooth(0.72, 1.05, wish.wealth) * 0.35 + proud * 1.35, dt);
      const mouth = smile.step(clamp((wish.wealth - 0.62) * 1.5 + temper * 0.9, -1.15, 0.85), dt);
      const breath = Math.sin(time * BREATH);

      hat.speed += (hat.worn ? -GRAVITY : GRAVITY) * dt;
      hat.lifted = Math.min(hat.lifted + hat.speed * dt, HATLESS);
      if (hat.lifted < 0) {
        hat.lifted = 0;
        hat.speed = hat.speed < -1 ? hat.speed * -BOUNCE : 0;
      }

      const turn = yaw.step(wish.yaw, dt);
      const lift = pitch.step(wish.pitch + proud * 0.16 - cross * 0.1, dt);
      const lean = -0.05 * turn + fallen * 0.04;
      const half = lid.step(noticed < 0.45 ? -0.5 : 0.16 + cross * 0.32 + proud * 0.2, dt);
      const shut = Math.max(half, blinkAt(blinked));
      const thin = clamp(w, 0, 1.15);
      const [lookRight, lookUp] = [lookX.step(wish.lookX, dt), lookY.step(wish.lookY, dt)];

      return {
        head: axes(turn, lift, lean),
        wig: axes(turn, lift, lean + fallen * 0.52),
        wigAt: d.vec3f(0.12 * fallen, -0.12 * fallen, 0.44 * fallen),
        gaze: d.vec2f(lookRight, lookUp),
        // The eyes stand apart until they fix on you
        splay: mix(0.12, 0.36, smooth(0.15, 0.8, Math.abs(turn))),
        hat: hat.lifted,
        bared: smooth(0.1, 0.7, fallen),
        lids: d.vec2f(
          Math.max(mix(shut, Math.min(shut + 0.26, 1), fallen), blinkAt(winked, 0.42)),
          shut,
        ),
        girth: mix(0.6, 1.24, thin) + breath * 0.012,
        cheeks: mix(0.62, 1.12, thin) + proud * 0.12,
        throat: Math.max(full + breath * 0.02, -0.1),
        smile: mouth,
        scowl: cross * 0.55 + fallen * 0.22 - 0.1 + smooth(0.5, 0.1, wish.wealth) * 0.12,
      };
    },
  };
}

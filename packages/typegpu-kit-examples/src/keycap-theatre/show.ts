// The show, a loop: the ordinary keyboard, Enter, the board without an edge and its horse, the sea,
// and the hand that comes out of it to press Enter again

import { d } from 'typegpu';
import { RIPPLES } from './board.ts';
import type { Bones } from './bones.ts';
import { poseHand } from './hand.ts';
import { createHorse, EYE_AT } from './horse.ts';
import { COLUMNS, ENTER, ROWS } from './layout.ts';

export const ACTS = ['all', 'keyboard', 'horse', 'hand'] as const;
export type Act = (typeof ACTS)[number];

/** When things happen, in seconds from the start of the loop. */
const AT = {
  press: 0.3,
  open: 0.42,
  near: 1.15,
  rise: 1.15,
  wide: 2.5,
  sea: 5.1,
  hand: 6.75,
  drowned: 6.85,
  flooded: 7.9,
  risen: 8.1,
  point: 8.9,
  tap: 10,
  home: 10.4,
  rest: 12.3,
  end: 12.5,
};
/** Where each act waits while it is chosen, or while someone plays with it. */
const HOLD: Record<Exclude<Act, 'all'>, number> = { keyboard: 0.2, horse: 5, hand: 9.3 };
/** Seconds after a touch that the act stays. */
const PATIENCE = 2.5;

/** Keys a second that the horse gains on the board, and that the ground runs past it. */
const DRIFT = 3.2;
const RUN = 30;
/** How short of Enter the fingertip waits, and how much nearer it comes to press it. */
const SHORT = 3.7;
const TOUCH = 1.9;
const SUNK = -17;
/** How far the open board reaches, in keys. */
const REACH = 210;
/** Shores before the sea comes in and once it has. */
const SHORE = { away: 78, ashore: -110 };

/** The camera's fields: how much it sees, how steeply it looks down and where from. */
export const LENS = 0.5;
const PRODUCT = { width: 19.6, least: 17.6, tall: 22, pitch: 0.7, yaw: -0.36 };
/** Low over the horse's mane, and down at the hand's fingertip. */
const NEAR = { width: 36, least: 27, pitch: 0.66, yaw: -0.1 };
const REACHING = { closer: 0.66, pitch: 0.82 };
const THEATRE = { width: 74, least: 60, tall: 92, most: 104, pitch: 0.93, steep: 1.1, yaw: 0.05 };

/** How far the open board turns under the camera, so that its relief shows. */
const SWAY = 0.13;

const clamp = (x: number) => Math.min(1, Math.max(0, x));
/** Eases `t` from 0 at `from` to 1 at `to`. */
const ease = (t: number, from: number, to: number) => {
  const x = clamp((t - from) / (to - from));
  return x * x * x * (x * (x * 6 - 15) + 10);
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

export function createShow(bones: Bones, options: { readonly onKey: (loud: number) => void }) {
  const ripples = Array.from({ length: RIPPLES }, () => ({ at: d.vec2f(), age: -1, strength: 0 }));
  let nextRipple = 0;
  const ripple = (x: number, z: number, strength: number) => {
    const made = ripples[nextRipple]!;
    nextRipple = (nextRipple + 1) % RIPPLES;
    made.at.x = x;
    made.at.y = z;
    made.age = 0;
    made.strength = strength;
  };

  const stage: [number, number] = [0, 0];
  /** The far left corner of the ordinary keyboard, on a row that its first row can be. */
  const home: [number, number] = [0, 0];
  const horse = createHorse(bones, (x, y) => {
    if (galloping) ripple(stage[0] + x, stage[1] - y, 0.42);
  });

  let t = 0;
  let time = 0;
  let run = 0;
  let touched = Infinity;
  let galloping = false;
  /** How far the hand is moved so that its finger reaches Enter. */
  const reachBy: [number, number] = [0, 0];

  const enter = () => [home[0] + ENTER.x, home[1] + ENTER.row + 0.5] as const;
  const source: [number, number] = [0, 0];

  /** Puts the horse where its eye is the Enter key. */
  const setStage = () => {
    const [x, z] = enter();
    source[0] = x;
    source[1] = z;
    stage[0] = x - EYE_AT[0];
    stage[1] = z + EYE_AT[1];
  };
  setStage();

  /** Moves the ordinary keyboard under the hand's finger, and the finger exactly onto its Enter. */
  const setHome = () => {
    reachBy[0] = 0;
    reachBy[1] = 0;
    const tip = poseHand(bones, POINT, 0, 0, reachBy, true);
    const x = stage[0] + tip[0];
    const z = stage[1] - tip[1];
    home[0] = Math.round(x - ENTER.x);
    home[1] = Math.round((z - ENTER.row - 0.5) / 4) * 4;
    const [ex, ez] = enter();
    reachBy[0] = ex - x;
    reachBy[1] = z - ez;
    source[0] = ex;
    source[1] = ez;
  };

  const now = {
    reach: 0,
    casing: 1,
    pressing: 0,
    enter: 0,
    shore: SHORE.away,
    breaker: 0,
    drowns: 1,
    run: 0,
    time: 0,
    /** Where the camera stands. */
    stand: {
      yaw: PRODUCT.yaw,
      pitch: PRODUCT.pitch,
      distance: 30,
      target: [0, 0, 0] as [number, number, number],
    },
    /** 1 on the ordinary keyboard, 0 on the open board, for the lens. */
    close: 1,
    stage,
    home,
    source,
    ripples,
  };
  const { stand } = now;

  return {
    now,

    /** Someone touches the board, which opens a closed one and keeps the act it is in. */
    touch() {
      touched = 0;
      if (t < AT.press) t = AT.press;
    },

    update(dt: number, aspect: number, act: Act) {
      time += dt;
      touched += dt;
      const from = t;
      t += dt;
      const stops =
        act === 'all' ? (touched < PATIENCE ? [HOLD.horse, HOLD.hand] : []) : [HOLD[act]];
      for (const stop of stops) if (from <= stop && t > stop) t = stop;
      if (t >= AT.end) {
        t -= AT.end;
        time = t;
        run = 0;
        horse.restart();
        setStage();
      }
      const passed = (at: number) => from < at && t >= at;

      for (const each of ripples) if (each.age >= 0) each.age += dt;

      now.pressing =
        ease(t, AT.press - 0.12, AT.press) * (1 - ease(t, AT.open, AT.open + 0.12)) +
        ease(t, AT.tap - 0.08, AT.tap) * (1 - ease(t, AT.tap + 0.35, AT.tap + 0.55));
      if (passed(AT.press) || passed(AT.tap)) options.onKey(1);
      if (passed(AT.open)) ripple(...enter(), 0.9);
      if (passed(AT.tap + 0.12)) ripple(...enter(), 1.5);

      const out = t - AT.open;
      const closing = clamp((t - AT.tap - 0.4) / 1.75);
      if (out <= 0) now.reach = -1;
      else if (closing > 0) now.reach = mix(96, -1, 1 - (1 - closing) ** 2.2);
      else now.reach = Math.min(out * 9 + out * out * 24, REACH);
      now.enter = ease(t, AT.point - 0.5, AT.point + 0.1);
      now.casing = clamp(1 - (now.reach - 5) / 8) + ease(t, AT.rest - 0.75, AT.rest - 0.2);

      const pace = ease(t, AT.near, AT.wide) * (1 - ease(t, AT.sea + 0.3, AT.flooded));
      stage[0] += DRIFT * pace * dt;
      run += RUN * dt;
      now.run = run;
      now.time = time;

      const flood = clamp((t - AT.sea) / (AT.flooded - AT.sea)) ** 1.15;
      now.shore = mix(SHORE.away, SHORE.ashore, flood);
      now.breaker = Math.sin(clamp((t - AT.sea) / (AT.flooded - AT.sea)) * Math.PI) ** 0.6;

      now.drowns = t < AT.drowned ? 1 : 0;
      bones.clear();
      if (t < AT.drowned) {
        galloping = out > 0.9 && t < AT.sea + 1.2;
        horse.pose(dt, 0);
      } else {
        if (passed(AT.drowned)) setHome();
        const lift =
          SUNK * (1 - ease(t, AT.hand, AT.risen)) + SUNK * ease(t, AT.tap + 0.45, AT.tap + 1.1);
        const fist = ease(t, AT.risen + 0.1, AT.point);
        const curl = (finger: number) => {
          const unfolds = ease(t, AT.hand + 0.4, AT.risen + 0.1 + finger * 0.06);
          return Math.max(finger === 1 ? 0 : fist, (1 - unfolds) * 0.8);
        };
        const tap = ease(t, AT.tap - 0.12, AT.tap) - ease(t, AT.tap - 0.6, AT.tap - 0.25) * 0.6;
        poseHand(
          bones,
          { curl: [curl(0), curl(1), curl(2), curl(3), curl(4)], spread: 1 - fist, tap },
          lift,
          time,
          [reachBy[0], reachBy[1] - SHORT + Math.max(tap, 0) * TOUCH],
        );
      }
      bones.flush();

      // The camera follows the opening low over the mane, rises until there is no edge to be seen,
      // leans in to the fingertip, and goes home by way of Enter, which the board closes onto
      const back = 1 - ease(t, AT.home, AT.rest);
      const low = ease(t, AT.open - 0.1, AT.near) * back;
      const high = ease(t, AT.rise, AT.wide) * back;
      const lean = ease(t, AT.risen + 0.2, AT.tap) * back;
      const wide = 2 * Math.tan(LENS / 2) * aspect;
      const near = Math.max(PRODUCT.tall, PRODUCT.least / wide, Math.min(PRODUCT.width / wide, 28));
      const middle = Math.max(NEAR.least / wide, Math.min(NEAR.width / wide, 40));
      const far = Math.max(
        Math.min(Math.max(THEATRE.tall, THEATRE.width / wide / 4), THEATRE.most / wide),
        THEATRE.least / wide,
      );
      stand.distance =
        near * (middle / near) ** low * (far / middle) ** high * REACHING.closer ** lean;
      // A tall picture looks down more steeply, or it would see past the keys there are
      const over = mix(THEATRE.steep, THEATRE.pitch, clamp(aspect * 2 - 0.9));
      const sway = Math.sin(((t - AT.wide) / (AT.home - AT.wide)) * Math.PI * 2) * SWAY;
      stand.pitch = mix(mix(mix(PRODUCT.pitch, NEAR.pitch, low), over, high), REACHING.pitch, lean);
      stand.yaw = mix(
        mix(PRODUCT.yaw + Math.sin((t / AT.end) * Math.PI * 2) * 0.03, NEAR.yaw, low),
        THEATRE.yaw + sway,
        high,
      );
      const [ex, ez] = enter();
      const mane = t < AT.drowned ? stage[0] + EYE_AT[0] - 4 : ex;
      const maneAt = t < AT.drowned ? stage[1] - EYE_AT[1] + 3 : ez;
      const by = Math.max(lean * 0.75, ease(t, AT.home - 0.1, AT.home + 0.9));
      stand.target[0] = mix(mix(home[0] + COLUMNS / 2, mane, low), mix(stage[0], ex, by), high);
      stand.target[2] = mix(
        mix(home[1] + ROWS / 2 + 0.2, maneAt, low),
        mix(stage[1] + 1.5, ez, by),
        high,
      );
      now.close = 1 - Math.max(low * 0.55, high);
    },
  };
}

const POINT = { curl: [1, 0, 1, 1, 1], spread: 0, tap: 0 } as const;

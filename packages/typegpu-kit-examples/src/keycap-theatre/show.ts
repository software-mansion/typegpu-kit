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
  press: 0.35,
  open: 0.5,
  wide: 3,
  sea: 6.3,
  drowned: 7.7,
  hand: 7.5,
  flooded: 8.6,
  risen: 8.9,
  point: 9.8,
  tap: 10.9,
  home: 11.1,
  rest: 13.3,
  end: 13.9,
};
/** Where each act waits while it is chosen, or while someone plays with it. */
const HOLD: Record<Exclude<Act, 'all'>, number> = { keyboard: 0.2, horse: 6.2, hand: 10.25 };
/** Seconds after a touch that the act stays. */
const PATIENCE = 2.5;

/** Keys a second that the horse gains on the board, and that the ground runs past it. */
const DRIFT = 3.2;
const RUN = 30;
const SUNK = -17;
/** How far the open board reaches, in keys. */
const REACH = 210;
/** Shores before the sea comes in and once it has. */
const SHORE = { away: 78, ashore: -110 };

/** The camera's fields: how much it sees, how steeply it looks down and where from. */
export const LENS = 0.5;
const PRODUCT = { width: 19.6, least: 17.6, tall: 22, pitch: 0.7, yaw: -0.36 };
const THEATRE = { width: 74, least: 54, tall: 92, most: 104, pitch: 0.93, steep: 1.1, yaw: 0.05 };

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
  /** How far the hand is moved so that its finger lands on Enter. */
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
    shore: SHORE.away,
    breaker: 0,
    drowns: 1,
    run: 0,
    time: 0,
    yaw: PRODUCT.yaw,
    pitch: PRODUCT.pitch,
    distance: 30,
    target: [0, 0, 0] as [number, number, number],
    /** 1 on the ordinary keyboard, 0 on the open board, for the lens. */
    close: 1,
    stage,
    home,
    source,
    ripples,
  };

  return {
    now,
    ripple,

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
        setStage();
      }
      const passed = (at: number) => from < at && t >= at;

      for (const each of ripples) if (each.age >= 0) each.age += dt;

      // Enter goes down, and the board opens from it
      now.pressing =
        ease(t, AT.press - 0.12, AT.press) * (1 - ease(t, AT.open, AT.open + 0.12)) +
        ease(t, AT.tap - 0.08, AT.tap) * (1 - ease(t, AT.tap + 0.25, AT.tap + 0.45));
      if (passed(AT.press) || passed(AT.tap)) options.onKey(1);
      if (passed(AT.open)) ripple(...enter(), 0.9);
      if (passed(AT.tap)) ripple(...enter(), 1.5);

      const out = t - AT.open;
      const back = clamp((t - AT.tap - 0.25) / 1.9);
      if (out <= 0) now.reach = -1;
      else if (back > 0) now.reach = mix(96, -1, 1 - (1 - back) ** 2.2);
      else now.reach = Math.min(out * 9 + out * out * 24, REACH);
      now.casing = clamp(1 - (now.reach - 5) / 8) + ease(t, AT.rest - 0.75, AT.rest - 0.2);

      // The board drifts past the horse, and the ground races
      const pace = ease(t, AT.wide - 0.8, AT.wide + 0.6) * (1 - ease(t, AT.sea + 0.3, AT.flooded));
      stage[0] += DRIFT * pace * dt;
      run += RUN * dt;
      now.run = run;
      now.time = time;

      const flood = ease(t, AT.sea, AT.flooded + 0.2);
      now.shore = mix(SHORE.away, SHORE.ashore, flood);
      now.breaker = Math.sin(clamp((t - AT.sea) / (AT.flooded - AT.sea)) * Math.PI) ** 0.6;

      now.drowns = t < AT.drowned ? 1 : 0;
      bones.clear();
      if (t < AT.drowned) {
        galloping = out > 0.9 && t < AT.sea + 0.9;
        horse.pose(dt, 0);
      } else {
        if (passed(AT.drowned)) setHome();
        const lift =
          SUNK * (1 - ease(t, AT.hand, AT.risen)) + SUNK * ease(t, AT.tap + 0.4, AT.tap + 1.05);
        const fist = ease(t, AT.risen + 0.1, AT.point);
        poseHand(
          bones,
          {
            curl: [fist, 0, fist, fist, fist].map((c, i) =>
              Math.max(c, (1 - ease(t, AT.hand + 0.4, AT.risen + 0.1 + i * 0.06)) * 0.8),
            ) as unknown as Parameters<typeof poseHand>[1]['curl'],
            spread: 1 - fist,
            tap: ease(t, AT.tap - 0.12, AT.tap) - ease(t, AT.tap - 0.6, AT.tap - 0.25) * 0.6,
          },
          lift,
          time,
          reachBy,
        );
      }
      bones.flush();

      // The camera cranes back low over the keys, then up over the whole picture, and home again
      const open = ease(t, AT.open - 0.1, AT.wide) * (1 - ease(t, AT.home, AT.rest));
      const wide = 2 * Math.tan(LENS / 2) * aspect;
      const near = Math.max(PRODUCT.tall, PRODUCT.least / wide, Math.min(PRODUCT.width / wide, 28));
      const far = Math.max(
        Math.min(Math.max(THEATRE.tall, THEATRE.width / wide / 4), THEATRE.most / wide),
        THEATRE.least / wide,
      );
      now.distance = near * (far / near) ** open;
      // A tall picture looks down more steeply, or it would see past the keys there are
      const over = mix(THEATRE.steep, THEATRE.pitch, clamp(aspect * 2 - 0.9));
      const dip = Math.sin(open * Math.PI) * 0.16;
      now.pitch = mix(PRODUCT.pitch, over, open ** 1.3) - dip;
      now.yaw = mix(PRODUCT.yaw + Math.sin(time * 0.5) * 0.03, THEATRE.yaw, open);
      // It goes home by way of Enter, which the board closes onto
      const [ex, ez] = enter();
      const by = ease(t, AT.home - 0.1, AT.home + 0.9);
      const [bx, bz] = [mix(stage[0], ex, by), mix(stage[1] + 1.5, ez, by)];
      now.target[0] = mix(home[0] + COLUMNS / 2, bx, open);
      now.target[2] = mix(home[1] + ROWS / 2 + 0.2, bz, open);
      now.close = 1 - open;
    },
  };
}

const POINT = { curl: [1, 0, 1, 1, 1], spread: 0, tap: 0 } as const;

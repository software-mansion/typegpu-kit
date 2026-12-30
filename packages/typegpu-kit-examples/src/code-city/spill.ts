// What a squashed bug leaves: the letters of the word it misspelt, thrown up out of the street. They
// hang themselves up before the eye in the wrong order, two change places, and all fly home with
// the view, back into the line of code they are missing from

import { SKIN, type Beasts } from './beasts.ts';
import type { Slip } from './bug.ts';
import { mix, ramp, scaled } from './curves.ts';
import type { Axes } from './flight.ts';
import { CELL, PEN, rodsOf } from './glyphs.ts';

/** Seconds from the squash: letters hang, two change places, stand right, and leave for home. */
export const SPILL = { hung: 0.8, swap: 1.75, right: 2.2, going: 2.95 };
/**
 * Where the word hangs: world units from the eye, near enough for nothing to come between, how far
 * over its middle and the size of a letter as shares of that, and of the view at most.
 */
const HANGS = { away: 2.4, over: 0.285, letter: 0.135, share: 0.88 };
/** Share of the view the word keeps within, until its place on the page is in it. */
const WITHIN = 0.92;

/** Waves of the squiggle under two letters. */
const WAVES = 5;

type Point = readonly [number, number, number];

/** A word's place on the page in world units: its middle, a letter's width, and its line. */
export interface Home {
  readonly x: number;
  readonly z: number;
  readonly letter: number;
}

export interface Eye {
  readonly at: readonly number[];
  readonly axes: Axes;
  /** World units seen from side to side for each one away. */
  readonly across: number;
  /** And from top to bottom. */
  readonly high: number;
  /** 0 over the page and 1 in the city. */
  readonly dive: number;
}

const dot = (a: readonly number[], b: readonly number[]) =>
  a.reduce((sum, value, k) => sum + value * b[k]!, 0);

export function createSpill() {
  let letters: {
    readonly rods: ReturnType<typeof rodsOf>;
    readonly place: number;
    readonly right: number;
  }[] = [];
  let from: Point = [0, 0, 0];

  return {
    /**
     * How far the lights are down for the letters to be read, 0 to 1, so long after they were
     * thrown: the city's until they leave, and the sun's for as long as they pass before it.
     */
    hush(since: number, dive: number) {
      const come = ramp(0, 0.25, since);
      return [
        come * (1 - ramp(SPILL.going, SPILL.going + 0.6, since)),
        come * ramp(0.2, 0.45, dive),
      ] as const;
    },

    /** Throws a slip's letters from a point. */
    throw({ wrong, odd }: Slip, at: Point) {
      from = at;
      letters = Array.from(wrong, (letter, i) => ({
        rods: rodsOf(letter),
        place: i,
        right: odd.includes(i) ? odd[odd.length - 1 - odd.indexOf(i)]! : i,
      }));
    },

    /** Adds the letters `since` seconds after they were thrown, on their way to `home`. */
    addTo(beasts: Beasts, since: number, eye: Eye, home: Home) {
      const { right: across, up, ahead } = eye.axes;
      const count = letters.length;
      const hangs = Math.min(HANGS.letter, (eye.across * HANGS.share) / count) * HANGS.away;
      const skin = since > SPILL.right ? SKIN.right : SKIN.wrong;
      const swapped = ramp(SPILL.swap, SPILL.right, since);
      const homing = since > SPILL.going ? ramp(0.5, 0.2, eye.dive) : 0;

      const marked =
        ramp(SPILL.hung, SPILL.hung + 0.3, since) *
        (1 - ramp(SPILL.swap, SPILL.swap + 0.16, since));
      const pair = letters.filter(({ place, right }) => place !== right);
      if (marked > 0 && pair.length > 0) {
        const start = pair[0]!.place - count / 2;
        const long = (pair.at(-1)!.place + 1 - pair[0]!.place) * marked;
        let last: number[] | undefined;
        for (let i = 0; i <= WAVES * 4; i++) {
          const slot = (start + (long * i) / (WAVES * 4)) * hangs;
          const wave = (Math.sin((i * Math.PI) / 2 + since * 14) * 0.13 - 0.95) * hangs;
          const high = HANGS.over * HANGS.away + wave;
          const spot = eye.at.map(
            (origin, k) => origin + ahead[k]! * HANGS.away + across[k]! * slot + up[k]! * high,
          );
          if (last) beasts.add(SKIN.wrong, last, 0.07 * hangs, spot);
          last = spot;
        }
      }

      // The word's middle goes from before the eye to the page, evenly in how large it looks
      const hung = [0, 1, 2].map((k) => (ahead[k]! + up[k]! * HANGS.over) * HANGS.away);
      const page = [home.x, 0.05, home.z].map((to, k) => to - eye.at[k]!);
      const [near, far] = [Math.hypot(...hung), Math.hypot(...page)];
      const away = scaled(near, far, homing);
      const way = hung.map((to, k) => mix(to / near, page[k]! / far, homing));
      const wide = scaled(hangs / near, home.letter / far, homing) * away;
      const middle = way.map((to) => (to / Math.hypot(...way)) * away);
      // It stays in view as one, until its place on the page is
      const depth = Math.max(0.1, dot(middle, ahead));
      const kept = (axis: readonly number[], view: number, half: number) => {
        const most = Math.max(0, (view / 2) * WITHIN * depth - half);
        const at = dot(middle, axis);
        return Math.min(most, Math.max(-most, at)) - at;
      };
      const east = kept(across, eye.across, (wide * count) / 2);
      const north = kept(up, eye.high, wide * 0.8);

      for (const [i, { rods, place, right }] of letters.entries()) {
        const slot = place + (right - place) * swapped - (count - 1) / 2;
        const hop = Math.sin(Math.PI * swapped) * Math.sign(right - place) * hangs * 1.05;
        const wave = Math.max(0, Math.sin((since - SPILL.right) * 11 - i * 0.5));
        const cheer = since > SPILL.right && since < SPILL.going ? wave * hangs * 0.4 : 0;
        const settles = middle.map(
          (to, k) =>
            eye.at[k]! + to + across[k]! * (east + slot * wide) + up[k]! * (north + hop + cheer),
        );

        const settled = ramp(0.16 + i * 0.03, SPILL.hung - 0.22 + i * 0.03, since);
        const turn = i * 2.4;
        const out = 7 * (1 - Math.exp(-since * 5));
        const thrown = [
          from[0] + Math.cos(turn) * out,
          from[1] + 19 * since - 13 * since * since,
          from[2] + Math.sin(turn) * out * 0.5,
        ];
        const at = settles.map((to, k) => mix(thrown[k]!, to, settled));
        const unit = (mix(1.5, wide, settled) / CELL.width) * Math.min(1, since * 12);
        const restless = right === place ? 0 : Math.sin(since * 42 + i) * 0.09 * marked;
        const tumble = (1 - settled) * (4 + i) * (i % 2 === 0 ? 1 : -1) + restless;
        const [sin, cos] = [Math.sin(tumble), Math.cos(tumble)];
        const spot = (x: number, y: number) => {
          const [dx, dy] = [(x - CELL.width / 2) * unit, (CELL.height / 2 - y) * unit];
          const [a, b] = [dx * cos - dy * sin, dx * sin + dy * cos];
          return at.map((centre, k) => centre + across[k]! * a + up[k]! * b);
        };
        for (const [ax, ay, bx, by, fat] of rods) {
          beasts.add(skin, spot(ax, ay), (PEN * 1.6 + fat) * unit, spot(bx, by));
        }
      }
    },
  };
}

export type Spill = ReturnType<typeof createSpill>;

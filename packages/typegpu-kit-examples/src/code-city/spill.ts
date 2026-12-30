// What a squashed bug leaves: the letters of the word it misspelt, thrown up out of the street. They
// hang themselves up before the eye in the wrong order, two change places, and all fly home with
// the view, back into the line of code they are missing from

import { SKIN, type Beasts } from './beasts.ts';
import type { Slip } from './bug.ts';
import { mix, ramp, type Axes } from './flight.ts';
import { CELL, PEN, rodsOf } from './glyphs.ts';

/** Seconds from the squash: letters hang, two change places, stand right, and leave for home. */
export const SPILL = { hung: 0.8, swap: 1.75, right: 2.2, going: 2.95 };
/**
 * Where the word hangs: world units from the eye, near enough for nothing to come between, how far
 * over its middle and the size of a letter as shares of that, and of the view at most.
 */
const HANGS = { away: 2.4, over: 0.27, letter: 0.135, share: 0.88 };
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

const log = (a: number, b: number, t: number) => Math.exp(mix(Math.log(a), Math.log(b), t));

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
    /** How much the letters are there to be read, 0 to 1, so long after they were thrown. */
    shown: (since: number) =>
      ramp(0, 0.25, since) * (1 - ramp(SPILL.going, SPILL.going + 0.6, since)),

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

      // A squiggle under the two that are wrong, until they change places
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
          const wave = (Math.sin((i * Math.PI) / 2 + since * 14) * 0.09 - 0.92) * hangs;
          const high = HANGS.over * HANGS.away + wave;
          const spot = eye.at.map(
            (origin, k) => origin + ahead[k]! * HANGS.away + across[k]! * slot + up[k]! * high,
          );
          if (last) beasts.add(SKIN.wrong, last, 0.055 * hangs, spot);
          last = spot;
        }
      }

      /** From before the eye to the page, evenly in how large it looks, for a point of the word. */
      const carried = (slot: number, high: number) => {
        const hung = [0, 1, 2].map(
          (k) => ahead[k]! * HANGS.away + across[k]! * slot * hangs + up[k]! * high,
        );
        const page = [home.x + slot * home.letter, 0.05, home.z].map((to, k) => to - eye.at[k]!);
        const [near, far] = [Math.hypot(...hung), Math.hypot(...page)];
        const away = log(near, far, homing);
        const way = hung.map((to, k) => mix(to / near, page[k]! / far, homing));
        const long = Math.hypot(...way);
        return {
          wide: log(hangs / near, home.letter / far, homing) * away,
          off: way.map((to) => (to / long) * away),
        };
      };
      // The word stays in view as one, until its place on the page is: how far its ends are out of
      // it, for each world unit away
      const kept = (axis: readonly number[], view: number) => {
        let [low, high] = [Infinity, -Infinity];
        for (const slot of [(1 - count) / 2, (count - 1) / 2]) {
          const { wide, off } = carried(slot, HANGS.over * HANGS.away);
          const depth = Math.max(0.1, dot(off, ahead));
          low = Math.min(low, (dot(off, axis) - wide * 0.6) / depth);
          high = Math.max(high, (dot(off, axis) + wide * 0.6) / depth);
        }
        const most = (view / 2) * WITHIN;
        return Math.max(0, -most - low) - Math.max(0, high - most);
      };
      const east = kept(across, eye.across);
      const north = kept(up, eye.high);

      for (const [i, { rods, place, right }] of letters.entries()) {
        const slot = place + (right - place) * swapped - (count - 1) / 2;
        const hop = Math.sin(Math.PI * swapped) * Math.sign(right - place) * hangs * 1.15;
        const wave = Math.max(0, Math.sin((since - SPILL.right) * 11 - i * 0.5));
        const cheer = since > SPILL.right && since < SPILL.going ? wave * hangs * 0.4 : 0;
        const high = HANGS.over * HANGS.away + hop + cheer;

        const { wide, off } = carried(slot, high);
        const depth = dot(off, ahead);
        const settles = off.map(
          (to, k) => eye.at[k]! + to + (across[k]! * east + up[k]! * north) * depth,
        );

        // Up and out of the splat, before each is drawn to its place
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
          beasts.add(skin, spot(ax, ay), (PEN * 1.25 + fat) * unit, spot(bx, by));
        }
      }
    },
  };
}

export type Spill = ReturnType<typeof createSpill>;

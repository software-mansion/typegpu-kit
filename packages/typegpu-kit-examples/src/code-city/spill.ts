// What a squashed bug leaves: the letters of the word it misspelt, thrown up out of the street. They
// hang themselves up before the eye in the wrong order, two change places, and all fly home with
// the view, back into the line of code they are missing from

import { SKIN, type Beasts } from './beasts.ts';
import { mix, ramp, type Axes } from './flight.ts';
import { CELL, glyphOf, PEN, piecesOf } from './glyphs.ts';

/** Seconds from the squash: letters hang, two change places, stand right, and leave for home. */
export const SPILL = { hung: 0.85, swap: 1.45, right: 1.9, going: 2.75 };
/**
 * Where the word hangs: world units from the eye, near enough for nothing to come between, how far
 * over its middle and the size of a letter as shares of that, and of the view at most.
 */
const HANGS = { away: 2.4, over: 0.27, letter: 0.135, share: 0.88 };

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
  /** 0 over the page and 1 in the city. */
  readonly dive: number;
}

const log = (a: number, b: number, t: number) => Math.exp(mix(Math.log(a), Math.log(b), t));

export function createSpill() {
  let letters: { readonly glyph: number; readonly place: number; readonly right: number }[] = [];
  let from: Point = [0, 0, 0];

  return {
    /** How much the letters are there to be read, 0 to 1, so long after they were thrown. */
    shown: (since: number) =>
      ramp(0, 0.25, since) * (1 - ramp(SPILL.going, SPILL.going + 0.6, since)),

    /** Throws the letters of `wrong` from a point, to become `right`. */
    throw(wrong: string, right: string, at: Point) {
      from = at;
      const odd = [...wrong].flatMap((letter, i) => (letter === right[i] ? [] : [i]));
      letters = Array.from(wrong, (letter, i) => ({
        glyph: glyphOf(letter),
        place: i,
        right: odd.includes(i) ? odd[odd.length - 1 - odd.indexOf(i)]! : i,
      }));
    },

    /** Adds the letters `since` seconds after they were thrown, on their way to `home`. */
    draw(beasts: Beasts, since: number, eye: Eye, home: Home) {
      const { right: across, up, ahead } = eye.axes;
      const count = letters.length;
      const hangs = Math.min(HANGS.letter, (eye.across * HANGS.share) / count) * HANGS.away;
      const skin = since > SPILL.right ? SKIN.right : SKIN.wrong;
      const swapped = ramp(SPILL.swap, SPILL.right, since);
      const homing = since > SPILL.going ? ramp(0.47, 0.13, eye.dive) : 0;

      for (const [i, { glyph, place, right }] of letters.entries()) {
        const slot = place + (right - place) * swapped - (count - 1) / 2;
        const hop = Math.sin(Math.PI * swapped) * Math.sign(right - place) * hangs * 1.6;
        const wave = Math.max(0, Math.sin((since - SPILL.right) * 11 - i * 0.5));
        const cheer = since > SPILL.right && since < SPILL.going ? wave * hangs * 0.4 : 0;
        const high = HANGS.over * HANGS.away + hop + cheer;

        // From before the eye to its place on the page, evenly in how large it looks
        const hung = [0, 1, 2].map(
          (k) => ahead[k]! * HANGS.away + across[k]! * slot * hangs + up[k]! * high,
        );
        const page = [home.x + slot * home.letter, 0.05, home.z].map((to, k) => to - eye.at[k]!);
        const [near, far] = [Math.hypot(...hung), Math.hypot(...page)];
        const away = log(near, far, homing);
        const way = hung.map((to, k) => mix(to / near, page[k]! / far, homing));
        const long = Math.hypot(...way);
        const wide = log(hangs / near, home.letter / far, homing) * away;
        const settles = way.map((to, k) => eye.at[k]! + (to / long) * away);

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
        const tumble = (1 - settled) * (4 + i) * (i % 2 === 0 ? 1 : -1);
        const [sin, cos] = [Math.sin(tumble), Math.cos(tumble)];
        const spot = (x: number, y: number) => {
          const [east, north] = [(x - CELL.width / 2) * unit, (CELL.height / 2 - y) * unit];
          const [a, b] = [east * cos - north * sin, east * sin + north * cos];
          return at.map((middle, k) => middle + across[k]! * a + up[k]! * b);
        };
        for (const [ax, ay, bx, by, fat] of piecesOf(glyph)) {
          beasts.add(skin, spot(ax, ay), (PEN * 1.25 + fat) * unit, spot(bx, by));
        }
      }
    },
  };
}

export type Spill = ReturnType<typeof createSpill>;

// What a squashed bug leaves: the letters of the word it misspelt, thrown up out of the street,
// that hang themselves up before the eye in the wrong order and then change places

import { SKIN, type Beasts } from './beasts.ts';
import { AVENUE } from './city.ts';
import { ramp } from './flight.ts';
import { CELL, glyphOf, PEN, piecesOf } from './glyphs.ts';

/** Seconds from the squash: letters hang, two change places, and all have shrunk away. */
export const SPILL = { hung: 0.95, swap: 1.3, right: 1.75, going: 2.5, gone: 2.95 };
/** Columns of the avenue the word may take, and the widest a letter gets. */
const ROOM = 7;
const WIDEST = 1;
/** World units from the eye the word hangs at, how far over it as a share of that, and how far
 * from the avenue's middle at most. */
const HANGS = { away: 7.4, over: 0.235, aside: 1.6 };

type Point = readonly [number, number, number];

export function createSpill() {
  let letters: { readonly glyph: number; readonly place: number; readonly right: number }[] = [];
  let from: Point = [0, 0, 0];

  return {
    /** How much the letters are there to be read, 0 to 1, so long after they were thrown. */
    shown: (since: number) => ramp(0.2, 0.7, since) * (1 - ramp(SPILL.going, SPILL.gone, since)),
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

    /**
     * Adds the letters `since` seconds after they were thrown, hung before an eye that looks north
     * or south and sees `across` world units for each one away,
     * `yaw` radians to the east of that.
     */
    draw(
      beasts: Beasts,
      since: number,
      eye: readonly number[],
      view: { readonly north: boolean; readonly yaw: number; readonly across: number },
    ) {
      if (since > SPILL.gone) return;
      const ahead = view.north ? -1 : 1;
      const wide = Math.min(WIDEST, ROOM / letters.length);
      const word = wide * letters.length;
      const away = Math.max(HANGS.away, word / (view.across * 0.86));
      const before = eye[0]! + Math.tan(view.yaw) * away - AVENUE.x;
      const middle = AVENUE.x + Math.min(HANGS.aside, Math.max(-HANGS.aside, before));
      const shrink = 1 - ramp(SPILL.going, SPILL.gone, since);
      const skin = since > (SPILL.swap + SPILL.right) / 2 ? SKIN.right : SKIN.wrong;
      const swapped = ramp(SPILL.swap, SPILL.right, since);

      for (const [i, { glyph, place, right }] of letters.entries()) {
        const settled = ramp(0.22 + i * 0.035, SPILL.hung - 0.25 + i * 0.035, since);
        // Up and out of the splat, before each is drawn to its place
        const turn = i * 2.4;
        const out = 7 * (1 - Math.exp(-since * 5));
        const thrown = [
          from[0] + Math.cos(turn) * out,
          from[1] + 16 * since - 13 * since * since,
          from[2] + Math.sin(turn) * out * 0.5,
        ] as const;
        const slot = place + (right - place) * swapped;
        const hop = Math.sin(Math.PI * swapped) * Math.sign(right - place) * wide * 1.5;
        const wave = Math.max(0, Math.sin((since - SPILL.right) * 9 - i * 0.55));
        const cheer = since > SPILL.right && since < SPILL.going ? wave * wide * 0.4 : 0;
        const hung = [
          middle - ahead * (slot + 0.5 - letters.length / 2) * wide,
          eye[1]! + HANGS.over * away + hop + cheer,
          eye[2]! + ahead * away,
        ] as const;
        const at = hung.map((to, k) => thrown[k]! + (to - thrown[k]!) * settled);

        const tumble = (1 - settled) * (4 + i) * (i % 2 === 0 ? 1 : -1);
        const [sin, cos] = [Math.sin(tumble), Math.cos(tumble)];
        const unit = (wide / CELL.width) * shrink * Math.min(1, since * 8);
        const spot = (x: number, y: number) => {
          const [along, up] = [(x - CELL.width / 2) * unit, (CELL.height / 2 - y) * unit];
          return [
            at[0]! - ahead * (along * cos - up * sin),
            at[1]! + along * sin + up * cos,
            at[2]!,
          ];
        };
        for (const [ax, ay, bx, by, fat] of piecesOf(glyph)) {
          beasts.add(skin, spot(ax, ay), (PEN * 1.25 + fat) * unit, spot(bx, by));
        }
      }
    },
  };
}

export type Spill = ReturnType<typeof createSpill>;

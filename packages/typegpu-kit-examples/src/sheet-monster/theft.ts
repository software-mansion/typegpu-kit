// A figure eaten a digit at a time, out of the budget and into the cat

import type { Place } from './budget.ts';
import type { Point } from './cat.ts';
import type { Crumbs } from './crumbs.ts';
import type { Sheet } from './sheet.ts';

/** Seconds between digits, and that each is in the air. */
const EVERY = 0.085;
const FLIGHT = 0.34;
/** Points to a digit of the sheet, and from the middle of a figure's place to its last digit. */
const DIGIT = 7.75;
const LAST = 17;

interface Theft {
  readonly place: Place;
  /** What is still in the cell. */
  left: string;
  /** Whether its first digits go first, being nearest to the mouth. */
  readonly forwards: boolean;
  wait: number;
}

/** Takes figures out of a sheet, so that every sum follows each digit that goes. */
export function createTheft(sheet: Sheet, crumbs: Crumbs) {
  let theft: Theft | undefined;

  return {
    get place() {
      return theft?.place;
    },
    /** Begins to eat a figure from the side that `mouth` is on, and returns how long that takes. */
    begin(place: Place, mouth: Point) {
      const text = sheet.budget.shown(place.column, place.row)?.text ?? '';
      theft = { place, left: text, forwards: mouth.x < sheet.figureAt(place).x, wait: 0 };
      return { text, long: text.length * EVERY + FLIGHT };
    },
    stop() {
      theft = undefined;
    },
    update(dt: number, mouth: () => Point) {
      if (!theft) return;
      theft.wait -= dt;
      while (theft.wait <= 0 && theft.left !== '') {
        theft.wait += EVERY;
        const { place, left, forwards } = theft;
        const home = sheet.figureAt(place);
        const digit = forwards ? left[0]! : left.at(-1)!;
        const x = home.x + LAST - (forwards ? left.length - 1 : 0) * DIGIT;
        crumbs.send(digit, { x, y: home.y }, mouth, { long: FLIGHT, rise: 26, em: 22, rim: true });
        theft.left = forwards ? left.slice(1) : left.slice(0, -1);
        sheet.budget.nibble(place, theft.left);
        sheet.touch();
      }
      if (theft.left === '') theft = undefined;
    },
  };
}

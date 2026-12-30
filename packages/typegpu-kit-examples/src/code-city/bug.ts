// The bug: a slip of the pen in the source, whose squiggle gets up, grows legs and walks the city
// until someone treads on it

import { clock } from '@typegpu/kit';
import { AVENUE, LINE, type Building } from './city.ts';
import { SKIN, type Beasts } from './beasts.ts';
import { mix, ramp } from './curves.ts';

/** Words the bug misspells, one after another. */
const SLIPS = [
  ['heightOf', 'hieghtOf'],
  ['partingOf', 'paritngOf'],
  ['readonly', 'raedonly'],
] as const;

export interface Slip {
  /** The building that carries the word, and the word put right. */
  readonly building: number;
  readonly right: string;
  readonly wrong: string;
  readonly row: number;
  readonly column: number;
  /** Where in the word its wrong letters are. */
  readonly odd: readonly number[];
}

/** Where each slip falls: at its word's last place in the code, where it is used, not declared. */
export function slipsOf(city: readonly Building[]): Slip[] {
  return SLIPS.flatMap(([right, wrong]) => {
    const building = city.findLastIndex(({ text }) => text === right);
    const found = city[building];
    if (!found) return [];
    const odd = [...wrong].flatMap((letter, i) => (letter === right[i] ? [] : [i]));
    return [{ building, right, wrong, row: found.row, column: found.column, odd }];
  });
}

/** Its beat: how far either way of its own street it walks, and how fast it goes over it. */
const BEAT = { reach: 9, rate: 0.2 };
/** Radians its legs swing for each world unit it walks, and a second while it waits. */
const STRIDE = { walking: 1.5, waiting: 2.5 };
/** Its size on the page and in the city. */
const SIZE = { page: 2, city: 1.12 };
/** How high it leaps over the towers into the avenue, in world units. */
const LEAP = 34;
/** How far its middle hangs over the street, in its own size. */
const LEGROOM = 3.2;
/** Beads the squiggle is drawn from as it gets up and rolls itself into a shell. */
const BEADS = 28;
/** Crumbs that fly when it is squashed. */
const CRUMBS = 14;

/** A bug that walks the avenue of a city of so many lines, half way down it. */
export function createBug(lines: number) {
  let time = 0;
  /** Where it is: its middle on the ground, its feet's height, its size, and the way it faces. */
  const at = { x: 0, y: 0, z: 0, size: 0, heading: 0 };
  /** Seconds since it was squashed, or undefined while it lives. */
  let squashed: number | undefined;
  /** How far its legs have swung. */
  let step = 0;
  /** How wary it is of what comes down on it, 0 to 1: it stands still and looks up. */
  let wary = 0;
  /** The squiggle, 0 to 1 for how far it has rolled up, and where it lay. */
  let rolled = 0;
  let lay = { x: 0, z: 0, half: 0 };
  let grown = 0;
  /** How far it is off the ground, 0 to 1 at the top of its leap. */
  let aloft = 0;

  return {
    at,
    get alive() {
      return squashed === undefined;
    },
    /** Seconds since it was squashed. */
    get squashed() {
      return squashed ?? 0;
    },
    /** Whether the squiggle has left its line. */
    get up() {
      return rolled > 0;
    },
    /** Height of its middle over the ground. */
    get height() {
      return LEGROOM * at.size * 1.2;
    },

    /** Squashes it, or, with seconds enough since, clears it away unseen. */
    squash(since = 0) {
      squashed ??= since;
    },
    /** Comes back as the next slip. */
    hatch() {
      squashed = undefined;
      time = 0;
    },

    /**
     * Moves it: at home in the squiggle at `home` while the view is on the page, `out` 0, and in
     * the avenue once the view is in the city, `out` 1. It gets up as it sets out, or before, as
     * far as `stirred`. Returns whether it has just come down in the avenue.
     */
    update(
      dt: number,
      out: number,
      home: { readonly x: number; readonly z: number; readonly half: number },
      stirred: number,
      startled: boolean,
    ): boolean {
      if (squashed !== undefined) {
        squashed += dt;
        return false;
      }
      if (out > 0.75) time += dt * (1 - wary);
      const swing = time * BEAT.rate;
      const street = {
        x: AVENUE.x + Math.sin(swing * 2.3) * 0.5,
        z: (lines / 2) * LINE + Math.sin(swing) * BEAT.reach,
      };
      wary += ((startled ? 1 : 0) - wary) * clock.ease(dt, 9);
      rolled = Math.max(ramp(0.005, 0.1, out), ramp(0.05, 0.65, stirred));
      lay = home;
      const go = ramp(0.08, 0.72, out);
      // Up beside the word, so that can still be read
      const x = mix(home.x + (home.half + 10) * rolled, street.x, go);
      const z = mix(home.z, street.z, go) - Math.sin(go * Math.PI) * 6;
      // Faces the way it crosses the page, then down the avenue
      const crossing = Math.PI / 2 + Math.cos(go * Math.PI) * 0.3;
      const along = Math.cos(swing) > 0 ? 0 : Math.PI;
      const turned = ramp(0.55, 0.85, out);
      at.heading =
        time === 0
          ? mix(crossing, 0, turned)
          : at.heading + (along - at.heading) * clock.ease(dt, 1.6);
      const walked = Math.min(2, Math.hypot(x - at.x, z - at.z));
      step += (walked * STRIDE.walking + dt * STRIDE.waiting) * (1 - wary);
      const leapt = ramp(0.16, 0.76, out);
      const high = LEAP * 4 * leapt * (1 - leapt);
      const landed = leapt === 1 && at.y > 0;
      at.x = x;
      at.y = high;
      aloft = Math.sin(Math.PI * leapt);
      at.z = z;
      grown = Math.max(ramp(0.05, 0.13, out), ramp(0.4, 1, stirred));
      at.size = mix(SIZE.page, SIZE.city, ramp(0.45, 0.76, out));
      return landed;
    },

    /** Adds its body, or its crumbs, to what the frame draws. */
    addTo(beasts: Beasts, seconds: number) {
      const { x, y, z, size, heading } = at;
      const [sin, cos] = [Math.sin(heading), Math.cos(heading)];
      const gone = squashed ?? 0;
      const flat = squashed === undefined ? 1 : Math.max(0.05, 1 - gone * 14);
      const wide = 1 + (1 - flat) * 0.55;
      const fade = squashed === undefined ? ramp(0, 0.5, grown) : 1 - ramp(0.3, 0.7, gone);
      if (squashed === undefined && rolled > 0 && grown < 1) {
        let last: number[] | undefined;
        for (let i = 0; i <= BEADS; i++) {
          const k = i / BEADS;
          // Rolls up from its far end, so what is left of the line shortens
          const curled = ramp(0.6 * (1 - k), 0.6 * (1 - k) + 0.4, rolled);
          const turn = k * 5 * Math.PI + rolled * 4;
          const wound = 3.7 - 2.9 * k;
          const coil = [
            x + Math.cos(turn) * wound * size,
            4 * size,
            z + Math.sin(turn) * wound * size,
          ];
          const line = [lay.x + (2 * k - 1) * lay.half, 0.3, lay.z + 0.5 * Math.sin(i * 1.3)];
          const bead = line.map((from, axis) => mix(from, coil[axis]!, curled));
          const thick = mix(0.35, 0.5 * size, curled);
          if (last) beasts.add(SKIN.wrong, last, thick, bead);
          last = bead;
        }
      }
      const flying = squashed === undefined || gone > 1.1 ? 0 : CRUMBS;
      for (let i = 0; i < flying; i++) {
        const turn = i * 2.4;
        const out = (5 + (i % 5) * 2.6) * (1 - Math.exp(-gone * 1.8));
        const up = Math.max(0.2, (9 + (i % 7) * 2) * gone - 13 * gone * gone);
        const spot = [x + Math.cos(turn) * out, up, z + Math.sin(turn) * out];
        beasts.add(SKIN.shell, spot, (0.18 + (i % 3) * 0.1) * (1 - gone / 1.1));
      }
      if (size * fade < 0.01) return;

      const bob = Math.sin(step * 2) * 0.28 - wary * 0.35;
      /** Its own coordinates, right, up and forwards, to the world's. */
      const place = (right: number, up: number, ahead: number) => {
        const s = size * fade;
        return [
          x + (cos * right + sin * ahead) * wide * s,
          y + (up + (up > 0.4 ? bob : 0)) * s,
          z + (-sin * right + cos * ahead) * wide * s,
        ];
      };
      const thick = (radius: number) => radius * size * fade * wide;
      const add = (skin: number, a: number[], ra: number, b = a, rb = ra) =>
        beasts.add(skin, a, thick(ra), b, thick(rb), flat);

      /** The face comes out after the shell, and the legs last. */
      const face = ramp(0.3, 0.75, grown);
      const legs = ramp(0.5, 1, grown);
      add(SKIN.shell, place(0, 5.6, -1.9), 3.5, place(0, 5.7, 0.4), 3.3);
      add(SKIN.body, place(0, 4.3, 3 * face), 1.9, place(0, 4.2, 3.6 * face), 1.75);
      for (const side of [-1, 1]) {
        if (squashed === undefined) {
          add(SKIN.eye, place(side * 0.95, 5.3 + wary * 0.12, 4.65), (0.72 + wary * 0.14) * face);
          add(SKIN.pupil, place(side * 0.9, 5.25 + wary * 0.55, 5.15 + wary * 0.05), 0.36 * face);
        }
        const sway = Math.sin(seconds * 3 + side) * 0.3;
        const tip = place(side * (1.7 + wary * 0.5) + sway, 8.3 - wary * 0.5, 5.4 - wary * 2.2);
        add(SKIN.body, place(side * 0.6, 5.9, 3.9), 0.16 * legs, tip, 0.12 * legs);
        add(SKIN.shell, tip, 0.36 * legs);
        for (let i = 0; i < 3; i++) {
          const turn = step + ((i + (side > 0 ? 1 : 0)) % 2) * Math.PI;
          const swing = Math.sin(turn) * 0.9;
          const lift = Math.max(0, Math.cos(turn)) * 1.5 * (1 - wary) * (1 - aloft) + 2.4 * aloft;
          // In the air it throws its legs out
          const ahead = (i - 1) * 2.4 * (1 + 0.5 * aloft);
          const foot = 2.8 + 2.2 * aloft;
          const knee = place(
            side * (2.1 + (2 + 0.7 * aloft) * legs),
            5.2 + lift * 0.6,
            ahead + swing * 0.5,
          );
          add(SKIN.body, place(side * 2.1, 4, ahead * 0.8), 0.38 * legs, knee, 0.3 * legs);
          add(
            SKIN.body,
            knee,
            0.3 * legs,
            place(side * (2.1 + foot * legs), lift, ahead * 1.25 + swing),
            0.2 * legs,
          );
        }
      }
    },
  };
}

export type Bug = ReturnType<typeof createBug>;

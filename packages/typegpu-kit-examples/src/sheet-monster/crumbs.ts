import type { Font } from '@typegpu/kit';
import type { d, TgpuRoot } from 'typegpu';
import { FLAT } from './glyphs.ts';
import type { Point } from './cat.ts';
import { ROW } from './layout.ts';
import { createSheetOfMarks } from './writing.ts';

/** Most characters in the air at once. */
const MOST = 160;
/** Points a second faster that crumbs fall each second. */
const GRAVITY = 1500;
/** Seconds a crumb lasts, and a figure takes to fly home. */
const LIFE = 1.1;
const FLIGHT = 0.62;
type Rgb = readonly [number, number, number];
/** What a bar looks like as it tumbles, and how many of those a second. */
const TUMBLE = '|/-\\';
const TURNS = 22;
const INK: Rgb = [0.12, 0.14, 0.18];
const WHITE: Rgb = [1, 1, 1];
const RED: Rgb = [0.8, 0.12, 0.12];

interface Flight {
  readonly from: Point;
  /** Where it goes, wherever that is by then. */
  readonly to: () => Point;
  readonly wait: number;
  readonly long: number;
  /** Points it rises on the way. */
  readonly rise: number;
  /** Whether it has a white rim, to stand out over the page. */
  readonly rim: boolean;
}

interface Crumb {
  readonly text: string;
  readonly color: Rgb;
  readonly em: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  age: number;
  /** Where it lands, for a figure that flies home. */
  readonly home?: Flight;
}

/** Characters that leave the sheet: crumbs of what is eaten, bars that burst, and figures undone. */
export function createCrumbs(root: TgpuRoot, font: Font) {
  const writing = createSheetOfMarks(root, font, MOST);
  let crumbs: Crumb[] = [];
  let shown = false;
  /** Scatters the same way each time, so that a clip can be made again. */
  let turn = 0;
  const some = () => {
    turn = (turn * 16807 + 11) % 2147483647;
    return turn / 2147483647;
  };

  /** Breaks `text` up at a point. */
  const burst = (
    text: string,
    at: Point,
    options: { red?: boolean; wide?: number; em?: number } = {},
  ) => {
    const { red = false, wide = 30, em = 15 } = options;
    for (const character of text) {
      if (character === ' ' || crumbs.length >= MOST) continue;
      crumbs.push({
        text: character,
        color: red ? RED : INK,
        em: em * (0.75 + some() * 0.6),
        x: at.x + (some() - 0.5) * wide,
        y: at.y + (some() - 0.5) * 12,
        vx: (some() - 0.5) * 420,
        vy: -140 - some() * 330,
        age: 0,
      });
    }
  };

  return {
    marks: writing.marks,
    get count() {
      return writing.count;
    },
    burst,
    /** Breaks up bars that stand at `xs` in a box: left, top, right and bottom. */
    shatter(xs: readonly number[], box: d.v4f) {
      for (const x of xs) {
        for (let y = box.y + ROW; y < box.w; y += ROW * 3)
          burst('|', { x, y }, { em: 26, wide: 6 });
      }
    },
    /** Sends text from one point to another, `wait` seconds from now. */
    send(
      text: string,
      from: Point,
      to: () => Point,
      options: { wait?: number; long?: number; rise?: number; em?: number; rim?: boolean },
    ) {
      const { wait = 0, long = FLIGHT, rise = 110, em = 13, rim = false } = options;
      if (crumbs.length >= MOST) return;
      crumbs.push({
        text,
        color: rim ? RED : INK,
        em,
        x: from.x,
        y: from.y,
        vx: 0,
        vy: 0,
        age: 0,
        home: { from, to, wait, long, rise, rim },
      });
    },
    clear() {
      crumbs = [];
    },
    update(dt: number) {
      if (crumbs.length === 0 && !shown) return;
      writing.clear();
      for (const crumb of crumbs) {
        crumb.age += dt;
        const { home } = crumb;
        let size = crumb.em;
        if (home) {
          const t = Math.min(1, Math.max(0, (crumb.age - home.wait) / home.long));
          if (crumb.age < home.wait) continue;
          const s = t * t * (3 - 2 * t);
          const to = home.to();
          crumb.x = home.from.x + (to.x - home.from.x) * s;
          crumb.y = home.from.y + (to.y - home.from.y) * s - Math.sin(t * Math.PI) * home.rise;
          size *= 1 + Math.sin(t * Math.PI) * 0.9;
        } else {
          crumb.vy += GRAVITY * dt;
          crumb.x += crumb.vx * dt;
          crumb.y += crumb.vy * dt;
          size *= Math.min(1, (LIFE - crumb.age) * 4);
        }
        const style = { em: Math.max(0.1, size), kind: FLAT, align: 'middle' } as const;
        const tumbled = TUMBLE[Math.floor(crumb.age * TURNS + crumb.em * 9) % TUMBLE.length]!;
        const text = crumb.text === '|' ? tumbled : crumb.text;
        const set = (color: Rgb, weight: number) =>
          writing.set(text, crumb.x, crumb.y + size * 0.36, { ...style, color, weight });
        if (home?.rim) set(WHITE, 0.09);
        set(crumb.color, 0.012);
      }
      crumbs = crumbs.filter(({ age, home }) => age < (home ? home.wait + home.long : LIFE));
      shown = writing.count > 0;
      writing.flush();
    },
  };
}

/** Seconds from sending a figure home until it lands. */
export const HOME = FLIGHT;

export type Crumbs = ReturnType<typeof createCrumbs>;

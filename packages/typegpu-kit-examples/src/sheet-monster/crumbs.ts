import type { Font } from '@typegpu/kit';
import type { TgpuRoot } from 'typegpu';
import { FLAT } from './glyphs.ts';
import type { Point } from './cat.ts';
import { createSheetOfMarks } from './writing.ts';

/** Most characters in the air at once. */
const MOST = 160;
/** Points a second faster that crumbs fall each second. */
const GRAVITY = 1500;
/** Seconds a crumb lasts, and a figure takes to fly home. */
const LIFE = 1.1;
const FLIGHT = 0.62;
type Rgb = readonly [number, number, number];
const INK: Rgb = [0.12, 0.14, 0.18];
const RED: Rgb = [0.8, 0.12, 0.12];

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
  readonly home?: { readonly from: Point; readonly to: Point; readonly wait: number };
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

  return {
    marks: writing.marks,
    get count() {
      return writing.count;
    },
    /** Breaks `text` up at a point. */
    burst(text: string, at: Point, options: { red?: boolean; wide?: number; em?: number } = {}) {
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
    },
    /** Sends a figure from one point to another, `wait` seconds from now. */
    send(text: string, from: Point, to: Point, wait: number) {
      crumbs.push({
        text,
        color: INK,
        em: 13,
        x: from.x,
        y: from.y,
        vx: 0,
        vy: 0,
        age: 0,
        home: { from, to, wait },
      });
    },
    update(dt: number) {
      if (crumbs.length === 0 && !shown) return;
      writing.clear();
      for (const crumb of crumbs) {
        crumb.age += dt;
        const { home } = crumb;
        let size = crumb.em;
        if (home) {
          const t = Math.min(1, Math.max(0, (crumb.age - home.wait) / FLIGHT));
          if (crumb.age < home.wait) continue;
          const s = t * t * (3 - 2 * t);
          crumb.x = home.from.x + (home.to.x - home.from.x) * s;
          crumb.y = home.from.y + (home.to.y - home.from.y) * s - Math.sin(t * Math.PI) * 110;
          size *= 1 + Math.sin(t * Math.PI) * 0.9;
        } else {
          crumb.vy += GRAVITY * dt;
          crumb.x += crumb.vx * dt;
          crumb.y += crumb.vy * dt;
          size *= Math.min(1, (LIFE - crumb.age) * 4);
        }
        writing.set(crumb.text, crumb.x, crumb.y + size * 0.36, {
          color: crumb.color,
          weight: 0.012,
          em: Math.max(0.1, size),
          kind: FLAT,
          align: 'middle',
        });
      }
      crumbs = crumbs.filter(({ age, home }) => age < (home ? home.wait + FLIGHT : LIFE));
      shown = writing.count > 0;
      writing.upload();
    },
  };
}

/** Seconds from sending a figure home until it lands. */
export const HOME = FLIGHT;

export type Crumbs = ReturnType<typeof createCrumbs>;

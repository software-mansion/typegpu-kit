// Crumbs: letters that break off the grid, tumble and fall off the page. They live on the screen,
// in pixels

import type { Printer } from './print.ts';
import { GLYPHS } from './strokes.ts';
import type { Point } from './torus.ts';

const CAPACITY = 640;

interface Crumb {
  x: number;
  y: number;
  dx: number;
  dy: number;
  turn: number;
  readonly spin: number;
  readonly size: number;
  readonly glyph: number;
  readonly color: Point;
}

const random = (from: number, to: number) => from + Math.random() * (to - from);

export function createCrumbs() {
  let crumbs: Crumb[] = [];
  return {
    /** Throws `count` letters from a point, `unit` pixels standing for one unit of the world. */
    burst(
      x: number,
      y: number,
      unit: number,
      size: number,
      count: number,
      push: number,
      colors: readonly Point[],
    ) {
      for (let k = 0; k < count && crumbs.length < CAPACITY; k++) {
        const angle = random(0, Math.PI * 2);
        const away = Math.sqrt(Math.random()) * unit * 0.55 * push;
        const speed = random(0.6, 5.2) * unit * push;
        crumbs.push({
          x: x + Math.cos(angle) * away,
          y: y + Math.sin(angle) * away,
          dx: Math.cos(angle) * speed + random(0, 1.2) * unit * push,
          dy: Math.sin(angle) * speed - random(0.5, 3) * unit,
          turn: random(-0.5, 0.5),
          spin: random(-9, 9),
          size: size * random(0.85, 2.3),
          glyph: 1 + Math.floor(random(0, GLYPHS - 1)),
          color: colors[Math.floor(random(0, colors.length))]!,
        });
      }
    },

    step(dt: number, unit: number, bottom: number) {
      if (!crumbs.length) return;
      for (const one of crumbs) {
        one.dy += 13 * unit * dt;
        one.x += one.dx * dt;
        one.y += one.dy * dt;
        one.turn += one.spin * dt;
      }
      crumbs = crumbs.filter((one) => one.y < bottom + one.size);
    },

    /** Places them for this frame, shrinking away from the text below `top` and left of `right`. */
    place(printer: Printer, top: number, right: number) {
      for (const { x, y, size, turn, glyph, color } of crumbs) {
        const clear = Math.min(1, Math.max(0, Math.max(x - right, top - y) / (size * 3)));
        if (clear > 0) printer.add(x, y, size * clear, turn, glyph, color);
      }
    },
  };
}
export const LETTERS = CAPACITY;

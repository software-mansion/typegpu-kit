// What the printer prints: each task's page of rules and lettering, with a window left for its
// picture

import { d, type TgpuRoot } from 'typegpu';
import { LENGTH } from './sheet.ts';
import { createPage } from './type.ts';

/** Dots the head prints across the paper, whose width is one unit. */
export const DOTS = 400;
/** Texture samples along a dot's side. */
const SCALE = 2;

/** The picture's window: how far down the ticket its middle is, and half its size, in units. */
export const WINDOW = { middle: 0.602, half: d.vec2f(0.455, 0.392) };

const MARGIN = 18;
const TITLE = { size: 47, weight: 8.6, spacing: 11.5 };
const SMALL = { size: 15, weight: 2.7, spacing: 5 };

export interface Page {
  readonly title: string;
  /** Its place in the list, such as `1/5`. */
  readonly count: string;
}

/** Lays every title's page side by side in the layers of one texture. */
export function createTickets(root: TgpuRoot, titles: readonly Page[]) {
  const height = LENGTH * DOTS;
  const right = DOTS - MARGIN;
  const middle = WINDOW.middle * DOTS;
  const halfX = WINDOW.half.x * DOTS + 1.5;
  const halfY = WINDOW.half.y * DOTS + 1.5;

  const pages = titles.map(({ title, count }) => {
    const page = createPage(DOTS, height, SCALE);
    // The box to tick, and what number this is
    page.box(MARGIN + 2, 45, MARGIN + 25, 68, 3);
    page.text('TO DO', MARGIN + 38, 49, SMALL);
    if (count)
      page.text(count, right - page.measure(count, SMALL.size, SMALL.spacing) - 1, 49, SMALL);
    page.box(DOTS / 2 - halfX, middle - halfY, DOTS / 2 + halfX, middle + halfY, 4);
    page.justify(title, MARGIN, right, middle + halfY + 15, TITLE);
    return page;
  });

  const { columns, rows } = pages[0]!;
  const texture = root
    .createTexture({ size: [columns, rows, titles.length], format: 'r8unorm' })
    .$usage('sampled');
  const all = new Uint8Array(columns * rows * titles.length);
  pages.forEach((page, k) => all.set(page.field, k * columns * rows));
  texture.write(all);
  return texture;
}

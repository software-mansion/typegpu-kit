// The words of the app and of the sheet, drawn into textures: ink for the phone, and for the
// embroidery the distance to each letter's edge, which gives the thread its height

import { passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { MENU, SIDE } from './layout.ts';

/** The embroidered part of the front: its material heights, and texels per unit. */
export const PATCH = { low: -2.75, high: -0.6, texels: 280 };
/** Height of the embroidered letters' em, in units. */
const EM = 0.5;
/** The phone's page: its half width in units and texels per unit. */
export const PAGE = { half: 3.5, texels: 190 };

const farther: GPUBlendState = {
  color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
  alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
};

/** The menu's letters as distance, 0.5 at their edge and 1 deep inside. */
export function createEmbroidery(root: TgpuRoot, font: Font) {
  const size = {
    width: Math.ceil(SIDE * 2 * PATCH.texels),
    height: Math.ceil((PATCH.high - PATCH.low) * PATCH.texels),
  };
  const page = targets.create(root, size, { thread: { format: 'rgba8unorm', sampled: true } });
  const words = text.create(root, font, {
    capacity: MENU.length,
    length: 20,
    place: text.screen,
    shade: (fragment) => {
      'use gpu';
      const height = std.saturate(0.5 + (fragment.distance / fragment.reach) * 0.5);
      return d.vec4f(height);
    },
    blend: farther,
    label: 'embroidery',
  });
  for (const [i, line] of MENU.entries()) {
    words.write(i, line.text, { em: EM * PATCH.texels, tracking: 0.015 });
    words.labels.patch({
      [i]: { position: [size.width / 2, (PATCH.high - line.y) * PATCH.texels, 0.5] },
    });
  }
  const paint = passes.create(root, { color: page.thread, label: 'embroidery' });
  paint.add(words.drawing);
  let sewn = false;
  return {
    thread: page.thread,
    /** Draws the letters once. */
    record(frame: Frame) {
      if (!sewn) paint.record(frame);
      sewn = true;
    },
  };
}

/** Lines of the page, by their first line's height below the phone's top edge. */
const LINES = [
  { text: 'nook', em: 0.56, below: 0.7, x: -3.05 },
  { text: 'The Old\nMill House', em: 0.77, below: 1.68, x: -3.05 },
  { text: 'Entire house, quiet nights', em: 0.3, below: 3.32, x: -3.05 },
];
/** The label that counts its guests: its middle and half size, below the phone's top edge. */
export const COUNT = { x: -2.02, below: 4.08, half: [1.04, 0.36] as const, em: 0.42 };

/** The phone's page as coverage: white words in red, the guest count in green. */
export function createPage(root: TgpuRoot, font: Font, tallest: number) {
  const size = {
    width: Math.ceil(PAGE.half * 2 * PAGE.texels),
    height: Math.ceil(tallest * PAGE.texels),
  };
  const page = targets.create(root, size, { ink: { format: 'rgba8unorm', sampled: true } });
  const words = text.create(root, font, {
    capacity: LINES.length + 1,
    length: 40,
    place: text.screen,
    label: 'page',
  });
  const paint = passes.create(root, { color: page.ink, label: 'page' });
  paint.add(words.drawing);
  const across = (x: number) => (x + PAGE.half) * PAGE.texels;
  for (const [i, line] of LINES.entries()) {
    words.write(i, line.text, {
      em: line.em * PAGE.texels,
      align: 'left',
      baseline: 'cap',
      tracking: -0.025,
      leading: 1.02,
    });
    words.labels.patch({
      [i]: { position: [across(line.x), line.below * PAGE.texels, 0.5], color: [1, 0, 0, 1] },
    });
  }
  words.labels.patch({
    [LINES.length]: {
      position: [across(COUNT.x), COUNT.below * PAGE.texels, 0.5],
      color: [0, 1, 0, 1],
    },
  });
  let shown = 0;

  return {
    ink: page.ink,
    /** Draws the page when the number of guests changed. */
    record(frame: Frame, guests: number) {
      if (guests === shown) return;
      shown = guests;
      words.write(LINES.length, `Sleeps ${guests}`, {
        em: COUNT.em * PAGE.texels,
        tracking: -0.01,
      });
      paint.record(frame);
    },
  };
}

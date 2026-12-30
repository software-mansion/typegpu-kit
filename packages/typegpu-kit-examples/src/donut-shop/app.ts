// The app round the donut: the shop's name, what is happening to the order and when it might come

import { text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Status } from './cues.ts';

const [NAME, TITLE, NEWS] = [0, 1, 2];
const LABELS = 3;
const INK = d.vec3f(0.24, 0.08, 0.17);
/** Seconds between a headline's letters, and that each takes to rise. */
const STAGGER = 0.012;
const RISE = 0.2;

/** Where things stand on the screen, in pixels, with `unit` pixels to a unit of the world. */
export interface Layout {
  readonly width: number;
  readonly height: number;
  readonly pixelRatio: number;
  readonly wide: boolean;
  /** The middle of the donut. */
  readonly x: number;
  readonly y: number;
  readonly unit: number;
}

export function layoutOf(width: number, height: number, pixelRatio: number): Layout {
  const wide = width > height * 1.15;
  const unit = wide
    ? Math.min(height * 0.278, width * 0.19)
    : Math.min(width * 0.285, height * 0.2);
  const x = width * (wide ? 0.635 : 0.5);
  return { width, height, pixelRatio, wide, x, y: height * (wide ? 0.5 : 0.44), unit };
}

export function createApp(root: TgpuRoot, font: Font) {
  /** Seconds since the status changed, and how much of the app shows. */
  const shown = root.createUniform(d.vec2f);

  const rise = (label: number, glyph: number) => {
    'use gpu';
    if (label === NAME) return shown.$.y;
    const from = std.select(d.f32(0), 0.1, label === NEWS) + d.f32(glyph) * STAGGER;
    const t = std.saturate((shown.$.x - from) / RISE);
    return 1 - (1 - t) * (1 - t) * (1 - t);
  };
  const set = text.create(root, font, {
    capacity: LABELS,
    length: 40,
    label: 'app',
    place: (position, offset, glyph) => {
      'use gpu';
      const up = 1 - rise(glyph.label, glyph.glyph);
      return text.screen(position, offset - d.vec2f(0, up * glyph.em * 0.45));
    },
    shade: (fragment) => {
      'use gpu';
      const alpha =
        fragment.color.w *
        std.saturate(rise(fragment.label, fragment.glyph) * 1.6) *
        std.saturate(fragment.distance + 0.5);
      return d.vec4f(fragment.color.xyz * alpha, alpha);
    },
  });
  for (let label = 0; label < LABELS; label++)
    set.labels.patch({ [label]: { color: d.vec4f(INK, 1) } });

  let said: Status | undefined;
  let shape: Layout | undefined;
  /** Where the headline is, in pixels: below `top` and left of `right`, `margin` from the edges. */
  const area = { top: 0, right: 0, margin: 0 };
  return {
    drawing: set.drawing,
    area,

    /** Sets the page, when what it says or the screen has changed. */
    write(status: Status, layout: Layout) {
      if (status === said && layout === shape) return;
      [said, shape] = [status, layout];
      const { title, news } = status;
      const { width, height, pixelRatio, wide } = layout;
      const margin = Math.min(width, height) * 0.055;
      const big = wide
        ? Math.min(height * 0.112, width * 0.066)
        : Math.min(width * 0.145, height * 0.085);
      const small = big * (wide ? 0.42 : 0.38);
      const em = (pixels: number) => pixels / pixelRatio;
      const at = (label: number, x: number, y: number) =>
        set.labels.patch({ [label]: { position: d.vec3f(x, y, 0) } });

      set.write(NAME, 'donut.c', {
        em: em(small * (wide ? 0.95 : 1.1)),
        align: 'left',
        baseline: 'cap',
        tracking: -0.02,
      });
      at(NAME, margin, margin);

      const foot = height - margin;
      set.write(NEWS, news, { em: em(small), align: 'left', baseline: 'alphabetic' });
      at(NEWS, margin, foot);
      const lines = title.split('\n').length;
      set.write(TITLE, title, {
        em: em(big),
        align: 'left',
        baseline: 'alphabetic',
        tracking: -0.035,
        leading: 0.94,
      });
      area.top = title ? foot - small * 1.75 - (lines - 1) * big * 0.94 - big : height;
      area.margin = wide ? margin : margin * 0.5;
      const longest = Math.max(...title.split('\n').map((line) => line.length));
      area.right = wide ? margin + Math.max(longest * big, news.length * small) * 0.48 : width;
      at(TITLE, margin, foot - small * 1.75 - (lines - 1) * big * 0.94);
    },

    /** Shows the app with the iris `open`, and its name while characters are not `print`ed large. */
    show(typed: number, open: number, print: number) {
      const clear = 1 - Math.min(1, Math.max(0, print * 5 - 5.2));
      shown.write(d.vec2f(typed, Math.min(clear, Math.max(0, open * 4 - 2.4))));
    },
  };
}

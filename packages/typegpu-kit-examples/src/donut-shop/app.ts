// The app round the donut: the shop's name, what is happening to the order and when it might come

import { text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Status } from './story.ts';

const [NAME, ORDER, TITLE, NEWS] = [0, 1, 2, 3];
const LABELS = 4;
const INK = d.vec3f(0.24, 0.08, 0.17);
/** Seconds between a headline's letters, and that each takes to rise. */
const STAGGER = 0.022;
const RISE = 0.26;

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
  const unit = wide ? Math.min(height * 0.278, width * 0.19) : Math.min(width * 0.31, height * 0.2);
  const x = width * (wide ? 0.635 : 0.5);
  return { width, height, pixelRatio, wide, x, y: height * (wide ? 0.5 : 0.4), unit };
}

export function createApp(root: TgpuRoot, font: Font) {
  /** Seconds since the status changed, how much of the app shows, and of the order's number. */
  const shown = root.createUniform(d.vec4f);

  const rise = (label: number, glyph: number) => {
    'use gpu';
    if (label === NAME) return shown.$.y;
    if (label === ORDER) return shown.$.z;
    const from = std.select(d.f32(0), 0.18, label === NEWS) + d.f32(glyph) * STAGGER;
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
    set.labels.patch({ [label]: { color: d.vec4f(INK, label === ORDER ? 0.62 : 1) } });

  let said = '';
  return {
    drawing: set.drawing,

    /** Sets the page, when what it says or the screen has changed. */
    write({ title, news }: Status, { width, height, pixelRatio, wide }: Layout) {
      const key = `${title}|${news}|${width}|${height}|${pixelRatio}`;
      if (key === said) return;
      said = key;
      const margin = Math.min(width, height) * 0.055;
      const big = wide
        ? Math.min(height * 0.112, width * 0.066)
        : Math.min(width * 0.145, height * 0.085);
      const small = big * (wide ? 0.27 : 0.33);
      const em = (pixels: number) => pixels / pixelRatio;
      const at = (label: number, x: number, y: number) =>
        set.labels.patch({ [label]: { position: d.vec3f(x, y, 0) } });

      set.write(NAME, 'donut.c', {
        em: em(small * 1.25),
        align: 'left',
        baseline: 'cap',
        tracking: -0.02,
      });
      at(NAME, margin, margin);
      set.write(ORDER, 'Order #0x2A', { em: em(small), align: 'right', baseline: 'cap' });
      at(ORDER, width - margin, margin);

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
      at(TITLE, margin, foot - small * 1.75 - (lines - 1) * big * 0.94);
    },

    show(typed: number, open: number, zoom: number) {
      const showing = Math.min(1, Math.max(0, open * 4 - 2.4));
      shown.write(d.vec4f(typed, showing, zoom > 1.3 ? 0 : showing, 0));
    },
  };
}

// The app round the beach: who it is, which day, and what became of the message

import { text, type Surface } from '@typegpu/kit';
import type { Baked } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import type { Plan } from './beach.ts';
import type { Thread } from './thread.ts';

const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
const WAVES = [
  '',
  'Messages disappear after 1 wave',
  'Messages disappear after 2 waves',
  'Messages disappear after 3 waves',
];
/** The labels, in order. */
const [NAME, SEEN, DAY, NOTICE, STATUS] = [0, 1, 2, 3, 4];
const LENGTH = 36;
/** Picture height in pixels, and its width, that text sizes are given for. */
const TALL = 800;
const WIDE = 620;
const INK = [0.085, 0.035, 0.03] as const;
const PALE = [0.95, 0.86, 0.78] as const;

export function createChrome(root: TgpuRoot, surface: Surface, baked: Baked) {
  const font = text.font(root, baked);
  const set = text.create(root, font, {
    capacity: 5,
    length: LENGTH,
    place: text.screen,
    label: 'chrome',
  });
  let day = 1;
  let waves = 3;
  let status = '';
  /** How far the status has gone from ink on dry sand to pale over the water. */
  let paled = 0;
  let shown = 0;
  /** The same for the names over the beach, which only the last wave reaches. */
  let washed = 0;
  let unit = 1;
  let spot: readonly [number, number] = [0, 0];

  const color = (label: number, alpha: number, pale = 0) => {
    const mixed = INK.map((ink, i) => ink + (PALE[i]! - ink) * pale) as [number, number, number];
    set.labels.patch({ [label]: { color: d.vec4f(...mixed, alpha) } });
  };
  const put = (
    label: number,
    line: string,
    at: readonly [number, number],
    size: number,
    align: 'left' | 'center' | 'right',
  ) => {
    set.labels.patch({ [label]: { position: d.vec3f(at[0] * unit, at[1] * unit, 0) } });
    set.write(label, line, {
      em: (size * unit) / surface.pixelRatio,
      align,
      baseline: 'cap',
      tracking: size < 20 ? 0.005 : -0.015,
    });
  };

  const tint = () => {
    for (const label of [NAME, DAY]) color(label, 0.92, washed);
    for (const label of [SEEN, NOTICE]) color(label, 0.8, washed);
  };

  const header = () => {
    const wide = surface.width / unit;
    put(NAME, 'Mum', [34, 30], 31, 'left');
    put(SEEN, 'last seen at low tide', [34, 64], 17, 'left');
    put(DAY, DAYS[day % DAYS.length]!, [wide - 34, 30], 22, 'right');
    put(NOTICE, WAVES[waves]!, [wide - 34, 60], 17, 'right');
  };

  return {
    drawing: set.drawing,

    /** Lays the text out for a picture's size and a thread's place in it. */
    fit(plan: Plan, thread: Thread) {
      unit = Math.min(surface.height / TALL, surface.width / WIDE);
      const { middle, half } = thread.mine;
      const [x, y] = plan.pictureAt(middle[0] + half[0] - 0.06, middle[1] - half[1] - 0.052);
      spot = [(x * surface.width) / unit, (y * surface.height) / unit];
      tint();
      header();
      this.say(status);
    },

    /** The words under the reply. */
    say(words: string) {
      status = words;
      put(STATUS, words, spot, 17.5, 'right');
      shown = 0;
      color(STATUS, 0, paled);
    },

    /** Starts the next day, or the first. */
    dawn(first: boolean) {
      if (!first) day++;
      waves = 3;
      paled = 0;
      header();
      this.say('');
    },

    /** One wave fewer until everything is gone. */
    wave() {
      waves = Math.max(0, waves - 1);
      header();
    },

    /** Fades the status in, and each from ink to pale once the sand under it is dark. */
    update(dt: number, dark: boolean, darkAbove: boolean) {
      if (washed !== (darkAbove ? 1 : 0)) {
        washed = Math.min(1, Math.max(0, washed + (darkAbove ? dt : -dt) * 2));
        tint();
      }
      if (!status || (shown >= 1 && paled === (dark ? 1 : 0))) return;
      shown = Math.min(1, shown + dt * 3);
      paled = Math.min(1, Math.max(0, paled + (dark ? dt : -dt) * 4));
      color(STATUS, shown * 0.85, paled);
    },
  };
}

export type Chrome = ReturnType<typeof createChrome>;

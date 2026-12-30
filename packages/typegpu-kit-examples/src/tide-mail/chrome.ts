// The app round the beach: who it is, which day, and what became of the message

import { text, type Baked, type Surface } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { BeachParts, Plan } from './beach.ts';
import { standing } from './sand.ts';
import { STACKED, type Thread } from './thread.ts';

const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
/** What the app says of the thread with so many waves to go. */
const WAVES = [
  '',
  'Disappears with the next wave',
  'Disappears in 2 waves',
  'Disappears in 3 waves',
];
const TAKEN = 'Out for delivery';
/** The labels, in order. */
const [NAME, SEEN, DAY, NOTICE, STATUS] = [0, 1, 2, 3, 4];
const LABELS = 5;
const LENGTH = 36;
/** Picture height in pixels, and its width, that text sizes are given for. */
const TALL = 800;
const WIDE = 620;
/** The text's colour on dry sand, on wet sand and water, and behind it there. */
const INK = d.vec3f(0.085, 0.035, 0.03);
const PALE = d.vec3f(1, 0.9, 0.8);
const DARK = d.vec3f(0.03, 0.015, 0.016);

/** Text that is ink where the sand under it is dry, and pale where it is wet. */
export function createChrome(root: TgpuRoot, surface: Surface, baked: Baked, beach: BeachParts) {
  const font = text.font(root, baked);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** The middle of each label in the picture, from 0 to 1, whose sand decides its colour. */
  const spots = root.createUniform(d.arrayOf(d.vec4f, LABELS));

  const set = text.create(root, font, {
    capacity: LABELS,
    length: LENGTH,
    place: text.screen,
    label: 'chrome',
    shade: ({ label, color, distance, round, reach }) => {
      'use gpu';
      const spot = spots.$[label];
      const ground = beach.hit(beach.rayAt(spot.xy));
      const wet = std.textureSampleLevel(standing.$.sand, smooth.$, beach.uvAt(ground), 0).y;
      const pale = std.smoothstep(0.38, 0.52, wet);
      const cover = std.saturate(distance + 0.5) * color.w;
      const behind = std.smoothstep(-reach, 0, round) * 0.5 * pale * color.w * (1 - cover);
      return d.vec4f(std.mix(INK, PALE, pale) * cover + DARK * behind, cover + behind);
    },
  });
  let day = 1;
  let waves = 3;
  let taken = false;
  let status = '';
  let shown = 0;
  /** How lately the count of waves changed, from 1 down to 0. */
  let ticked = 0;
  let unit = 1;
  let spot: readonly [number, number] = [0, 0];

  const color = (label: number, alpha: number) => {
    set.labels.patch({ [label]: { color: d.vec4f(1, 1, 1, alpha) } });
  };
  const put = (
    label: number,
    line: string,
    at: readonly [number, number],
    size: number,
    align: 'left' | 'center' | 'right',
  ) => {
    const [x, y, em] = [at[0] * unit, at[1] * unit, size * unit];
    const { width, height } = surface;
    set.labels.patch({ [label]: { position: d.vec3f(x, y, 0) } });
    const side = align === 'left' ? 1 : align === 'right' ? -1 : 0;
    const aside = (side * line.length * em) / 4;
    spots.patch({ [label]: d.vec4f((x + aside) / width, (y + em / 3) / height, 0, 0) });
    set.write(label, line, {
      em: em / surface.pixelRatio,
      align,
      baseline: 'cap',
      tracking: size < 24 ? 0 : -0.012,
    });
  };

  const header = () => {
    const wide = surface.width / unit;
    // A narrow picture has no room for all three beside each other
    const below = surface.width / surface.height < STACKED;
    put(NAME, 'Mum', [34, 30], 32, 'left');
    put(SEEN, 'last seen at low tide', [34, 67], 19, 'left');
    put(DAY, DAYS[day % DAYS.length]!, [wide - 34, 30], 24, 'right');
    put(NOTICE, taken ? TAKEN : WAVES[waves]!, [wide / 2, below ? 112 : 32], 38, 'center');
  };

  return {
    drawing: set.drawing,

    /** Lays the text out for a picture's size and a thread's place in it. */
    fit(plan: Plan, thread: Thread) {
      unit = Math.min(surface.height / TALL, surface.width / WIDE);
      const { middle, half } = thread.mine;
      const [x, y] = plan.pictureAt(middle[0] + half[0] - 0.09, middle[1] - half[1] - 0.052);
      spot = [(x * surface.width) / unit, (y * surface.height) / unit];
      for (const label of [NAME, DAY, NOTICE]) color(label, 0.95);
      color(SEEN, 0.8);
      header();
      this.say(status);
    },

    /** The words under the reply. */
    say(words: string) {
      status = words;
      put(STATUS, words, spot, 27, 'right');
      shown = 0;
      color(STATUS, 0);
    },

    /** Starts the next day, or the first. */
    dawn(first: boolean) {
      if (!first) day++;
      waves = 3;
      taken = false;
      header();
      this.say('');
    },

    /** The crab has it. */
    deliver() {
      taken = true;
      ticked = 1;
      header();
      this.say('');
    },

    /** One wave fewer until everything is gone. */
    wave() {
      waves = Math.max(0, waves - 1);
      ticked = 1;
      header();
    },

    /** Fades the status in, and the count when it changes. */
    update(dt: number) {
      if (status && shown < 1) {
        shown = Math.min(1, shown + dt * 3);
        color(STATUS, shown * 0.95);
      }
      if (ticked > 0) {
        ticked = Math.max(0, ticked - dt * 2.5);
        color(NOTICE, 0.95 * (1 - ticked));
      }
    },
  };
}

export type Chrome = ReturnType<typeof createChrome>;

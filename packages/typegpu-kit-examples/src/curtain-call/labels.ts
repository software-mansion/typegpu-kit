import { cameras, passes, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { DURATION } from './act.ts';
import type { Layout } from './layout.ts';
import type { Light } from './light.ts';

const TITLE = 0;
const LINE = 1;
const TIME = 2;
const CAPTION = 3;

/** Seconds as a player writes them, such as `0:07`. */
const written = (seconds: number) => {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
};

/** The video's title under the card, and the time beside the controls. */
export function createLabels(root: TgpuRoot, font: Font, light: Light) {
  const set = text.create(root, font, {
    capacity: 4,
    length: 48,
    place: (position, offset) => {
      'use gpu';
      return cameras.toClip(position + d.vec3f(offset, 0));
    },
    shade: (fragment) => {
      'use gpu';
      const ink = std.mix(d.vec3f(0.84, 0.76, 0.7), d.vec3f(0.05, 0.025, 0.04), light.mood.$.house);
      const fill = std.saturate(fragment.distance + 0.5) * fragment.color.w;
      if (fragment.label === CAPTION) {
        // Captions are read over anything: cream with a dark edge
        const wide = std.min(fragment.reach - 0.5, 3);
        const edge = std.saturate(fragment.round + wide + 0.5) * 0.85;
        return d.vec4f(d.vec3f(0.95, 0.89, 0.78) * fill, std.max(fill, edge));
      }
      return d.vec4f(ink * fill, fill);
    },
    label: 'labels',
  });
  let shown = -1;
  let said = '';
  let titled = '';

  return {
    drawing: (pass: passes.Pass) => set.drawing(pass),

    fit(layout: Layout) {
      const left = -layout.card.x + 0.02;
      const under = layout.card.bottom;
      set.labels.patch({
        [TITLE]: { position: d.vec3f(left, under - 0.115, 0.002), color: d.vec4f(1) },
        [LINE]: { position: d.vec3f(left, under - 0.245, 0.002), color: d.vec4f(1, 1, 1, 0.62) },
        [TIME]: {
          position: d.vec3f(-layout.window[0] + 0.95, layout.buttons, 0.002),
          color: d.vec4f(1, 1, 1, 0.8),
        },
        [CAPTION]: { position: d.vec3f(0, -layout.window[1] + 0.135, 0.62), color: d.vec4f(1) },
      });
      const style = { align: 'left', baseline: 'middle' } as const;
      set.write(LINE, 'The Velvet Player   214 in the stalls', { em: 0.074, ...style });
      shown = -1;
      said = titled = '';
    },

    /** Titles the video. */
    title(words: string) {
      if (words === titled) return;
      titled = words;
      const style = { align: 'left', baseline: 'middle' } as const;
      set.write(TITLE, words, { em: 0.128, tracking: -0.012, ...style });
    },

    /** Shows a caption over the foot of the video, or none. */
    caption(words: string) {
      if (words === said) return;
      said = words;
      set.write(CAPTION, words, { em: 0.078, align: 'center', baseline: 'middle' });
    },

    show(seconds: number) {
      const whole = Math.floor(seconds);
      if (whole === shown) return;
      shown = whole;
      set.write(TIME, `${written(seconds)} / ${written(DURATION)}`, {
        em: 0.066,
        align: 'left',
        baseline: 'middle',
      });
    },
  };
}

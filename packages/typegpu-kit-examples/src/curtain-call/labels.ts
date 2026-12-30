import { cameras, passes, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { DURATION } from './act.ts';
import type { Layout } from './layout.ts';
import type { Light } from './light.ts';

const TITLE = 0;
const LINE = 1;
const TIME = 2;

/** Seconds as a player writes them, such as `0:07`. */
const written = (seconds: number) => {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
};

/** The video's title under the card, and the time beside the controls. */
export function createLabels(root: TgpuRoot, font: Font, light: Light) {
  const set = text.create(root, font, {
    capacity: 3,
    length: 48,
    place: (position, offset) => {
      'use gpu';
      return cameras.toClip(position + d.vec3f(offset, 0));
    },
    shade: (fragment) => {
      'use gpu';
      const ink = std.mix(
        d.vec3f(0.84, 0.76, 0.7),
        d.vec3f(0.05, 0.025, 0.04),
        light.mood.$.house,
      );
      const alpha = std.saturate(fragment.distance + 0.5) * fragment.color.w;
      return d.vec4f(ink * alpha, alpha);
    },
    label: 'labels',
  });
  let shown = -1;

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
      });
      const style = { align: 'left', baseline: 'middle' } as const;
      set.write(TITLE, 'Man pulls rabbit from hat', { em: 0.128, tracking: -0.012, ...style });
      set.write(LINE, 'The Velvet Player  ·  214 in the stalls', { em: 0.074, ...style });
      shown = -1;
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

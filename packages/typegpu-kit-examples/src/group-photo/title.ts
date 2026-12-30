import { text, type Baked } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import type { Mood } from './moods.ts';

const NAME = 'Everyone';
const MEMBERS = 'members, all online';
/** What the chat says is going round. */
const NEWS: Record<Mood, string> = {
  calm: 'say something nice',
  yawn: 'a yawn is going around…',
  laugh: 'somebody told the joke again…',
  love: 'somebody is in love…',
  gasp: 'somebody saw the ending…',
  sulk: 'somebody was left on read…',
};
const INK = d.vec4f(0.13, 0.1, 0.14, 1);
const QUIET = d.vec4f(0.13, 0.1, 0.14, 0.78);
const GREEN = d.vec4f(0.08, 0.55, 0.3, 1);
/** The space the infinity sign takes, in em: 1.3 for itself, and the rest a gap. */
export const SIGN = 1.6;

/** The group's name, its members and the news, under the photo. */
export function createTitle(root: TgpuRoot, baked: Baked) {
  const set = text.create(root, text.font(root, baked), {
    capacity: 3,
    length: 32,
    place: text.screen,
    label: 'group name',
  });
  let shown: Mood | undefined;
  let em = 0;

  return {
    drawing: set.drawing,
    /** Lays the lines out from `x` and `y` in pixels. Returns the infinity sign's middle. */
    layout(x: number, y: number, size: number, pixels: number): readonly [number, number] {
      em = size;
      shown = undefined;
      const small = size * 0.56;
      set.write(0, NAME, { em: size, baseline: 'cap', tracking: -0.02 });
      const { width } = set.write(1, MEMBERS, { em: small, baseline: 'middle' });
      const line = y + size * 1.28 * pixels;
      const shift = (SIGN * small * pixels) / 2;
      set.labels.patch({
        0: { position: d.vec3f(x, y, 0), color: INK },
        1: { position: d.vec3f(x + shift, line, 0), color: QUIET },
        2: { position: d.vec3f(x, line + small * 1.78 * pixels, 0), color: GREEN },
      });
      return [x + shift - (width * pixels) / 2 - (SIGN - 0.65) * small * pixels, line];
    },
    /** Tells which mood is going round. */
    tell(mood: Mood) {
      if (mood === shown) return;
      shown = mood;
      set.write(2, NEWS[mood], { em: em * 0.6, baseline: 'middle' });
    },
  };
}

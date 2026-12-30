// The lock screen's type, laid on the glass

import { text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

const [CLOCK, DATE, HINT] = [0, 1, 2];
const COLOR = d.vec3f(1, 0.9, 0.78);

const place = (z: number, alpha: number) => ({
  position: d.vec3f(0, 0.004, z),
  color: d.vec4f(COLOR, alpha),
});

export function createLabels(root: TgpuRoot, font: Font) {
  /** The type's alpha, and the light that falls on it. */
  const shown = root.createUniform(d.vec2f, d.vec2f(1, 0));
  const set = text.create(root, font, {
    capacity: 3,
    length: 24,
    place: text.ground,
    shade: ({ label, distance, color, reach }) => {
      'use gpu';
      // Large type is drawn thinner than the font, as lock screens like it
      const thin = std.select(d.f32(0), 0.045 * reach, label === CLOCK);
      const alpha = std.saturate(distance + 0.5 - thin) * color.w * shown.$.x;
      return d.vec4f(color.xyz * (alpha * (1 + shown.$.y)), alpha);
    },
  });
  set.labels.write([place(-6.75, 1), place(-5.5, 0.62), place(5.4, 0.9)]);
  set.write(DATE, 'Thursday 4 June', { em: 0.42, tracking: 0.01 });
  let [clock, hint, alpha, light] = ['', '', 1, 0];
  return {
    drawing: set.drawing,
    write(next: { clock: string; hint: string; alpha: number; light: number; large: boolean }) {
      if (next.clock !== clock) {
        clock = next.clock;
        set.write(CLOCK, clock, { em: 1.9, tracking: -0.03 });
      }
      if (next.hint !== hint) {
        hint = next.hint;
        set.write(HINT, hint, { em: next.large ? 0.8 : 0.46, tracking: 0.01 });
      }
      if (next.alpha !== alpha || next.light !== light) {
        ({ alpha, light } = next);
        shown.write(d.vec2f(alpha, light));
      }
    },
  };
}

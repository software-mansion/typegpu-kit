import { passes } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuUniform } from 'typegpu';
import { BAR, cover, panes, type Screen, TRACK } from './panes.ts';

/** Ticks at the page's left edge, which measure how tall it is. */
export function createRuler(screen: TgpuUniform<typeof Screen>) {
  const { boxed, over } = panes(screen);
  return passes.drawing({
    ...over,
    label: 'ruler',
    at: (index) => {
      'use gpu';
      const s = screen.$.scale;
      return boxed(index, d.vec2f(0, BAR * s), d.vec2f(24 * s, screen.$.size.y));
    },
    pixelOf: ({ position }) => {
      'use gpu';
      // Ten ticks a screen, which run by as the page does, each fifth one longer
      const s = screen.$.scale;
      const screens = screen.$.at + 0.5 - position.y / screen.$.size.y;
      const tick = std.round(screens * 10);
      const long = std.step(std.abs(std.fract(tick / 5 + 0.5) - 0.5), 0.05);
      const gap = (std.abs(screens * 10 - tick) / 10) * (screen.$.size.y / s) - 0.8;
      const shown =
        cover(gap, 1 / s) *
        std.step(position.x / s, 8 + 9 * long) *
        (0.62 * std.smoothstep(1, 1.6, screens) * std.smoothstep(13.75, 13.4, screens));
      return d.vec4f(d.vec3f(1) * shown, shown);
    },
  });
}

/** The note that preferences are saved. */
export function createToast(screen: TgpuUniform<typeof Screen>) {
  const { boxed, over } = panes(screen);
  /** Middle of the note, which comes up from under the page. */
  const toastAt = () => {
    'use gpu';
    const s = screen.$.scale;
    return d.vec2f(
      (screen.$.size.x - TRACK * s) / 2,
      screen.$.size.y + (40 - 84 * screen.$.told) * s * screen.$.note.y,
    );
  };
  return passes.drawing({
    ...over,
    label: 'note',
    at: (index) => {
      'use gpu';
      const s = screen.$.scale;
      const half =
        d.vec2f(screen.$.note.x + 34, 40) * s * screen.$.note.y * std.step(1e-3, screen.$.told);
      const middle = toastAt();
      return boxed(index, middle - half, middle + half);
    },
    pixelOf: ({ position }) => {
      'use gpu';
      const s = screen.$.scale * screen.$.note.y;
      const reach = d.vec2f(screen.$.note.x, 22);
      const p = (position.xy - toastAt()) / s;
      const body = sdRoundedBox2d(p, reach, 22);
      const shadow = std.smoothstep(16, -6, sdRoundedBox2d(p - d.vec2f(0, 4), reach, 22)) * 0.3;
      const on = cover(body, 1 / s);
      const q = p - d.vec2f(24 - reach.x, 0);
      const disc = cover(std.length(q) - 11, 1 / s);
      // A tick: a short stroke down, and a long one up
      const a = d.vec2f((q.x + q.y) * Math.SQRT1_2, (q.y - q.x) * Math.SQRT1_2);
      const stroke = std.min(
        sdRoundedBox2d(a - d.vec2f(0.6, 2.4), d.vec2f(3.4, 1.1), 0.5),
        sdRoundedBox2d(a - d.vec2f(3.2, -1), d.vec2f(1.1, 4.6), 0.5),
      );
      let color = std.mix(d.vec3f(0.07, 0.09, 0.14), d.vec3f(0.3, 0.72, 0.42), disc);
      color = std.mix(color, d.vec3f(1), cover(stroke, 1 / s));
      return d.vec4f(color * on, std.max(on, shadow)) * std.saturate(screen.$.told * 2);
    },
  });
}

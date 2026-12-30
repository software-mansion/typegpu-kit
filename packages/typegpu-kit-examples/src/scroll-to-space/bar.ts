import { passes, text, type Font, type Frame, type Surface } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { createRuler, createToast } from './notes.ts';
import { BAR, cover, panes, Screen, TRACK } from './panes.ts';
import { readable, screensAt, TALL } from './page.ts';

const THUMB = 74;
const TALLEST = 800;
const WIDEST = 620;
const ADDRESS = 0;
const HEIGHT = 1;
const TOAST = 2;
/** Heights in metres that the ruler at the page's left edge names, from the fourth word on. */
const MARKS = [
  50, 200, 1000, 3000, 10_000, 20_000, 30_000, 50_000, 75_000, 100_000, 200_000, 400_000,
];
const NAMED = 3;
/** The share that the read-out grows by on the way up. */
const GROWN = 0.45;

/** Signed distance to the arrow of a cursor whose tip is at the origin, y down. */
const arrow = (p: d.v2f) => {
  'use gpu';
  const wedge = std.max(-p.x, (p.x - p.y) * Math.SQRT1_2, p.y * 0.924 + p.x * 0.383 - 16.4);
  const q = p - d.vec2f(6.6, 17);
  const tail = sdRoundedBox2d(
    d.vec2f(q.x * 0.924 - q.y * 0.383, q.x * 0.383 + q.y * 0.924),
    d.vec2f(1.9, 5.2),
    0.6,
  );
  return std.min(wedge, tail);
};

/** What the browser draws over its page: its address, a scroll bar that tells height, a cursor. */
export function createBar(root: TgpuRoot, font: Font, surface: Surface) {
  const screen = root.createUniform(Screen);
  const pass = passes.create(root, { color: surface, label: 'browser' });
  const { boxed, over } = panes(screen);

  const address = passes.drawing({
    ...over,
    label: 'address bar',
    at: (index) => {
      'use gpu';
      return boxed(index, d.vec2f(), d.vec2f(screen.$.size.x, (BAR + 12) * screen.$.scale));
    },
    pixelOf: ({ position }) => {
      'use gpu';
      const s = screen.$.scale;
      const p = position.xy / s;
      const width = screen.$.size.x / s;
      const bar = cover(p.y - BAR, 1 / s);
      const shade = std.smoothstep(BAR + 10, BAR, p.y) * 0.16;
      let color = d.vec3f(0.955, 0.94, 0.915);
      const field = sdRoundedBox2d(
        p - d.vec2f(width / 2, BAR / 2),
        d.vec2f(screen.$.halves.y, 12),
        12,
      );
      color = std.mix(color, d.vec3f(1), cover(field, 1 / s));
      const k = std.clamp(std.round((p.x - 20) / 19), 0, 2);
      const dot = std.length(p - d.vec2f(20 + k * 19, BAR / 2)) - 5.6;
      const paint = std.mix(
        std.mix(d.vec3f(0.93, 0.4, 0.33), d.vec3f(0.96, 0.75, 0.3), std.saturate(k)),
        d.vec3f(0.42, 0.75, 0.42),
        std.saturate(k - 1),
      );
      color = std.mix(color, paint, cover(dot, 1 / s));
      const alpha = std.max(bar, shade);
      return d.vec4f(color * bar, alpha);
    },
  });

  const scroll = passes.drawing({
    ...over,
    label: 'scroll bar',
    at: (index) => {
      'use gpu';
      const s = screen.$.scale;
      return boxed(index, d.vec2f(screen.$.size.x - 210 * s, BAR * s), d.vec2f(screen.$.size));
    },
    pixelOf: ({ position }) => {
      'use gpu';
      const s = screen.$.scale;
      const soft = 1 / s;
      const p = position.xy / s;
      const size = screen.$.size / s;
      const heat = screen.$.heat;
      const middle = d.vec2f(size.x - TRACK / 2, screen.$.thumb);
      // The groove that the thumb runs in
      const track = cover(size.x - TRACK - p.x, soft);
      const groove = 0.5 + 0.5 * std.smoothstep(0, 6, p.x - size.x + TRACK);
      let color = d.vec3f(0.93, 0.915, 0.89) * std.mix(0.93, 1, groove);
      let alpha = track * 0.92;
      color *= alpha;

      const q = p - middle;
      const half = d.vec2f(8, (THUMB / 2) * (1 + screen.$.stretch * 0.25));
      const thumb = sdRoundedBox2d(q, half, 8);
      const shadow =
        std.smoothstep(9, -2, sdRoundedBox2d(q - d.vec2f(0, 3), half, 8)) * 0.28 * track;
      color *= 1 - shadow;
      // Round like a pill, with ridges to hold it by
      const round = std.saturate(1 - (q.x * q.x) / 70);
      let paint = std.mix(d.vec3f(0.6, 0.12, 0.05), d.vec3f(0.98, 0.42, 0.24), std.sqrt(round));
      paint +=
        d.vec3f(0.35) *
        std.smoothstep(
          2.4,
          0.4,
          std.length(d.vec2f(q.x + 3.1, std.max(std.abs(q.y) - half.y + 11, 0))),
        );
      const ridge = std.min(std.abs(q.y), std.abs(std.abs(q.y) - 6));
      paint *= 1 - 0.35 * cover(ridge - 0.9, 1) * std.step(std.abs(q.x), 4.6);
      const front = std.saturate(0.5 + q.y / half.y);
      paint = std.mix(
        paint,
        std.mix(d.vec3f(1, 0.35, 0.05), d.vec3f(1, 0.96, 0.8), front),
        heat * (0.35 + 0.65 * front),
      );
      const on = cover(thumb, soft);
      color = std.mix(color, paint, on);
      alpha = std.max(alpha, on);

      // It burns too
      const up = -(q.y - half.y);
      const flicker =
        0.75 +
        0.25 *
          std.sin(p.y * 0.21 + screen.$.time * 31) *
          std.sin(p.y * 0.13 + screen.$.time * 23 + q.x);
      const tail =
        std.exp(-std.max(up, 0) / 90) *
        std.exp(-(q.x * q.x) / (90 + std.max(up, 0) * 0.6)) *
        std.smoothstep(-9, 6, up);
      const flame = std.saturate(tail * heat * flicker * 1.5) * (1 - on);
      color = color * (1 - flame) + d.vec3f(1, 0.42 + 0.4 * flame, 0.1 + 0.3 * flame) * flame;
      alpha = std.max(alpha, flame);

      // Past the edge of the air it leaves a trail of light below it
      const below = q.y + half.y;
      const trace =
        std.saturate(
          std.exp(-std.max(below, 0) / 150) *
            std.exp((q.x * q.x) / -46) *
            std.smoothstep(-9, 30, below),
        ) *
        (screen.$.beyond * (1 - on));
      color = std.mix(color, d.vec3f(0.42, 0.72, 1) + 0.5 * trace, trace);
      alpha = std.max(alpha, trace);

      // The read-out, whose corner points at the thumb
      const tag = p - d.vec2f(size.x - TRACK - 11 - screen.$.halves.x, middle.y);
      const tall = 15 * (1 + GROWN * screen.$.rise);
      const pill = sdRoundedBox2d(tag, d.vec2f(screen.$.halves.x, tall), tall);
      const beak = std.max(
        std.abs(tag.y) * 0.9 + tag.x - screen.$.halves.x - 6,
        screen.$.halves.x - 12 - tag.x,
      );
      const body = cover(std.min(pill, beak), soft);
      const under =
        std.smoothstep(
          12,
          -4,
          sdRoundedBox2d(tag - d.vec2f(0, 3), d.vec2f(screen.$.halves.x, tall), tall),
        ) *
        0.25 *
        (1 - body) *
        (1 - track);
      color = std.mix(
        color,
        std.mix(d.vec3f(0.07, 0.09, 0.14), d.vec3f(0.85, 0.25, 0.04), heat),
        body,
      );
      alpha = std.max(alpha, body);
      alpha = std.max(alpha, under);
      return d.vec4f(color, alpha);
    },
  });

  const cursor = passes.drawing({
    ...over,
    label: 'cursor',
    at: (index) => {
      'use gpu';
      const reach = d.vec2f(46 * screen.$.scale * std.step(1e-3, screen.$.shown));
      return boxed(index, screen.$.cursor - reach, screen.$.cursor + reach);
    },
    pixelOf: ({ position }) => {
      'use gpu';
      const size = screen.$.scale * 1.7 * (1 - 0.16 * screen.$.pressed);
      const p = (position.xy - screen.$.cursor) / size;
      const shape = arrow(p);
      const shadow = std.smoothstep(5, -2, arrow(p - d.vec2f(1, 2.5))) * 0.4;
      const rim = cover(shape - 1.3, 1 / size);
      const fill = cover(shape, 1 / size);
      const shown = screen.$.shown;
      return d.vec4f(
        (d.vec3f(1) * (rim - fill) + d.vec3f(0.06, 0.07, 0.1) * fill) * shown,
        std.max(rim, shadow * (1 - rim)) * shown,
      );
    },
  });

  const words = text.create(root, font, {
    capacity: NAMED + MARKS.length,
    length: 40,
    place: text.screen,
    label: 'browser words',
  });
  pass.add(createRuler(screen), address, scroll, createToast(screen), words.drawing, cursor);

  const marks = MARKS.map((metres) => ({
    name: readable(metres).replace('.0', ''),
    stop: screensAt(metres),
  }));

  const state = {
    size: d.vec2f(),
    scale: 1,
    pressed: 0,
    cursor: d.vec2f(),
    shown: 0,
    heat: 0,
    thumb: 0,
    rise: 0,
    beyond: 0,
    at: 0,
    told: 0,
    stretch: 0,
    time: 0,
    halves: d.vec2f(30, 100),
  };
  let written = ['', ''];
  let sized = 0;
  /** Where the page was when the ruler's words were last put. */
  let marked = -1;
  /** How far the read-out has grown, in twelfths. */
  let large = 0;

  const spanOf = () => {
    const height = surface.height / state.scale;
    return { top: BAR + 6 + THUMB / 2, bottom: height - 6 - THUMB / 2 };
  };

  return {
    state,
    /** Whether a point of the surface, 0 to 1, is on the scroll bar, with room for a finger. */
    grabs(x: number) {
      return x * surface.width > surface.width - (TRACK + 22) * state.scale;
    },
    /** Screens from the thumb of a page scrolled `at` to a finger at `y`, or 0 beside the thumb. */
    grip(y: number, at: number) {
      const { top, bottom } = spanOf();
      const away = (y * surface.height) / state.scale - (bottom + (top - bottom) * (at / TALL));
      return Math.abs(away) < THUMB / 2 + 4 ? (away / (top - bottom)) * TALL : 0;
    },
    /** The screens scrolled where the thumb is dragged to `y`, 0 to 1, held `grip` off its middle. */
    scrolled(y: number, grip: number) {
      const { top, bottom } = spanOf();
      const at = (y * surface.height) / state.scale;
      return Math.min(Math.max(((bottom - at) / (bottom - top)) * TALL - grip, 0), TALL);
    },
    /** Puts everything in its place for a page scrolled `at` screens. */
    update(at: number, place: string, height: string) {
      const { width } = surface;
      state.scale = Math.max(
        Math.min(surface.height / TALLEST, width / WIDEST),
        0.62 * surface.pixelRatio,
      );
      state.size = d.vec2f(width, surface.height);
      const { top, bottom } = spanOf();
      const across = width / state.scale;
      const y = bottom + (top - bottom) * (at / TALL);
      state.thumb = y;
      const points = state.scale / surface.pixelRatio;
      const fresh = sized !== width * 1e5 + surface.height;
      sized = width * 1e5 + surface.height;
      if (fresh || written[ADDRESS] !== place) {
        const set = words.write(ADDRESS, place, { em: 14 * points });
        state.halves.y = Math.max(set.width / points / 2 + 18, Math.min(150, across * 0.25));
      }
      const grown = Math.round(state.rise * 12) / 12;
      if (fresh || written[HEIGHT] !== height || grown !== large) {
        large = grown;
        const scale = 1 + GROWN * grown;
        const set = words.write(HEIGHT, height, { em: 17 * points * scale });
        state.halves.x = Math.max(set.width / points / 2 + 13 * scale, 28 * scale);
      }
      if (fresh) {
        words.write(TOAST, 'Preferences saved.', { em: 16 * points });
        marks.forEach(({ name }, k) => words.write(NAMED + k, name, { em: 13 * points }));
      }
      written = [place, height];
      if (fresh || marked !== at) {
        marked = at;
        const rows: Record<number, { position: d.v3f; color: d.v4f }> = {};
        marks.forEach(({ stop }, k) => {
          const line = (0.5 - stop + at) * surface.height;
          const shown = line > (BAR + 12) * state.scale && line < surface.height + 20 ? 0.8 : 0;
          rows[NAMED + k] = {
            position: d.vec3f(44 * state.scale, line, 0),
            color: d.vec4f(1, 1, 1, shown),
          };
        });
        words.labels.patch(rows);
      }
      words.labels.patch({
        [ADDRESS]: {
          position: [width / 2, (BAR / 2) * state.scale, 0],
          color: d.vec4f(0.25, 0.27, 0.33, 1),
        },
        [TOAST]: {
          position: [
            (across - TRACK + 26) * 0.5 * state.scale,
            surface.height + (40 - 84 * state.told) * state.scale,
            0,
          ],
          color: d.vec4f(1, 0.98, 0.94, Math.min(state.told * 2, 1)),
        },
        [HEIGHT]: {
          position: [(across - TRACK - 11 - state.halves.x) * state.scale, y * state.scale, 0],
          color: d.vec4f(1, 0.98, 0.94, 1),
        },
      });
      screen.write(state);
    },
    record(frame: Frame) {
      pass.record(frame, { clear: false });
    },
  };
}

import { passes, pipelines, text, type Font } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { clockOf, GOLD, hourOf } from './day.ts';
import type { createPlay } from './play.ts';
import type { View } from './view.ts';

const Controls = d.struct({
  size: d.vec2f,
  scale: d.f32,
  hour: d.f32,
  /** The square on the sitter's face: its middle, half its side, and how far it has locked. */
  focus: d.vec2f,
  half: d.f32,
  locked: d.f32,
  /** The little sun, and how much larger a finger makes it. */
  sun: d.vec2f,
  grown: d.f32,
  turn: d.f32,
  dial: d.vec4f,
  shutter: d.vec3f,
  /** Seconds that the shutter was held, how far it is pressed in, and what is left of the flash. */
  held: d.f32,
  finger: d.vec3f,
  pressed: d.f32,
  tray: d.vec2f,
  flash: d.f32,
  /** The ends of the rail. */
  high: d.f32,
  low: d.f32,
});

const YELLOW = d.vec3f(1, 0.82, 0.12);
const HOURS = [12, 13, 14, 15, 16, 17, 18, 19];
const CLOCK = HOURS.length;
const [DAWN_OF_GOLD, END_OF_GOLD] = [hourOf(GOLD.high), hourOf(GOLD.low)];

/** What the camera app draws over its viewfinder, in points. */
export function createControls(root: TgpuRoot, font: Font) {
  const uniform = root.createUniform(Controls);

  const drawing = passes.drawing({
    ...passes.fullScreen,
    label: 'controls',
    blend: pipelines.blend.over,
    pixelOf: ({ position }) => {
      'use gpu';
      const u = uniform.$;
      const p = position.xy / u.scale;
      const soft = 1 / u.scale;
      let ink = d.f32(0);
      let white = d.f32(0);
      let shade = 0.42 * std.smoothstep(u.size.y - 210, u.size.y - 20, p.y);

      // The focus square, with a tick in the middle of each side
      const f = std.abs(p - u.focus);
      const box = std.max(f.x, f.y) - u.half;
      const low = std.min(f.x, f.y);
      const tick = std.max(low - 0.9, std.abs(std.max(f.x, f.y) - u.half + 4) - 4);
      // No sides between its corners until it locks
      const open = std.step(std.mix(u.half * 0.55, 0, u.locked), low);
      const square = std.saturate(0.5 - (std.abs(box) - 0.95) / soft) * open;
      ink = std.max(ink, std.max(square, std.saturate(0.5 - tick / soft)));

      // The rail and the sun on it
      const s = p - u.sun;
      const r = std.length(s) / u.grown;
      const rail = std.max(std.abs(s.x) - 0.8, std.max(u.high - p.y, p.y - u.low));
      ink = std.max(ink, std.saturate(0.5 - rail / soft) * std.smoothstep(26, 27, r) * 0.85);
      const spoke = std.fract((std.atan2(s.y, s.x) + u.turn) / (Math.PI / 4)) - 0.5;
      const beam = std.max(std.abs(spoke) * (Math.PI / 4) * r - 1.25, std.abs(r - 17.5) - 3.2);
      const body = std.min(r - 9.5, beam);
      ink = std.max(ink, std.saturate(0.5 - (body * u.grown) / soft));
      shade = std.max(shade, 0.3 * std.smoothstep(30, 8, r));

      // The dial, whose ticks run under its pointer, gold where the light is
      const q = p - u.dial.xy;
      const at = u.hour + q.x / u.dial.w;
      const near = std.round(at * 6) / 6;
      const whole = std.step(std.abs(near - std.round(near)), 0.01);
      const tall = std.mix(6, 11, whole);
      const line = std.max(std.abs((at - near) * u.dial.w) - std.mix(0.6, 0.9, whole), std.abs(q.y - 14 + tall) - tall);
      const fade = std.smoothstep(u.dial.z, u.dial.z * 0.55, std.abs(q.x)) * std.step(11.99, near) * std.step(near, 19.01);
      const golden = std.step(DAWN_OF_GOLD - 0.04, near) * std.step(near, END_OF_GOLD + 0.04);
      const mark = std.saturate(0.5 - line / soft) * fade;
      ink = std.max(ink, mark * golden);
      white = std.max(white, mark * (1 - golden) * std.mix(0.62, 1, whole));
      const pointer = sdRoundedBox2d(q - d.vec2f(0, 3), d.vec2f(1.5, 14), 1.5);
      white *= std.saturate(0.5 + (pointer - 3) / soft);
      ink = std.max(ink * std.saturate(0.5 + (pointer - 3) / soft * std.step(std.abs(q.y), 30) + 10 * std.step(30, std.abs(q.y))), std.saturate(0.5 - pointer / soft));

      // The shutter
      const c = p - u.shutter.xy;
      const away = std.length(c);
      const ring = std.abs(away - u.shutter.z) - 2.2;
      const button = away - (u.shutter.z - 5.5) * (1 - 0.14 * u.pressed);
      const part = std.fract(std.atan2(c.x, c.y * -1) / (2 * Math.PI) + 1);
      const run = std.step(part, u.held / 3) * std.step(1e-3, u.held);
      const around = std.saturate(0.5 - ring / soft);
      white = std.max(white, std.max(around * (1 - run), std.saturate(0.5 - button / soft)));
      ink = std.max(ink, around * run);

      // The tray that prints drop into
      const tray = std.abs(sdRoundedBox2d(p - u.tray, d.vec2f(56, 65), 10)) - 0.7;
      white = std.max(white, std.saturate(0.5 - tray / soft) * 0.5);

      // The finger of the show
      const t = std.length(p - u.finger.xy);
      const touch = (std.smoothstep(25, 24, t) * 0.24 + std.saturate(1 - std.abs(t - 24) / 1.4) * 0.6) * u.finger.z;
      white = std.max(white, touch);

      const alpha = std.max(shade, std.max(ink, white));
      let color = std.mix(d.vec3f(1) * white, YELLOW * ink, std.step(white, ink));
      color = color * (1 - u.flash) + u.flash;
      return d.vec4f(color, alpha * (1 - u.flash) + u.flash);
    },
  });

  const words = text.create(root, font, {
    capacity: HOURS.length + 1,
    length: 16,
    place: text.screen,
    label: 'camera words',
  });

  const state = {
    focus: { x: 0, y: 0 },
    half: 80,
    locked: 0,
    grown: 1,
    pressed: 0,
    flash: 0,
    turn: 0,
  };
  let sized = 0;
  let stamp = '';
  let first = true;

  return {
    drawings: [drawing, words.drawing] as const,
    state,
    update(dt: number, view: View, play: ReturnType<typeof createPlay>, face: { x: number; y: number }, gold: boolean, points: number) {
      const near = (rate: number) => 1 - Math.exp(-dt * rate);
      const follow = first ? 1 : near(9);
      first = false;
      state.focus.x += (face.x - state.focus.x) * follow;
      state.focus.y += (face.y - state.focus.y) * follow;
      state.locked += ((gold ? 1 : 0) - state.locked) * near(16);
      state.half += ((gold ? 66 : 80) - state.half) * near(12);
      state.grown += ((play.dragging ? 1.45 : 1.15) - state.grown) * near(16);
      state.pressed += ((play.held > 0 ? 1 : 0) - state.pressed) * near(30);
      state.flash *= Math.exp(-dt * 11);
      state.turn += dt * 0.35;
      const { rail, dial, shutter, tray, size, scale } = view;
      const hour = hourOf(play.angle);
      const sun = { x: rail.x, y: rail.yOf(play.angle) };
      uniform.write({
        size: d.vec2f(size.x, size.y),
        scale,
        hour,
        focus: d.vec2f(state.focus.x, state.focus.y),
        half: state.half * (size.x < 600 ? 0.8 : 1),
        locked: state.locked,
        sun: d.vec2f(sun.x, sun.y),
        grown: state.grown,
        turn: state.turn,
        dial: d.vec4f(dial.x, dial.y, dial.half, dial.hour),
        shutter: d.vec3f(shutter.x, shutter.y, shutter.r),
        held: play.held,
        finger: d.vec3f(play.finger.x, play.finger.y, play.finger.shown),
        pressed: state.pressed,
        tray: d.vec2f(tray.x, tray.y),
        flash: state.flash < 0.004 ? 0 : state.flash,
        high: rail.yOf(90),
        low: rail.yOf(-13),
      });
      const fresh = sized !== size.x * scale + scale * 1e4;
      sized = size.x * scale + scale * 1e4;
      if (fresh) HOURS.forEach((h, k) => words.write(k, String(h), { em: 12.5 * points }));
      const now = clockOf(play.angle);
      if (fresh || now !== stamp) {
        stamp = now;
        words.write(CLOCK, now, { em: 23 * points, tracking: -0.01 });
      }
      const labels: Record<number, { position: d.v3f; color: d.v4f }> = {};
      HOURS.forEach((h, k) => {
        const x = (h - hour) * dial.hour;
        const shown = Math.min(Math.max((dial.half - Math.abs(x)) / (dial.half * 0.45), 0), 1);
        labels[k] = {
          position: d.vec3f((dial.x + x) * scale, (dial.y + 26) * scale, 0),
          // The pointer's own hour is told above it
          color: d.vec4f(1, 1, 1, shown * 0.8),
        };
      });
      labels[CLOCK] = {
        position: d.vec3f(dial.x * scale, (dial.y - 30) * scale, 0),
        color: gold ? d.vec4f(1, 0.66, 0.02, 1) : d.vec4f(1, 1, 1, 1),
      };
      words.labels.patch(labels);
    },
  };
}

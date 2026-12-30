import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { box, TO_LAMP, WINDOW_CORNER, type Light } from './light.ts';
import type { Layout } from './layout.ts';

/** What the player's controls show. */
export const Controls = d.struct({
  /** Card: half width, top and bottom. */
  card: d.vec3f,
  scrubber: d.f32,
  buttons: d.f32,
  /** Share of the video played and loaded. */
  played: d.f32,
  loaded: d.f32,
  /** 1 while it plays: the button shows pause. */
  playing: d.f32,
  /** Sound level from 0 to 1. */
  volume: d.f32,
  /** How far the large play button has gone in and faded, from 0 to 1. */
  gone: d.f32,
  /** Which control the pointer is on, -1 for none, and how far down it is pressed. */
  over: d.f32,
  pressed: d.f32,
  /** How swollen the knob is while it is held. */
  knob: d.f32,
  /** Where the large button hangs. */
  big: d.vec3f,
});

/** The row of buttons, left to right: x from the window's left or, if negative, its right edge. */
export const BUTTONS = {
  play: { index: 0, x: 0.1 },
  next: { index: 1, x: 0.29 },
  volume: { index: 2, x: 0.48 },
  captions: { index: 3, x: -0.3 },
  full: { index: 4, x: -0.1 },
  nerds: { index: 5, x: -0.5 },
} as const;
/** Height of the knob's face over the card: under velvet that lies there, and over the cords. */
export const KNOB = 0.028;
/** Radius of a button's target, and of the large one. */
export const TARGET = 0.095;
export const BIG = 0.17;
/** Where the volume slider starts and how long it is, from the window's left. */
export const VOLUME = { from: 0.6, length: 0.26 };

const Sheet = d.struct({ position: d.vec4f, world: d.vec3f });

const segment = (p: d.v2f, a: d.v2f, b: d.v2f) => {
  'use gpu';
  const along = b - a;
  return std.length(p - a - along * std.saturate(std.dot(p - a, along) / std.dot(along, along)));
};

/** A triangle pointing right, `r` from its middle to its corners. */
const wedge = (p: d.v2f, r: number) => {
  'use gpu';
  const q = d.vec2f(p.x, std.abs(p.y));
  return std.max(-q.x - r * 0.5, q.x * 0.5 + q.y * 0.866 - r * 0.5);
};

/** Coverage of a shape at signed distance `far` for pixels `px` wide. */
const ink = (far: number, px: number) => {
  'use gpu';
  return std.saturate(0.5 - far / px);
};

/** Light of the lamp on the sheet, as a pool that dims towards the corners. */
const falls = (p: d.v2f, shade: number) => {
  'use gpu';
  const pool = std.exp(-std.dot(p - d.vec2f(-0.5, 0.5), p - d.vec2f(-0.5, 0.5)) * 0.045);
  return std.mix(0.62, 1.08, pool) * std.mix(1, shade, 0.62);
};

/** The page, the player's card with its window cut out, and the controls under it. */
export function createPlayer(root: TgpuRoot, light: Light) {
  const controls = root.createUniform(Controls);
  const { mood } = light;

  /** Distance to icon `index` drawn round the origin, about 0.09 tall. */
  const icon = (p: d.v2f, index: number) => {
    'use gpu';
    if (index === BUTTONS.play.index) {
      const bars = box(d.vec2f(std.abs(p.x) - 0.021, p.y), d.vec2f(0.0125, 0.042), 0.006);
      const triangle = wedge(p + d.vec2f(0.006, 0), 0.052) - 0.004;
      return std.mix(triangle, bars, controls.$.playing);
    }
    if (index === BUTTONS.next.index) {
      const triangle = wedge(p + d.vec2f(0.012, 0), 0.042) - 0.003;
      return std.min(triangle, box(p - d.vec2f(0.032, 0), d.vec2f(0.007, 0.036), 0.004));
    }
    if (index === BUTTONS.volume.index) {
      const back = box(p + d.vec2f(0.032, 0), d.vec2f(0.012, 0.016), 0.003);
      const cone = std.max(
        std.max(-p.x - 0.036, p.x - 0.002),
        std.abs(p.y) - 0.026 - (p.x + 0.02) * 0.9,
      );
      const angle = std.abs(std.atan2(p.y, p.x));
      const near = std.max(std.abs(std.length(p) - 0.022) - 0.0048, (angle - 0.8) * 0.02);
      const far = std.max(std.abs(std.length(p) - 0.042) - 0.0048, (angle - 0.85) * 0.04);
      const waves = std.min(
        near + std.select(d.f32(1), d.f32(0), controls.$.volume > 0.02),
        far + std.select(d.f32(1), d.f32(0), controls.$.volume > 0.5),
      );
      return std.min(back, cone, waves);
    }
    if (index === BUTTONS.captions.index) {
      const frame = std.abs(box(p, d.vec2f(0.052, 0.036), 0.012)) - 0.0048;
      const lines = std.min(
        segment(p, d.vec2f(-0.028, 0.006), d.vec2f(0.004, 0.006)),
        segment(p, d.vec2f(0.018, 0.006), d.vec2f(0.028, 0.006)),
        segment(p, d.vec2f(-0.028, -0.013), d.vec2f(-0.014, -0.013)),
        segment(p, d.vec2f(0, -0.013), d.vec2f(0.028, -0.013)),
      );
      return std.min(frame, lines - 0.0042);
    }
    if (index === BUTTONS.nerds.index) {
      const r = std.length(p);
      const teeth = std.smoothstep(-0.35, 0.35, std.cos(std.atan2(p.y, p.x) * 8)) * 0.009;
      return std.max(r - 0.034 - teeth, 0.0155 - r);
    }
    const q = std.abs(p);
    const corner = std.abs(box(q, d.vec2f(0.045, 0.036), 0.004)) - 0.0052;
    return std.max(corner, std.max(0.018 - q.x, 0.012 - q.y));
  };

  const buttonAt = (index: number) => {
    'use gpu';
    const left = -mood.$.window.x;
    let x = left + BUTTONS.play.x;
    if (index === BUTTONS.next.index) x = left + BUTTONS.next.x;
    if (index === BUTTONS.volume.index) x = left + BUTTONS.volume.x;
    if (index === BUTTONS.captions.index) x = -left + BUTTONS.captions.x;
    if (index === BUTTONS.full.index) x = -left + BUTTONS.full.x;
    if (index === BUTTONS.nerds.index) x = -left + BUTTONS.nerds.x;
    return d.vec2f(x, controls.$.buttons);
  };

  const sheet = passes.drawing({
    label: 'player',
    draw: (pass) => pass.draw(6),
    Vertex: Sheet,
    at: (vertex) => {
      'use gpu';
      const x = std.select(d.f32(-1), d.f32(1), vertex === 1 || vertex === 2 || vertex === 4);
      const y = std.select(d.f32(-1), d.f32(1), vertex === 2 || vertex === 4 || vertex === 5);
      const world = d.vec3f(x * 9, y * 9, 0);
      return Sheet({ position: cameras.toClip(world), world });
    },
    alphaToCoverage: true,
    pixelOf: ({ world }) => {
      'use gpu';
      const p = world.xy;
      const px = std.fwidth(p.x);
      const at = controls.$;
      const house = mood.$.house;
      const middle = (at.card.y + at.card.z) * 0.5;
      const half = d.vec2f(at.card.x, (at.card.y - at.card.z) * 0.5);
      const card = box(p - d.vec2f(0, middle), half, 0.085);
      const hole = box(p, mood.$.window, WINDOW_CORNER);

      if (hole < -px * 2) return d.vec4f();

      // Turned from pixel to pixel, nine taps make one wide soft edge
      randf.seed2(p);
      const turn = randf.sample() * Math.PI;
      const above = d.vec3f(p, 0.004);
      const wide = light.pastVelvet(above, d.vec3f(0, 0, 1), 10, turn);
      const close = light.pastVelvet(above, d.vec3f(0, 0, 1), 6, turn + 0.8);
      const past = (wide + close) * 0.5;
      const lit = falls(p, past);
      // Down through amber, as a dimmed lamp goes
      const dusk = std.mix(d.vec3f(0.95, 0.5, 0.32), d.vec3f(1), house * house);
      let page = std.mix(
        d.vec3f(0.013, 0.007, 0.018),
        d.vec3f(0.79, 0.665, 0.53) * dusk,
        house * house,
      );
      // The card's shadow on the page, thrown away from the lamp
      const away = p - d.vec2f(0.05, middle - 0.075);
      const drop = 1 - std.smoothstep(-0.16, 0.2, box(away, half, 0.1));
      page *= 1 - drop * 0.42;
      // The glow of the show on the page
      const spill = std.exp(-std.max(card, 0) * 2.4) * mood.$.stage * (1 - house);
      page += d.vec3f(0.036, 0.012, 0.012) * spill;

      let face = std.mix(d.vec3f(0.034, 0.018, 0.036), d.vec3f(0.93, 0.89, 0.83) * dusk, house);
      const edge = std.smoothstep(-0.012, 0, card);
      face += std.mix(0.05, 0.06, house) * edge * std.saturate((p.y - middle) / half.y + 0.4);
      // A dark lip round the window, lighter on the side that faces the lamp
      const lip = 1 - std.smoothstep(0.004, 0.02, hole);
      const bevel = std.saturate(
        0.5 - (p.y / mood.$.window.y) * 0.5 + (p.x / mood.$.window.x) * 0.2,
      );
      face = std.mix(face, face * std.mix(0.3, 0.85, bevel), lip);

      // Light the footlights throw out over the controls
      const near = std.exp(-std.abs(mood.$.window.y + p.y) * 5);
      face += d.vec3f(0.35, 0.15, 0.045) * (near * mood.$.foot * (1 - house) * 0.55);

      const dark = std.mix(d.vec3f(0.86, 0.79, 0.72), d.vec3f(0.055, 0.03, 0.045), house);
      const red = std.mix(d.vec3f(0.82, 0.035, 0.05), d.vec3f(0.62, 0.012, 0.03), house);

      // The scrubber: what is played, what is loaded, and the knob the curtain is tied to
      const start = -mood.$.window.x + 0.035;
      const long = mood.$.window.x * 2 - 0.07;
      const line = p - d.vec2f(0, at.scrubber);
      const rail = box(line, d.vec2f(long * 0.5, 0.0095), 0.0095);
      const done = std.step(p.x, start + long * at.played);
      const ready = std.step(p.x, start + long * at.loaded);
      const track = std.mix(std.mix(face, dark, 0.17 + 0.16 * ready), red, done);
      face = std.mix(face, track, ink(rail, px));

      for (let k = 0; k < 6; k++) {
        const index = d.f32(k);
        const on = std.select(d.f32(0), d.f32(1), at.over === index);
        const q = p - buttonAt(k);
        if (std.dot(q, q) > 0.03) continue;
        face = std.mix(face, dark, ink(std.length(q) - 0.088, px) * on * 0.1);
        const size = 1 + on * (0.08 - at.pressed * 0.2);
        face = std.mix(face, dark, ink(icon(q / size, k) * size, px));
      }
      const level = p - d.vec2f(-mood.$.window.x + VOLUME.from, at.buttons);
      const groove = box(
        level - d.vec2f(VOLUME.length * 0.5, 0),
        d.vec2f(VOLUME.length * 0.5, 0.0065),
        0.0065,
      );
      const loud = std.step(level.x, VOLUME.length * at.volume);
      face = std.mix(face, std.mix(face, dark, std.mix(0.22, 1, loud)), ink(groove, px));
      face = std.mix(
        face,
        dark,
        ink(std.length(level - d.vec2f(VOLUME.length * at.volume, 0)) - 0.02, px),
      );

      // The knob's shadow on the card
      const knob = d.vec2f(start + long * at.played, at.scrubber);
      const cast = std.length(p - knob - d.vec2f(0.012, -0.018)) - 0.045 * at.knob;
      face *= 1 - 0.45 * (1 - std.smoothstep(-0.02, 0.022, cast));

      const color = std.mix(page, face, ink(card, px)) * lit;
      return d.vec4f(color, 1 - ink(hole, px));
    },
  });

  const Bead = d.struct({ position: d.vec4f, local: d.vec2f, kind: d.f32 });
  /** The gilt knob on the scrubber, and the large play button that hangs before the velvet. */
  const beads = passes.drawing({
    label: 'knob and play button',
    draw: (pass) => pass.draw(6, 2),
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
    Vertex: Bead,
    at: (vertex, instance) => {
      'use gpu';
      const x = std.select(d.f32(-1), d.f32(1), vertex === 1 || vertex === 2 || vertex === 4);
      const y = std.select(d.f32(-1), d.f32(1), vertex === 2 || vertex === 4 || vertex === 5);
      const at = controls.$;
      const start = -mood.$.window.x + 0.035;
      const long = mood.$.window.x * 2 - 0.07;
      const big = instance === 1;
      const size = std.select(0.05 * at.knob, BIG * 1.15 * (1 - at.gone * 0.35), big);
      const middle = std.select(d.vec3f(start + long * at.played, at.scrubber, KNOB), at.big, big);
      const shown = std.select(d.f32(1), std.step(at.gone, 0.99), big);
      const world = middle + d.vec3f(x, y, 0) * (size * shown);
      // Velvet that falls over the controls hides the knob, and nothing hides the button
      const clip = cameras.toClip(world);
      return Bead({
        position: d.vec4f(clip.xy, std.select(clip.z, d.f32(0), big), clip.w),
        local: d.vec2f(x, y) * std.select(d.f32(1), d.f32(1.15), big),
        kind: d.f32(instance),
      });
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    },
    pixelOf: ({ local, kind }) => {
      'use gpu';
      const px = std.fwidth(local.x);
      const r = std.length(local);
      const lamp = light.lamp() + light.footColor * (mood.$.foot * 0.25);
      const lift = std.sqrt(std.max(1 - r * r, 0));
      const n = d.vec3f(local, lift);
      const toLamp = std.saturate(std.dot(n, TO_LAMP));
      const spark = std.pow(
        std.saturate(std.dot(n, std.normalize(TO_LAMP + d.vec3f(0, 0, 1)))),
        30,
      );
      if (kind < 0.5) {
        const ring = std.smoothstep(0.56, 0.62, r);
        const jewel = d.vec3f(0.55, 0.012, 0.03) * (0.25 + toLamp) * lamp;
        const gilt = d.vec3f(0.95, 0.52, 0.13) * (0.22 + toLamp * 0.85) * lamp;
        const cover = ink(r - 1, px);
        return d.vec4f((std.mix(jewel, gilt, ring) + spark * 0.6 * lamp) * cover, cover);
      }
      const face = std.mix(d.vec3f(0.55, 0.47, 0.42), d.vec3f(0.97, 0.93, 0.87), mood.$.house);
      const rim = std.smoothstep(0.86, 1, r) * (local.y * -0.5 + 0.5) * 0.35;
      const mark = ink(wedge(local + d.vec2f(-0.04, 0), 0.4) - 0.05, px);
      const color = std.mix(face * (1 - rim), d.vec3f(0.62, 0.012, 0.03), mark);
      const cover = ink(r - 1, px) * (1 - controls.$.gone);
      return d.vec4f(color * cover, cover);
    },
  });

  return {
    controls,
    sheet,
    beads,
    fit(layout: Layout) {
      controls.patch({
        card: d.vec3f(layout.card.x, layout.card.top, layout.card.bottom),
        scrubber: layout.scrubber,
        buttons: layout.buttons,
        big: d.vec3f(0, 0.16, 0.16),
      });
    },
  };
}

/** Where the scrubber's knob is with `played` of the video behind it. */
export const knobAt = (layout: Layout, played: number) =>
  -layout.window[0] + 0.035 + (layout.window[0] * 2 - 0.07) * played;

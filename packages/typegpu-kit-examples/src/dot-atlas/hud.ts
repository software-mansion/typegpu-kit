// The map's own furniture, drawn over the worlds: where you are, the scale, the zoom buttons, and
// the pin, which stays one size and is handed down from each world to the dot it stands on. They
// are part of the map rather than of the page, so they are not in a `ui.ts`

import { passes, pipelines, quads, text, type Baked, type Surface } from '@typegpu/kit';
import { opUnion, sdBox2d, sdDisk, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';

/** Points on a surface whose shorter side is this long. Everything here scales with it. */
const DESIGN = 500;
/** Shorter side, in points, of a card too small to press buttons on, where all of it shrinks. */
const CARD = 340;
const SCALE = { least: 0.86, most: 2.1 };

const MARGIN = 22;
const RADIUS = 13;
const BORDER = 2;
/** The plates by row: the address at the top left, the scale at the bottom left, the buttons. */
const [ADDRESS, RULER, BUTTONS] = [0, 1, 2];
const ADDRESS_SIZE = { height: 60, left: 48, right: 20, least: 200 };
const RULER_SIZE = { height: 72, side: 18 };
/** The scale bar's length in points before and after it takes the next unit. */
const BAR = { from: 74, to: 148, y: -21, tick: 8 };
const BUTTON = 44;
/** Points round the buttons that still press them. */
const SLOP = 7;
/** Half length and half width of the strokes of + and −. */
const STROKE = d.vec2f(7.5, 1.4);

/** The pin: its head's radius and height over the tip, and the hole in it, in points. */
const PIN = { head: 15, height: 38, hole: 5.6, outline: 2.6 };
const PIN_SIZE = d.vec2f(48, 68);
/** Points from the pin's tip to the surface's top edge that it takes up. */
const PIN_ROOM = 62;

const [TITLE, PLACE, UNIT] = [0, 1, 2];
const EM = [20, 15, 28];
const LENGTH = 40;

const Hud = d.struct({
  /** Widths and heights of the plates in points, before scaling. */
  plates: d.arrayOf(d.vec4f, 3),
  /** The pin's tip, from the surface's middle in points, y up. */
  pin: d.vec2f,
  /** How high the pin is over the ground in points, and how squashed. */
  lift: d.f32,
  squash: d.f32,
  /** Radius of its shadow on the ground, in points. */
  shadow: d.f32,
  bar: d.f32,
  scale: d.f32,
  /** How much larger each plate is as its words change. */
  pops: d.vec3f,
  /** Encoded colours. */
  dark: d.vec3f,
  light: d.vec3f,
  accent: d.vec3f,
});

export interface HudColors {
  readonly dark: d.v3f;
  readonly light: d.v3f;
  readonly accent: d.v3f;
}

const over = (under: d.v4f, color: d.v3f, cover: number) => {
  'use gpu';
  return d.vec4f(color, 1) * cover + under * (1 - cover);
};

/** Distance to a map pin with its tip at 0: a disk drawn out to a point. */
const sdPin = (p: d.v2f) => {
  'use gpu';
  const q = d.vec2f(std.abs(p.x), PIN.height - p.y);
  // The sides leave the disk where they touch it on their way to the tip
  const sine = PIN.head / PIN.height;
  const cosine = Math.sqrt(1 - sine * sine);
  const along = q.y * cosine - q.x * sine;
  if (along < 0) {
    return std.length(q) - PIN.head;
  }
  if (along > PIN.height * cosine) {
    return std.length(q - d.vec2f(0, PIN.height));
  }
  return q.x * cosine + q.y * sine - PIN.head;
};

export function createHud(
  root: TgpuRoot,
  surface: Surface,
  options: {
    font: Baked;
    colors: HudColors;
  },
) {
  const { colors } = options;
  const state = {
    plates: [
      d.vec4f(ADDRESS_SIZE.least, ADDRESS_SIZE.height, 0, 0),
      d.vec4f(BAR.to + 2 * RULER_SIZE.side, RULER_SIZE.height, 0, 0),
      d.vec4f(BUTTON, BUTTON * 2, 0, 0),
    ],
    pin: d.vec2f(),
    lift: 0,
    squash: 0,
    shadow: 0,
    bar: BAR.from,
    scale: 1,
    pops: d.vec3f(),
    ...colors,
  };
  const hud = root.createUniform(Hud, state);
  const font = text.font(root, options.font);

  const scaleOf = (row: number) => {
    'use gpu';
    return hud.$.scale * (1 + hud.$.pops[row]);
  };

  const plateOf = (row: number) => {
    'use gpu';
    const scale = scaleOf(row);
    let corner = d.vec2f(0, 0);
    if (row === RULER) {
      corner = d.vec2f(0, 1);
    }
    if (row === BUTTONS) {
      corner = d.vec2f(1, 1);
    }
    const quad = quads.anchored(corner, hud.$.plates[row].xy * scale);
    return quads.moved(quad, (1 - corner * 2) * d.vec2f(1, -1) * MARGIN * hud.$.scale);
  };

  const plates = passes.drawing({
    label: 'plates',
    ...quads.each({ capacity: 3 }, (row) => {
      'use gpu';
      return quads.fringed(plateOf(row));
    }),
    blend: pipelines.blend.over,
    only: 'color',
    pixelOf: ({ local, row }) => {
      'use gpu';
      const scale = scaleOf(row);
      const p = local / scale;
      const half = hud.$.plates[row].xy / 2;
      const edge = sdRoundedBox2d(p, half, RADIUS) * scale;
      let mark = d.f32(1e3);
      let accent = d.f32(1e3);
      if (row === ADDRESS) {
        const at = p + d.vec2f(half.x - 24, 12);
        accent = sdPin(at * 1.75) / 1.75;
      } else if (row === RULER) {
        const at = p - d.vec2f(hud.$.bar / 2 + RULER_SIZE.side - half.x, BAR.y);
        const base = sdBox2d(at, d.vec2f(hud.$.bar / 2, 1.25));
        const ends = d.vec2f(std.abs(at.x) - hud.$.bar / 2 + 1.25, at.y - BAR.tick / 2);
        mark = opUnion(base, sdBox2d(ends, d.vec2f(1.25, BAR.tick / 2 + 1.25)));
      } else {
        const at = d.vec2f(p.x, std.abs(p.y) - BUTTON / 2);
        mark = sdBox2d(at, STROKE);
        if (p.y > 0) {
          mark = opUnion(mark, sdBox2d(at, STROKE.yx));
        }
        mark = opUnion(mark, sdBox2d(p, d.vec2f(BUTTON / 2, BORDER / 2)));
      }
      let color = d.vec4f(hud.$.light, 1);
      color = over(color, hud.$.dark, quads.stroke(edge, BORDER * scale));
      color = over(color, hud.$.dark, quads.fill(mark * scale));
      color = over(color, hud.$.accent, quads.fill(accent * scale));
      return color * quads.fill(edge);
    },
  });

  const pin = passes.drawing({
    label: 'pin',
    ...quads.each({ capacity: 1 }, () => {
      'use gpu';
      const scale = hud.$.scale;
      const quad = quads.anchored(d.vec2f(0.5), PIN_SIZE * scale);
      // Room for the pin to rise in, on both sides of its middle
      quad.reach = d.vec2f(0, hud.$.lift * scale);
      return quads.moved(quad, hud.$.pin + d.vec2f(0, PIN_SIZE.y / 2 - 10) * scale);
    }),
    blend: pipelines.blend.over,
    only: 'color',
    pixelOf: ({ local }) => {
      'use gpu';
      const scale = hud.$.scale;
      const p = local / scale + d.vec2f(0, PIN_SIZE.y / 2 - 10);
      // Its shadow stays on the ground, smaller the higher the pin
      const shadow = std.length(p * d.vec2f(1, 2.4)) - hud.$.shadow / (1 + hud.$.lift * 0.05);
      const squash = 1 - hud.$.squash;
      const body = (p - d.vec2f(0, hud.$.lift)) / d.vec2f(1 / squash, squash);
      const shape = sdPin(body);
      let color = d.vec4f();
      color = over(color, hud.$.dark, quads.fill(shadow * scale));
      color = over(color, hud.$.light, quads.fill((shape - PIN.outline - 1.6) * scale));
      color = over(color, hud.$.dark, quads.fill((shape - PIN.outline) * scale));
      color = over(color, hud.$.accent, quads.fill(shape * scale));
      const hole = sdDisk(body - d.vec2f(0, PIN.height), PIN.hole);
      return over(color, hud.$.light, quads.fill(hole * scale));
    },
  });

  const labels = text.create(root, font, {
    capacity: 3,
    length: LENGTH,
    label: 'labels',
    place: (position, offset, glyph) => {
      'use gpu';
      const row = std.select(d.u32(ADDRESS), d.u32(RULER), glyph.label === UNIT);
      return quads.toClip(
        plateOf(row),
        (position.xy - hud.$.plates[row].xy / 2 + offset) * scaleOf(row),
      );
    },
  });
  const ink = d.vec4f(colors.dark, 1);
  labels.labels.patch({
    [TITLE]: { position: d.vec3f(ADDRESS_SIZE.left, 34.5, 0), color: ink },
    [PLACE]: { position: d.vec3f(ADDRESS_SIZE.left, 14.5, 0), color: ink },
    [UNIT]: { position: d.vec3f(RULER_SIZE.side, 36, 0), color: ink },
  });

  const written = ['', '', ''];
  const widths = [0, 0, 0];
  const say = (label: number, words: string) => {
    if (written[label] === words) return;
    written[label] = words;
    const style = {
      em: EM[label],
      align: 'left',
      baseline: 'alphabetic',
      tracking: -0.01,
    } as const;
    widths[label] = labels.write(label, words, style).width;
  };

  return {
    drawings: [pin, plates, labels.drawing],

    /** Which zoom button is at a point of the surface from 0 to 1: 1 in, -1 out, 0 none. */
    buttonAt(x: number, y: number) {
      const points = state.scale * surface.pixelRatio;
      const right = ((1 - x) * surface.width) / points - MARGIN;
      const bottom = ((1 - y) * surface.height) / points - MARGIN;
      if (right < -SLOP || right > BUTTON + SLOP) return 0;
      if (bottom < -SLOP || bottom > 2 * BUTTON + SLOP) return 0;
      return bottom > BUTTON ? 1 : -1;
    },

    write(next: {
      readonly title: string;
      readonly place: string;
      readonly unit: string;
      /** How far the scale bar has grown towards the next unit, from 0 to 1. */
      readonly growth: number;
      /** How much larger the address and the scale are for now, as shares of their size. */
      readonly pops: readonly [address: number, scale: number];
      /** The pin's tip on the surface, from its middle, in pixels with y up. */
      readonly pin: readonly [x: number, y: number];
      readonly lift: number;
      readonly squash: number;
      readonly shadow: number;
    }) {
      const short = Math.min(surface.width, surface.height) / surface.pixelRatio;
      const least = Math.min(SCALE.least, short / CARD);
      state.scale = Math.min(Math.max(short / DESIGN, least), SCALE.most);
      say(TITLE, next.title);
      say(PLACE, next.place);
      say(UNIT, next.unit);
      const wide = Math.max(widths[TITLE], widths[PLACE]) + ADDRESS_SIZE.left + ADDRESS_SIZE.right;
      state.plates[ADDRESS].x = Math.max(wide, ADDRESS_SIZE.least);
      state.bar = BAR.from * (BAR.to / BAR.from) ** next.growth;
      state.pin = d.vec2f(next.pin[0] / surface.pixelRatio, next.pin[1] / surface.pixelRatio);
      // It hops no higher than the surface's top
      const room = surface.height / surface.pixelRatio / 2 - state.pin.y;
      state.pops[ADDRESS] = next.pops[0];
      state.pops[RULER] = next.pops[1];
      state.lift = Math.min(next.lift, Math.max(room / state.scale - PIN_ROOM, 0));
      state.squash = next.squash;
      state.shadow = next.shadow;
      hud.write(state);
    },
  };
}

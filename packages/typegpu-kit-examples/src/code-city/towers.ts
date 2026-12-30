// The buildings, a box to a token with its letters on the roof and over its windows, and what runs
// between them on the same boxes: cars, a train and its viaduct

import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { AVENUE, LINE, STOREY, type Building } from './city.ts';
import { glyphOf, PEN, type Face } from './glyphs.ts';
import { KINDS } from './lexer.ts';
import { INK, type Palette } from './palette.ts';
import { SHADE, type Air, type World } from './world.ts';

/** Kinds of box after the lexer's eight kinds of token. */
export const BOX = { car: 8, train: 9, stone: 10 };

/** A box standing on the ground or, for a bridge, above it. */
export const Box = d.struct({
  low: d.vec3f,
  kind: d.u32,
  high: d.vec3f,
  /** Where its letters start among all letters. */
  text: d.u32,
  /** How far it moves aside for the avenue, or its speed along its way. */
  aside: d.f32,
  /** The characters of its token, a bit each, for the matcher to prefer. */
  letters: d.vec3u,
});

/** What a pixel of the picture shows besides its colour, packed in a `u32`. */
export const SHOWS = {
  glyph: 13,
  shadow: 1 << 21,
  solid: 1 << 22,
  letter: 1 << 23,
  beast: 1 << 24,
};

/** A pixel of the picture: its colour, its ink in `w`, and what it shows. */
export const Shaded = d.struct({ color: d.vec4f, shows: d.u32 });

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** Where on its face, from the west or north and from the ground, and that face's size. */
  face: d.vec4f,
  side: d.u32,
  box: d.u32,
});

/** Sides of a box, in the order its vertices go. */
const SIDE = { top: 0, south: 1, north: 2, east: 3, west: 4 };
const VERTICES = 30;
/** How many times its height the city stands while it is seen whole, `whole` 1, and in between. */
export const standing = (whole: number) => {
  'use gpu';
  return 1 + 0.75 * whole;
};

/** World units of the avenue's cars and the train's cars, and the gaps between those. */
const CAR = { wide: 0.9, high: 0.75, long: 1.9 };
const TRAIN = { cars: 6, long: 7.4, gap: 0.5, high: 1.9, wide: 1.5, run: 135 };
/** Height of the viaduct's deck, and the world units between its piers. */
const DECK = 9.5;
/** Where it starts and ends, in columns. */
const VIADUCT = [-12, 74] as const;

type BoxInput = d.InferInput<typeof Box>;

/** The boxes of traffic: cars both ways along the avenue, and a train over it at line `bridge`. */
function traffic(lines: number, bridge: number): BoxInput[] {
  const boxes: BoxInput[] = [];
  const add = (kind: number, low: d.v3f, high: d.v3f, aside = 0) =>
    boxes.push({ low, high, kind, aside, text: 0, letters: d.vec3u() });

  const CARS = 26;
  for (let i = 0; i < CARS; i++) {
    const north = i % 2 === 0;
    const x = AVENUE.x + (north ? 1.7 : -1.7);
    const z = ((i * 0.618) % 1) * lines * LINE;
    const speed = (north ? -1 : 1) * (4.5 + (i % 5) * 0.9);
    add(
      BOX.car,
      d.vec3f(x - CAR.wide / 2, 0.12, z),
      d.vec3f(x + CAR.wide / 2, CAR.high, z + CAR.long),
      speed,
    );
  }

  const middle = (bridge + 0.5) * LINE;
  for (let i = 0; i < TRAIN.cars; i++) {
    const x = i * (TRAIN.long + TRAIN.gap);
    add(
      BOX.train,
      d.vec3f(x, DECK + 0.35, middle - TRAIN.wide / 2),
      d.vec3f(x + TRAIN.long, DECK + 0.35 + TRAIN.high, middle + TRAIN.wide / 2),
      19,
    );
  }
  // The deck, and a hall at each end that swallows the train
  const [west, east] = VIADUCT;
  add(BOX.stone, d.vec3f(west, DECK - 0.5, middle - 0.9), d.vec3f(east, DECK, middle + 0.9));
  for (const x of [west - 2, east - 1]) {
    add(BOX.stone, d.vec3f(x, 0, middle - 1.3), d.vec3f(x + 3, DECK + 3.4, middle + 1.3));
  }
  for (let x = west + 5; x < east - 2; x += 6) {
    if (Math.abs(x + 0.4 - AVENUE.x) < AVENUE.half) continue;
    add(BOX.stone, d.vec3f(x, 0, middle - 0.5), d.vec3f(x + 0.8, DECK - 0.5, middle + 0.5));
  }
  return boxes;
}

const cornerOf = (vertexIndex: number) => {
  'use gpu';
  const side = std.intdiv(vertexIndex, 6);
  const k = vertexIndex % 6;
  const u = std.select(d.f32(0), d.f32(1), k === 1 || k === 3 || k === 4);
  const v = std.select(d.f32(0), d.f32(1), k === 2 || k === 4 || k === 5);
  if (side === SIDE.top) return d.vec3f(u, 1, v);
  if (side === SIDE.south) return d.vec3f(u, v, 1);
  if (side === SIDE.north) return d.vec3f(u, v, 0);
  if (side === SIDE.east) return d.vec3f(1, v, u);
  return d.vec3f(0, v, u);
};

export function createTowers(
  root: TgpuRoot,
  world: TgpuUniform<typeof World>,
  palette: TgpuUniform<typeof Palette>,
  options: {
    readonly city: readonly Building[];
    readonly lines: number;
    /** The empty line the train crosses the city over. */
    readonly bridge: number;
    readonly face: Face;
    readonly air: Air;
  },
) {
  const { city, lines, bridge, face, air } = options;
  let start = 0;
  const starts = city.map(({ text }) => (start += text.length) - text.length);
  const letters = root.createReadonly(
    d.arrayOf(d.u32, start),
    city.flatMap(({ text }) => Array.from(text, glyphOf)),
  );
  const all: BoxInput[] = [
    ...city.map(({ text, kind, column, row, height, aside }, i): BoxInput => {
      const bits = d.vec3u();
      for (const glyph of Array.from(text, glyphOf)) {
        const word = Math.floor(glyph / 32);
        bits[word] = (bits[word]! | (1 << (glyph % 32))) >>> 0;
      }
      return {
        low: d.vec3f(column, 0, row * LINE + 0.1),
        high: d.vec3f(column + text.length, height, (row + 1) * LINE - 0.2),
        kind: KINDS.indexOf(kind),
        text: starts[i]!,
        aside,
        letters: bits,
      };
    }),
    ...traffic(lines, bridge),
  ];
  const boxes = root.createReadonly(d.arrayOf(Box, all.length), all);

  /** Where a corner of a box is now, each part of `corner` 0 or 1. */
  const placed = (index: number, corner: d.v3f) => {
    'use gpu';
    const box = boxes.$[index];
    const w = world.$;
    const p = std.mix(box.low, box.high, corner);
    const depth = w.lines * LINE;
    if (box.kind < BOX.car) {
      p.x += box.aside * std.smoothstep(0.1, 0.75, w.rise);
      const middle = d.vec2f((box.low.x + box.high.x) * 0.5, box.low.z);
      // Up in a wave from where the map was grabbed, a little past its height and back
      const front = w.rise * 1.7 - (std.length(middle - w.grab) / depth) * 0.7;
      const t = std.saturate(front) - 1;
      const swell = std.length(middle - w.swell.xy) / 6.5;
      const risen = 1 + 2.4 * t * t * t + 1.4 * t * t;
      const swollen = w.swell.z * std.exp(-swell * swell) * 0.12 * (1 - w.city);
      // A heavy landing shakes the towers like jelly
      const away = std.length(middle - w.quake.xy);
      const since = w.quake.z - away * 0.022;
      const shaking = std.sin(since * 15) * std.exp(-since * 3.2 - away * 0.03);
      const shaken = std.select(d.f32(0), shaking * 0.45, since > 0);
      p.y *= std.max(risen * standing(w.whole), swollen) * (1 + shaken);
    } else {
      const there = std.smoothstep(0.5, 0.95, w.rise);
      const home = (box.low + box.high) * 0.5;
      if (box.kind === BOX.car) {
        const z = box.low.z + w.time * box.aside;
        p.z += z - std.floor(z / depth) * depth - box.low.z;
        p.x = std.mix(home.x, p.x, there);
        p.y *= there;
      } else if (box.kind === BOX.train) {
        const x = box.low.x + w.time * box.aside;
        p.x += x - std.floor(x / TRAIN.run) * TRAIN.run - box.low.x + VIADUCT[0] - 49;
        p.x = std.clamp(p.x, VIADUCT[0], VIADUCT[1]);
        p.y = p.y * there;
        p.z = std.mix(home.z, p.z, there);
      } else {
        p.y *= there;
        p.z = std.mix(home.z, p.z, there);
      }
    }
    return p;
  };

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const side = std.intdiv(vertexIndex, 6);
    const p = placed(instanceIndex, cornerOf(vertexIndex));
    const low = placed(instanceIndex, d.vec3f(0));
    const high = placed(instanceIndex, d.vec3f(1));
    const size = high - low;
    const local = p - low;
    let where = d.vec4f(local.xy, size.xy);
    if (side === SIDE.top) {
      where = d.vec4f(local.xz, size.xz);
    } else if (side >= SIDE.east) {
      where = d.vec4f(local.zy, size.zy);
    }
    return Vertex({
      position: cameras.toClip(p),
      world: p,
      face: where,
      side,
      box: instanceIndex,
    });
  };

  /** How much ink a letter lays at a point of its cell, softened to `blur` cells. */
  const inkOf = (glyph: number, point: d.v2f, blur: number) => {
    'use gpu';
    const soft = blur * 10 + 0.12;
    const ink =
      1 - std.smoothstep(PEN + 0.25 - soft, PEN + 0.25 + soft, face.strokeAt(glyph, point));
    return std.mix(ink, 0.3, std.smoothstep(0.25, 0.7, blur));
  };

  const solids = passes.drawing({
    Vertex,
    at,
    draw: (pass) => pass.draw(VERTICES, all.length),
    pixelOf: (v) => {
      'use gpu';
      const p = palette.$;
      const w = world.$;
      const box = boxes.$[v.box];
      const kind = box.kind;
      const token = kind < BOX.car;
      const top = v.side === SIDE.top;
      const place = v.face.xy;
      const size = v.face.zw;
      const texel = std.fwidth(place) + 0.00001;

      // The letter over or on this point: one to a column, whole on a roof or over the windows
      const long = std.max(d.u32(box.high.x - box.low.x + 0.5), 1);
      const across = std.select(place.x, d.f32(0.5), v.side >= SIDE.east);
      const column = std.min(d.u32(std.max(across, 0)), long - 1);
      const glyph = std.select(d.u32(0), letters.$[box.text + column], token);
      const roof = d.vec2f(std.fract(place.x), (place.y + 0.1) / LINE);
      const above = size.y - place.y;
      const sign = d.vec2f(std.fract(place.x), (above - 0.12) / LINE);
      const lettered = std.select(sign, roof, top);
      const blur = std.max(texel.x, texel.y / LINE);
      let ink = inkOf(glyph, lettered, blur);
      const signed = v.side === SIDE.south && size.y > 2.8 && above < LINE + 0.1;
      ink *= std.select(d.f32(0), d.f32(1), token && (top || signed));

      // Light on each side: the low sun ahead and to the right, the rest in the sky's.
      // Seen from afar the sides tell buildings apart, and up close their windows and lines do
      const away = std.length(v.world - cameras.current.$.position);
      const plain = std.max(w.whole, std.smoothstep(25, 80, away));
      let color = d.vec3f(p.inks[std.min(kind, 7)]!);
      let tone = d.f32(0.24);
      if (top) {
        tone = std.mix(0.42, 1, plain) * w.city;
      } else if (v.side === SIDE.east) {
        tone = std.mix(0.5, 0.95, plain);
        color = std.mix(color, p.glow, 0.45);
      } else if (v.side === SIDE.north) {
        tone = 0.4;
      } else if (v.side === SIDE.west) {
        tone = 0.19;
      }
      if (v.side === SIDE.south) tone = std.mix(tone, 0.16, plain);
      const footed = 0.3 + 0.95 * std.saturate(place.y / 11);
      tone *= std.select(footed, d.f32(1), top);

      // Windows, one to a column and storey, some with the lamp on
      const storey = place.y / STOREY;
      const pane = std.abs(std.fract(d.vec2f(place.x, storey)) - 0.5);
      const width = d.vec2f(texel.x, texel.y / STOREY);
      const hole = std.smoothstep(d.vec2f(0.27) + width, d.vec2f(0.27) - width, pane);
      const seen = std.smoothstep(0.9, 0.3, std.max(width.x, width.y));
      randf.seed3(
        d.vec3f(d.f32(v.box), std.floor(place.x) + d.f32(v.side) * 40, std.floor(storey)),
      );
      const lamp = std.step(0.6, randf.sample());
      const lamps =
        std.select(lamp, lamp * 0.25, v.side === SIDE.east || v.side === SIDE.north) *
        (1 - 0.6 * plain);
      const paned = !top && kind < 7 && size.y > 1.6 && !signed && place.y < size.y - 0.15;
      const window = std.select(d.f32(0), hole.x * hole.y * seen, paned);
      const sill = std.smoothstep(0.1 + width.y, 0.1, std.fract(storey)) * seen;
      tone += sill * 0.3 * std.select(d.f32(0), d.f32(1), paned);
      tone = std.mix(tone, std.mix(0.05, 1, lamps), window);
      // The word over the windows stands on a dark band
      tone = std.mix(tone, 0.03, std.select(d.f32(0), std.saturate(w.city), token && signed));
      color = std.mix(color, p.lamp, window * lamps);

      if (kind === BOX.car) {
        const end = v.side === SIDE.south || v.side === SIDE.north;
        const front = (v.side === SIDE.south) === box.aside > 0;
        color = std.select(p.inks[INK.alarm] * 0.8, p.lamp * 1.2, front);
        color = std.select(p.inks[0]!, color, end);
        tone = std.select(d.f32(0.5), d.f32(1), end);
      } else if (kind === BOX.train) {
        const lit = std.step(std.abs(std.fract(place.x / 1.05) - 0.5), 0.33);
        const band = std.step(std.abs(place.y - 1.15), 0.42);
        color = std.mix(p.inks[2], p.lamp, lit * band);
        tone = std.mix(0.45, 1, lit * band);
      } else if (kind === BOX.stone) {
        color = d.vec3f(p.inks[0]!);
        tone = std.select(d.f32(0.3), d.f32(0.55), top);
      }

      // Outlines a pen's width wide, so a cell on an edge holds a line at the edge's slant
      const inset = std.min(place, size - place) / texel;
      const rim = 1 - std.smoothstep(w.pen, w.pen + 1, std.min(inset.x, inset.y));
      // A side a few cells wide or less would be all outline
      const spans = size / texel;
      const roomy = std.smoothstep(w.pen * 9, w.pen * 26, std.min(spans.x, spans.y));
      const outlined = std.select(d.f32(0), rim * 0.85 * std.saturate(size.y * 2), w.rise > 0.02);
      const lined = std.select(outlined, outlined * 0.6, top) * std.mix(0.25, 1, roomy);
      tone = std.max(tone, lined);

      // Flat on the page the roofs are the map's letters and nothing else
      tone = std.max(tone, ink);
      const own = p.inks[std.min(kind, 7)];
      color = std.mix(color, own, std.max(ink, lined * 0.7));

      let shade = air.hazed(d.vec4f(color, tone), v.world);
      shade = std.mix(shade, d.vec4f(p.sheet, 0), 0.62 * w.hush);
      let shows = SHOWS.solid | (v.box + 1) | (glyph << SHOWS.glyph);
      if (top) shows = shows | SHOWS.letter;
      return Shaded({ color: shade, shows });
    },
  });

  const Shadow = d.struct({ position: d.vec4f, world: d.vec3f });
  const shadows = passes.drawing({
    Vertex: Shadow,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const p = placed(instanceIndex, cornerOf(vertexIndex));
      const cast = p.xz + SHADE * p.y;
      const flat = d.vec3f(cast.x, 0, cast.y);
      return Shadow({ position: cameras.toClip(flat), world: flat });
    },
    draw: (pass) => pass.draw(VERTICES, all.length),
    cutout: (v) => {
      'use gpu';
      return air.offPage(v.world.xz);
    },
    pixelOf: (v) => {
      'use gpu';
      const shade = air.groundAt(v.world, d.f32(1));
      return Shaded({ color: shade, shows: d.u32(SHOWS.shadow) });
    },
    depthStencil: { depthCompare: 'always', depthWriteEnabled: false },
  });

  return {
    boxes,
    letters,
    /** Where a box's upper left corner to the south is, in clip space. */
    cornerAt: (index: number) => {
      'use gpu';
      return cameras.toClip(placed(index, d.vec3f(0, 1, 1)));
    },
    solids,
    shadows,
    /** Rewrites a token's letters on its roof and walls. */
    spell(building: number, text: string) {
      const from = starts[building]!;
      letters.patch(
        Object.fromEntries(Array.from(text, (letter, i) => [from + i, glyphOf(letter)])),
      );
    },
  };
}

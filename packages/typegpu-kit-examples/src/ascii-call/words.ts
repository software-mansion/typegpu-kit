// Words in the air: each one said leaves the mouth, swings round and sinks into the body, and a
// shout comes at the viewer over the whole page

import { passes, pipelines, type Font } from '@typegpu/kit';
import { d, std, type TgpuReadonly, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { ASPECT, indexOf, type Glyph } from './alphabet.ts';
import type { Rgb } from './cast.ts';
import type { Rect } from './layout.ts';
import { onPage, type Page } from './page.ts';
import type { Sampler } from './stage.ts';

/** The most letters a word has, and the most words that fly at once. */
const LETTERS = 12;
const WORDS = 5;
/** Seconds a shout and a spoken word fly. */
const SHOUTED = 0.95;
const SPOKEN = 1.05;
/** Room between letters, against the font's own. */
const TRACKING = 1.06;
/** Copies behind each letter, which give it thickness. */
const ECHOES = 7;

const Word = d.struct({
  color: d.vec4f,
  /** The colour of its sides, and of the line round it. */
  side: d.vec4f,
  rim: d.vec4f,
  /** Where it starts, what it bends toward and where it ends on the page, in pixels. */
  start: d.vec2f,
  by: d.vec2f,
  goal: d.vec2f,
  /** How high a letter gets, in pixels. */
  size: d.f32,
  /** How much of its flight is over, from 0 to 1, and the seconds since it left. */
  flown: d.f32,
  age: d.f32,
  /** 1 for a shout. */
  loud: d.f32,
  glyphs: d.arrayOf(d.vec4u, LETTERS / 4),
  /** The middle of each letter from the word's, in letter heights. */
  places: d.arrayOf(d.vec4f, LETTERS / 4),
});

const Letter = d.struct({
  position: d.vec4f,
  uv: d.vec2f,
  color: d.vec3f,
  /** The colour of the line round it, and 1 in w on the front of a letter. */
  rim: d.vec4f,
});

/** What a word looks like and where it goes, by the names of `Word`'s fields. */
export interface Flight {
  /** Whose tile it stays with when that moves. A shout stays with the page. */
  readonly who: number;
  readonly loud: boolean;
  readonly start: readonly [number, number];
  readonly by: readonly [number, number];
  readonly goal: readonly [number, number];
  readonly size: number;
  readonly color: Rgb;
  readonly side: Rgb;
  readonly rim: Rgb;
}

/** The four of `of` that go into the vector that starts at `from`. */
const four = (of: readonly number[], from: number) =>
  [of[from]!, of[from + 1]!, of[from + 2]!, of[from + 3]!] as const;
const clamp = (x: number, low: number, high: number) => Math.min(Math.max(x, low), high);

export function createWords(
  root: TgpuRoot,
  options: {
    readonly glyphs: TgpuReadonly<d.WgslArray<typeof Glyph>>;
    readonly advances: readonly number[];
    readonly font: Font;
    readonly page: TgpuUniform<typeof Page>;
    readonly sampler: Sampler;
  },
) {
  const { glyphs, advances, font, page, sampler } = options;
  const words = root.createUniform(d.arrayOf(Word, WORDS));
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const texels = d.vec2f(font.data.atlas.width, font.data.atlas.height);
  const range = font.data.atlas.distanceRange;
  const clip = onPage(page);

  const nowhere = () => {
    'use gpu';
    return Letter({
      position: d.vec4f(2, 2, 0, 1),
      uv: d.vec2f(),
      color: d.vec3f(),
      rim: d.vec4f(),
    });
  };

  const drawing = passes.drawing({
    label: 'words',
    Vertex: Letter,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const word = words.$[std.intdiv(instanceIndex, LETTERS * ECHOES)];
      const within = instanceIndex % (LETTERS * ECHOES);
      const echo = d.f32(ECHOES - 1 - std.intdiv(within, LETTERS));
      const which = within % LETTERS;
      const index = word.glyphs[which >>> 2][which & 3];
      const t = word.flown - d.f32(which) * std.mix(0.012, 0.03, word.loud);
      if (index === 0 || t <= 0 || word.flown >= 1) {
        return nowhere();
      }
      const glyph = glyphs.$[index];
      const rush = 1 - (1 - t) ** 3;
      // A shout goes straight and only grows; a spoken word swings out and shrinks into the body
      const s = std.mix(std.smoothstep(0, 1, t), rush, word.loud);
      const path = std.mix(std.mix(word.start, word.by, s), std.mix(word.by, word.goal, s), s);
      const swell = std.smoothstep(0, 0.3, t) * std.mix(1, 0.14, std.smoothstep(0.55, 1, t));
      // It leaves by shrinking, since a letter that fades shows its sides through its front
      const leaving = std.smoothstep(1, 0.88, word.flown);
      const grown = word.size * std.mix(swell, 0.12 + 0.88 * rush, word.loud) * leaving;
      const spread = word.places[which >>> 2][which & 3];
      const wave = std.sin(d.f32(which) * 1.7 + word.age * 26) * 0.05 * (1 - t);
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
      const local = std.mix(glyph.box.xy, glyph.box.zw, corner) - d.vec2f(ASPECT / 2, 0.5);
      const at = path + (local + d.vec2f(spread, wave) + d.vec2f(0.007, 0.013) * echo) * grown;
      const out = std.mix(0.4, rush * 0.35 + t * t * 0.3, word.loud) * word.size;
      const front = std.step(echo, 0.5);
      return Letter({
        position: clip(d.vec3f(at, out - echo * 0.022 * grown)),
        uv: std.mix(glyph.uv.xy, glyph.uv.zw, corner),
        color: std.mix(word.side.rgb, word.color.rgb, front),
        rim: d.vec4f(word.rim.rgb, front),
      });
    },
    pixelOf: ({ uv, color, rim }) => {
      'use gpu';
      const texel = std.textureSampleLevel(atlas.$, sampler.$, uv, 0);
      const sharp = std.max(std.min(texel.x, texel.y), std.min(std.max(texel.x, texel.y), texel.z));
      const step = std.fwidth(uv) * texels;
      const sharpness = range / std.max((step.x + step.y) / 2, 0.0001);
      const inside = std.saturate((sharp - 0.42) * sharpness + 0.5);
      const around = std.saturate((texel.w - 0.17) * sharpness + 0.5) * rim.w;
      const cover = std.max(inside, around);
      return d.vec4f(std.mix(rim.rgb, color, inside), 1) * cover;
    },
    interpolate: { color: 'flat', rim: 'flat' },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (pass) => {
      if (flying > 0) pass.draw(4, LETTERS * ECHOES * WORDS);
    },
  });

  const none: d.InferInput<typeof Word> = {
    color: d.vec4f(),
    side: d.vec4f(),
    rim: d.vec4f(),
    start: d.vec2f(),
    by: d.vec2f(),
    goal: d.vec2f(),
    size: 0,
    flown: 1,
    age: 0,
    loud: 0,
    glyphs: [d.vec4u(), d.vec4u(), d.vec4u()],
    places: [d.vec4f(), d.vec4f(), d.vec4f()],
  };
  const flights = Array.from({ length: WORDS }, () => ({
    word: none,
    width: 0,
    age: 9,
    life: 1,
    flight: undefined as Flight | undefined,
    /** Where the tile was as the word left. */
    home: { x: 0, y: 0, w: 1, h: 1 },
  }));
  let next = 0;
  /** Words in the air, and once more after the last so that it is cleared. */
  let flying = 0;

  const advanceOf = (letter: string) => advances[indexOf(letter)]! * TRACKING;
  /** How wide `word` is set, in letter heights. */
  const widthOf = (word: string) =>
    Array.from(word.slice(0, LETTERS), advanceOf).reduce((sum, wide) => sum + wide, 0);

  return {
    drawing,
    widthOf,
    /** Lets `word` fly, in place of the oldest one when too many do. */
    fly(word: string, flight: Flight, rects: readonly Rect[]) {
      const indices = Array.from({ length: LETTERS }, (_, i) => indexOf(word[i] ?? ' '));
      const width = widthOf(word);
      const middles = indices.map(
        (_, i) => widthOf(word.slice(0, i)) + advanceOf(word[i] ?? ' ') / 2 - width / 2,
      );
      flights[next] = {
        flight,
        home: { ...rects[flight.who]! },
        age: 0,
        life: flight.loud ? SHOUTED : SPOKEN,
        width,
        word: {
          color: d.vec4f(...flight.color, 1),
          side: d.vec4f(...flight.side, 1),
          rim: d.vec4f(...flight.rim, 1),
          start: d.vec2f(...flight.start),
          by: d.vec2f(...flight.by),
          goal: d.vec2f(...flight.goal),
          size: flight.size,
          flown: 0,
          age: 0,
          loud: flight.loud ? 1 : 0,
          glyphs: [
            d.vec4u(...four(indices, 0)),
            d.vec4u(...four(indices, 4)),
            d.vec4u(...four(indices, 8)),
          ],
          places: [
            d.vec4f(...four(middles, 0)),
            d.vec4f(...four(middles, 4)),
            d.vec4f(...four(middles, 8)),
          ],
        },
      };
      next = (next + 1) % WORDS;
    },
    /** Takes every word out of the air. */
    clear() {
      for (const flight of flights) flight.age = flight.life;
    },
    /** Moves every word on by `dt`, with the tiles where `rects` has them. */
    update(dt: number, rects: readonly Rect[]) {
      for (const flight of flights) flight.age += dt;
      const now = flights.filter(({ age, life }) => age < life).length;
      if (now + flying > 0) {
        words.write(
          flights.map(({ word, width, age, life, flight, home }) => {
            const timed = { ...word, age, flown: Math.min(age / life, 1) };
            if (!flight || flight.loud || age >= life) return timed;
            const rect = rects[flight.who]!;
            const zoom = rect.h / home.h;
            const size = flight.size * zoom;
            // Whatever shape the tile takes, the whole word stays on it
            const [across, high] = [size * (width / 2 + 0.2), size * 0.7];
            const moved = ([x, y]: readonly [number, number]) =>
              d.vec2f(
                rect.x + clamp((x - home.x) * zoom, across, rect.w - across),
                rect.y + clamp((y - home.y) * zoom, high, rect.h - high),
              );
            return {
              ...timed,
              start: moved(flight.start),
              by: moved(flight.by),
              goal: moved(flight.goal),
              size,
            };
          }),
        );
      }
      flying = now;
    },
  };
}

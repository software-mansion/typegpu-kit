// A word shouted so loud that it leaves its tile: its letters fly out of the mouth at the viewer

import { passes, pipelines, type Font } from '@typegpu/kit';
import { d, std, type TgpuReadonly, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { ASPECT, indexOf, type Glyph } from './alphabet.ts';
import { onPage, type Page } from './page.ts';
import type { Sampler } from './stage.ts';

/** The most letters a shout has, and how many seconds it flies. */
const LETTERS = 8;
const FLIGHT = 1.25;
/** Copies behind each letter, which give it thickness. */
const ECHOES = 7;

export const Shout = d.struct({
  color: d.vec4f,
  /** The colour of its sides. */
  under: d.vec4f,
  /** Where it starts on the page, in pixels, seconds since, and how many letters it has. */
  start: d.vec2f,
  age: d.f32,
  count: d.f32,
  glyphs: d.arrayOf(d.vec4u, LETTERS / 4),
  /** Where it heads on the page, and how high a letter gets, in pixels. */
  goal: d.vec2f,
  size: d.f32,
});

const Letter = d.struct({ position: d.vec4f, uv: d.vec2f, color: d.vec4f });

/** Draws the word last given to `shout`, large, while it flies. */
export function createShout(
  root: TgpuRoot,
  options: {
    readonly glyphs: TgpuReadonly<d.WgslArray<typeof Glyph>>;
    readonly font: Font;
    readonly page: TgpuUniform<typeof Page>;
    readonly sampler: Sampler;
  },
) {
  const { glyphs, font, page, sampler } = options;
  const shout = root.createUniform(Shout);
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const texels = d.vec2f(font.data.atlas.width, font.data.atlas.height);
  const range = font.data.atlas.distanceRange;
  const clip = onPage(page);
  let age = FLIGHT;
  let count = 0;

  const drawing = passes.drawing({
    label: 'shout',
    Vertex: Letter,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const s = shout.$;
      const echo = d.f32(ECHOES - 1 - std.intdiv(instanceIndex, LETTERS));
      const which = instanceIndex % LETTERS;
      const index = s.glyphs[which >>> 2][which & 3];
      const glyph = glyphs.$[index];
      const t = (s.age - d.f32(which) * 0.035 - echo * 0.004) / FLIGHT;
      if (index === 0 || t <= 0 || t >= 1) {
        return Letter({ position: d.vec4f(2, 2, 0, 1), uv: d.vec2f(), color: d.vec4f() });
      }
      const flown = 1 - (1 - t) ** 3;
      const grown = s.size * (0.12 + 0.88 * flown);
      const spread = (d.f32(which) - (s.count - 1) / 2) * ASPECT * 1.08;
      const rise = std.sin(d.f32(which) * 1.7 + s.age * 26) * s.size * 0.05 * (1 - t);
      const middle = std.mix(s.start, s.goal, flown) + d.vec2f(spread * grown, rise);
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
      const local = std.mix(glyph.box.xy, glyph.box.zw, corner) - d.vec2f(ASPECT / 2, 0.5);
      const out = (flown * 0.35 + t * t * 0.3 - echo * 0.022) * s.size;
      const color = std.select(s.under.rgb, s.color.rgb, echo < 0.5);
      return Letter({
        position: clip(d.vec3f(middle + local * grown, out)),
        uv: std.mix(glyph.uv.xy, glyph.uv.zw, corner),
        color: d.vec4f(color, std.saturate((1 - t) * 5)),
      });
    },
    pixelOf: ({ uv, color }) => {
      'use gpu';
      const texel = std.textureSampleLevel(atlas.$, sampler.$, uv, 0);
      const sharp = std.max(std.min(texel.x, texel.y), std.min(std.max(texel.x, texel.y), texel.z));
      const step = std.fwidth(uv) * texels;
      const perPixel = std.max((step.x + step.y) / 2, 0.0001);
      return (
        d.vec4f(color.rgb, 1) * std.saturate(((sharp - 0.42) * range) / perPixel + 0.5) * color.w
      );
    },
    interpolate: { color: 'flat' },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (pass) => {
      if (age < FLIGHT + 0.5 && count > 0) pass.draw(4, LETTERS * ECHOES);
    },
  });

  const now = {
    color: d.vec4f(),
    under: d.vec4f(),
    start: d.vec2f(),
    goal: d.vec2f(),
    age: FLIGHT + 1,
    count: 0,
    size: 0,
    glyphs: [d.vec4u(), d.vec4u()],
  };
  return {
    drawing,
    /** Throws `word` from one point of the page toward another, in letters `size` pixels high. */
    shout(
      word: string,
      from: readonly [number, number],
      to: readonly [number, number],
      size: number,
      color: readonly number[],
      under: readonly number[],
    ) {
      const letters = Array.from({ length: LETTERS }, (_, i) => indexOf(word[i] ?? ' '));
      age = 0;
      count = Math.min(word.length, LETTERS);
      Object.assign(now, {
        color: d.vec4f(color[0]!, color[1]!, color[2]!, 1),
        under: d.vec4f(under[0]!, under[1]!, under[2]!, 1),
        start: d.vec2f(...from),
        goal: d.vec2f(...to),
        count,
        size,
        glyphs: [
          d.vec4u(letters[0]!, letters[1]!, letters[2]!, letters[3]!),
          d.vec4u(letters[4]!, letters[5]!, letters[6]!, letters[7]!),
        ],
      });
    },
    update(dt: number) {
      if (age > FLIGHT + 0.5) return;
      age += dt;
      shout.write({ ...now, age });
    },
  };
}

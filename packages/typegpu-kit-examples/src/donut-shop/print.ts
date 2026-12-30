// The press: prints every fitted cell from its distance to the strokes, so characters stay sharp at
// any size, and the letters that broke off the grid over them

import { passes, pipelines } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Fit } from './fit.ts';
import { ATLAS, CELL, TILE } from './strokes.ts';

/** A letter off the grid: its middle and size in pixels, turn, glyph and ink. */
const Letter = d.struct({
  middle: d.vec2f,
  /** Height of its cell, in pixels. */
  size: d.f32,
  turn: d.f32,
  color: d.vec3f,
  glyph: d.u32,
});
const LETTER_FLOATS = d.sizeOf(Letter) / 4;
/** Stroke radius of a loose letter. */
const LOOSE = 0.78;

const LetterVertex = d.struct({
  position: d.vec4f,
  uv: d.vec2f,
  color: d.vec3f,
  glyph: d.u32,
  pixels: d.f32,
});

export function createPrint(root: TgpuRoot, fit: Fit, options: { letters: number }) {
  const texture = root
    .createTexture({ size: [ATLAS.width, ATLAS.height], format: 'r8unorm' })
    .$usage('sampled');
  texture.write(fit.atlas);
  const atlas = texture.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const letters = root.createReadonly(d.arrayOf(Letter, options.letters));
  const data = new ArrayBuffer(options.letters * LETTER_FLOATS * 4);
  const floats = new Float32Array(data);
  const integers = new Uint32Array(data);
  let count = 0;

  /** Distance from a point of a glyph's cell, from 0 to 1, to its strokes, in grid units. */
  const strokes = (glyph: number, uv: d.v2f) => {
    'use gpu';
    const tile = d.vec2f(TILE.width, TILE.height);
    const corner = d.vec2f(d.vec2u(glyph % TILE.across, std.intdiv(glyph, TILE.across))) * tile;
    const texel = corner + std.clamp(uv * tile, d.vec2f(0.5), tile - 0.5);
    const at = texel / d.vec2f(ATLAS.width, ATLAS.height);
    return std.textureSampleLevel(atlas.$, smooth.$, at, 0).x * TILE.reach;
  };

  const page = passes.drawing({
    label: 'print',
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      const print = fit.print.$;
      const point = uv * passes.viewport.$.size;
      const away = print.radius - std.distance(point, print.centre);
      const paper = std.mix(print.outside.page, print.inside.page, std.saturate(away + 0.5));
      const place = (point - print.origin) / print.cell;
      const cell = std.min(d.vec2u(place), print.grid - 1);
      const printed = fit.cells.$[cell.y * print.grid.x + cell.x];
      const under = std.unpack4x8unorm(printed.paper);
      const ink = std.unpack4x8unorm(printed.ink);
      const gap = printed.weight - strokes(printed.glyph, std.fract(place));
      const cover = std.saturate((gap * print.cell.x) / CELL.width + 0.5) * ink.w;
      const filled = std.select(cover, d.f32(0), printed.glyph === 0);
      const color = std.mix(std.mix(paper, under.xyz, under.w), ink.xyz, filled);
      // The picture ends round the headline
      const beside = std.max(point - d.vec2f(print.caption.x, 0), d.vec2f()).x;
      const above = std.max(print.caption.y - point.y, 0);
      const far = std.length(d.vec2f(beside, above)) / print.caption.z;
      const hush = (1 - std.smoothstep(0, 3.5, far)) * print.caption.w;
      return d.vec4f(std.mix(color, paper, hush), 1);
    },
  });

  const loose = passes.drawing({
    label: 'loose letters',
    Vertex: LetterVertex,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const letter = letters.$[instanceIndex];
      const corner = d.vec2f(d.vec2u(vertexIndex % 2, std.intdiv(vertexIndex, 2)));
      const size = d.vec2f((letter.size * CELL.width) / CELL.height, letter.size);
      const from = (corner - 0.5) * size;
      const c = std.cos(letter.turn);
      const s = std.sin(letter.turn);
      const at = letter.middle + d.vec2f(from.x * c - from.y * s, from.x * s + from.y * c);
      const ndc = (at / passes.viewport.$.size) * 2 - 1;
      return LetterVertex({
        position: d.vec4f(ndc.x, -ndc.y, 0, 1),
        uv: corner,
        color: letter.color,
        glyph: letter.glyph,
        pixels: size.x / CELL.width,
      });
    },
    interpolate: { color: 'flat', pixels: 'flat' },
    primitive: { topology: 'triangle-strip' },
    pixelOf: ({ uv, color, glyph, pixels }) => {
      'use gpu';
      const cover = std.saturate((LOOSE - strokes(glyph, uv)) * pixels + 0.5);
      return d.vec4f(color * cover, cover);
    },
    blend: pipelines.blend.over,
    draw(pass) {
      if (count > 0) pass.draw(4, count);
    },
  });

  return {
    page,
    loose,
    clear() {
      count = 0;
    },
    /** Adds a letter for this frame. */
    add(
      x: number,
      y: number,
      size: number,
      turn: number,
      glyph: number,
      color: readonly [number, number, number],
    ) {
      if (count === options.letters) return;
      const at = count++ * LETTER_FLOATS;
      floats[at] = x;
      floats[at + 1] = y;
      floats[at + 2] = size;
      floats[at + 3] = turn;
      floats[at + 4] = color[0];
      floats[at + 5] = color[1];
      floats[at + 6] = color[2];
      integers[at + 7] = glyph;
    },
    flush() {
      if (count > 0) letters.buffer.write(data);
    },
  };
}

export type Printer = ReturnType<typeof createPrint>;

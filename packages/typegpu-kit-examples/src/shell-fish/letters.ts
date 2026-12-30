// Loose characters, each with its own place in the tank: the listing, bubbles, crumbs and what is
// left of a meal. The CPU writes them once a frame, furthest first

import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import { pipelines } from '@typegpu/kit';
import type { Glyphs } from './glyphs.ts';
import { EM } from './font.ts';
import type { Stage } from './stage.ts';

/** Vectors a letter takes: place and height; colour and opacity; glyph, turn, pen weight and haze. */
const STRIDE = 3;
const FLOATS = STRIDE * 4;

export type Color = readonly [number, number, number];

export interface Letter {
  readonly glyph: number;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  /** The cell's height. */
  readonly size: number;
  readonly color: Color;
  readonly alpha?: number;
  /** Turned anticlockwise, in radians. */
  readonly turn?: number;
  readonly weight?: number;
  /** How much of the water's colour reaches it, 0 for a letter on the glass. */
  readonly haze?: number;
}

export type Letters = ReturnType<typeof createLetters>;

export function createLetters(
  root: TgpuRoot,
  options: { stage: Stage; glyphs: Glyphs; format: GPUTextureFormat; capacity: number },
) {
  const { stage, glyphs, format, capacity } = options;
  const buffer = root.createReadonly(d.arrayOf(d.vec4f, capacity * STRIDE));
  const raw = new Float32Array(capacity * FLOATS);
  const sorted = new Float32Array(capacity * FLOATS);
  const depths = new Float32Array(capacity);
  const order: number[] = [];
  let count = 0;

  const vertex = tgpu.vertexFn({
    in: { corner: d.builtin.vertexIndex, letter: d.builtin.instanceIndex },
    out: {
      position: d.builtin.position,
      cell: d.vec2f,
      ink: d.vec4f,
      glyph: d.interpolate('flat', d.u32),
      weight: d.interpolate('flat', d.f32),
    },
  })(({ corner, letter }) => {
    'use gpu';
    const place = buffer.$[letter * STRIDE];
    const ink = buffer.$[letter * STRIDE + 1];
    const form = buffer.$[letter * STRIDE + 2];
    const unit = d.vec2f(d.f32(corner & 1), d.f32(corner >>> 1));
    const from = (unit - 0.5) * d.vec2f(EM.width / EM.height, -1) * place.w;
    const c = std.cos(form.y);
    const s = std.sin(form.y);
    const point = place.xyz + d.vec3f(from.x * c - from.y * s, from.x * s + from.y * c, 0);
    const far = (1 - std.exp(-std.max(point.z, 0) * 0.42)) * form.w;
    const color = std.mix(ink.xyz, stage.water(point.y), far);
    return {
      position: stage.project(point),
      cell: unit,
      ink: d.vec4f(color, ink.w),
      glyph: d.u32(form.x),
      weight: form.z,
    };
  });

  const fragment = tgpu.fragmentFn({
    in: {
      cell: d.vec2f,
      ink: d.vec4f,
      glyph: d.interpolate('flat', d.u32),
      weight: d.interpolate('flat', d.f32),
    },
    out: d.vec4f,
  })(({ cell, ink, glyph, weight }) => {
    'use gpu';
    const blur = std.length(std.fwidth(cell * d.vec2f(EM.width, EM.height))) * 0.7;
    const alpha = glyphs.ink(glyph, cell, blur, weight) * ink.w;
    return d.vec4f(ink.xyz * alpha, alpha);
  });

  const pipeline = root.createRenderPipeline({
    vertex,
    fragment,
    primitive: { topology: 'triangle-strip' },
    targets: { format, blend: pipelines.blend.over },
  });

  return {
    clear() {
      count = 0;
    },
    add(letter: Letter) {
      if (count >= capacity || letter.glyph === 0) return;
      const { color, alpha = 1, turn = 0, weight = 1, haze = 1 } = letter;
      const at = count * FLOATS;
      raw[at] = letter.x;
      raw[at + 1] = letter.y;
      raw[at + 2] = letter.z;
      raw[at + 3] = letter.size;
      raw[at + 4] = color[0];
      raw[at + 5] = color[1];
      raw[at + 6] = color[2];
      raw[at + 7] = alpha;
      raw[at + 8] = letter.glyph;
      raw[at + 9] = turn;
      raw[at + 10] = weight;
      raw[at + 11] = haze;
      depths[count] = letter.z;
      count++;
    },
    /** Sorts the letters by depth, furthest first, and uploads them. */
    flush() {
      order.length = count;
      for (let i = 0; i < count; i++) order[i] = i;
      order.sort((a, b) => depths[b]! - depths[a]!);
      order.forEach((from, to) => {
        for (let i = 0; i < FLOATS; i++) sorted[to * FLOATS + i] = raw[from * FLOATS + i]!;
      });
      if (count > 0)
        buffer.write(sorted.subarray(0, count * FLOATS), { endOffset: count * FLOATS * 4 });
    },
    get count() {
      return count;
    },
    /** How deep the letter at `index` stands, counted from the furthest. */
    depthAt: (index: number) => depths[order[index]!]!,
    /** Draws the letters from `first` up to `end`, counted from the furthest. */
    draw(pass: TgpuRenderCommands, first: number, end: number) {
      if (end <= first) return;
      pass.setPipeline(pipeline);
      pass.draw(4, end - first, 0, first);
    },
  };
}

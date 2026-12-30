import { pipelines, type Font, type Inject } from '@typegpu/kit';
import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuRenderCommands,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import type { Membrane } from './membrane.ts';
import type { Page } from './layout.ts';

/** How a mark sits on the page. */
export const [FLAT, WORD, FIGURE, BODY] = [0, 1, 2, 3];

/** One character on the page. */
export const Mark = d.struct({
  color: d.vec4f,
  /** Where its pen is on the baseline, in points. */
  at: d.vec2f,
  /** Points to an em across and down: the creature's are taller as they swell. */
  em: d.vec2f,
  /** Em added to every edge, below 0 for a lighter weight. */
  weight: d.f32,
  glyph: d.u32,
  kind: d.u32,
  /** From 1 as it changes, back to 0. */
  fresh: d.f32,
});
export type Mark = d.InferInput<typeof Mark>;
export type Marks = TgpuBuffer<d.WgslArray<typeof Mark>> & StorageFlag;

const medianOf = (texel: d.v4f) => {
  'use gpu';
  return std.max(std.min(texel.x, texel.y), std.min(std.max(texel.x, texel.y), texel.z));
};

/**
 * Em inside a glyph's edge that has `weight` em added, where the atlas holds `texel` and spans
 * `range` em. The rounded distance carries further from the letter than its sharp corners do.
 */
export const edgeOf = (texel: d.v4f, weight: number, range: number) => {
  'use gpu';
  const near = std.mix(medianOf(texel), texel.w, std.saturate(weight * 14));
  return (near - 0.5) * range + weight;
};

/** What a pen needs of the page, shared by every set of marks. */
export interface Desk {
  readonly font: Font;
  readonly page: TgpuUniform<typeof Page>;
  readonly membrane: Membrane;
  readonly format: GPUTextureFormat;
  /** Fills in the page's textures. */
  readonly fills: Inject;
  /** How much the creature covers a point of the sheet, and how near it is, both from 0 to 1. */
  readonly over: (p: d.v2f) => d.v2f;
}

/** Draws marks from an MSDF font, bent with the sheet and as sharp at any size. */
export function createPen(root: TgpuRoot, desk: Desk, marks: Marks) {
  const { font, page, membrane, format, fills, over } = desk;
  const rows = marks.as('readonly');
  const shapes = font.glyphs.as('readonly');
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const { width, height, distanceRange } = font.data.atlas;
  const texels = d.vec2f(width, height);
  /** Em from an edge that the atlas's darkest and lightest values stand for. */
  const range = distanceRange / font.data.source.emSize;
  const digit = font.glyphOf(48);

  const vertex = tgpu.vertexFn({
    in: { corner: d.builtin.vertexIndex, i: d.builtin.instanceIndex },
    out: {
      position: d.builtin.position,
      uv: d.vec2f,
      color: d.interpolate('flat', d.vec4f),
      weight: d.interpolate('flat', d.f32),
    },
  })(({ corner, i }) => {
    'use gpu';
    const mark = Mark(rows.$[i]);
    let color = d.vec4f(mark.color);
    let glyph = d.u32(mark.glyph);
    if (mark.kind === WORD || mark.kind === FIGURE) {
      const near = over(mark.at + d.vec2f(mark.em.x * 0.3, -mark.em.y * 0.36));
      color.w *= (1 - near.x) * (1 - 0.4 * near.y);
      // Figures close to the creature are never sure of themselves
      if (mark.kind === FIGURE && near.y > 0.4 && glyph >= digit && glyph < digit + 10) {
        const tick = std.floor(page.$.seconds * (3 + 9 * near.y) + d.f32(i) * 0.37);
        glyph = digit + (d.u32(tick * 7 + d.f32(i) * 3) % 10);
      }
    }
    const shape = shapes.$[glyph];
    const at = d.vec2f(d.f32(corner & 1), d.f32(corner >>> 1));
    const swell = 1 + 0.22 * mark.fresh;
    const middle = d.vec2f((shape.plane.x + shape.plane.z) * 0.5, 0.36);
    const offset = std.mix(shape.plane.xw, shape.plane.zy, at);
    const em = (middle + (offset - middle) * swell) * mark.em;
    let point = mark.at + d.vec2f(em.x, -em.y);
    if (mark.kind !== FLAT) {
      point = membrane.bend(point);
    }
    const clip = (point / page.$.size) * d.vec2f(2, -2) + d.vec2f(-1, 1);
    const hidden = color.w < 0.004;
    return {
      position: std.select(d.vec4f(clip, 0, 1), d.vec4f(2, 2, 2, 1), hidden),
      uv: std.mix(shape.uv.xy, shape.uv.zw, at),
      color,
      weight: mark.weight,
    };
  });

  const fragment = tgpu.fragmentFn({
    in: {
      uv: d.vec2f,
      color: d.interpolate('flat', d.vec4f),
      weight: d.interpolate('flat', d.f32),
    },
    out: d.vec4f,
  })(({ uv, color, weight }) => {
    'use gpu';
    const texel = std.textureSample(atlas.$, sampler.$, uv);
    // Pixels to a texel, from both ways the quad is stretched
    const step = std.fwidth(uv * texels);
    const pixels = 0.5 * std.dot(1 / std.max(step, d.vec2f(1e-4)), d.vec2f(1));
    const edge = edgeOf(texel, weight, range);
    const alpha = std.saturate(edge * pixels * font.data.source.emSize + 0.5) * color.w;
    return d.vec4f(color.xyz * alpha, alpha);
  });

  const pipeline = root.pipe(fills).createRenderPipeline({
    vertex,
    fragment,
    primitive: { topology: 'triangle-strip' },
    targets: { format, blend: pipelines.blend.over },
  });

  return {
    draw(pass: TgpuRenderCommands, count: number, first = 0) {
      if (count > 0) pipeline.with(pass).draw(4, count, 0, first);
    },
  };
}

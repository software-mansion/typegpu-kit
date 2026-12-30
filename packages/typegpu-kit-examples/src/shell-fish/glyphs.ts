// The font on the GPU: a distance to the pen's path for every glyph, which stays sharp at any size,
// and how much ink each glyph has in six regions of its cell, which the matcher compares

import { common, d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Frame } from '@typegpu/kit';
import { BLOCK, EM, flatten, GLYPHS } from './font.ts';

/** Texels of a glyph's tile in the distance atlas, and glyphs across it. */
const TILE = { width: 40, height: 80 };
const ACROSS = 14;
const ROWS = Math.ceil(GLYPHS / ACROSS);
/** Half the width of the pen's line, in the font's units, at a weight of 1. */
const PEN = 0.78;

/** A cell is sampled at 4 by 8 points, both when a glyph is measured and when a picture is. */
export const SAMPLES = { across: 4, down: 8 };
const COUNT = SAMPLES.across * SAMPLES.down;
/** Centres of the six regions, staggered as Alex Harri staggers them, and their radius. */
const REGIONS = [
  [1.05, 1.55],
  [2.95, 1.25],
  [1.05, 4.15],
  [2.95, 3.85],
  [1.05, 6.75],
  [2.95, 6.45],
] as const;
const RADIUS = 1.95;

/** Each sample's share of each region: the left column's three regions, then the right's. */
const shares = (side: 0 | 1) => {
  const weights = Array.from({ length: COUNT }, (_, sample) => {
    const x = (sample % SAMPLES.across) + 0.5;
    const y = Math.floor(sample / SAMPLES.across) + 0.5;
    return [0, 1, 2].map((row) => {
      const [middleX, middleY] = REGIONS[row * 2 + side]!;
      return Math.max(0, 1 - Math.hypot(x - middleX, y - middleY) / RADIUS);
    });
  });
  const totals = [0, 1, 2].map((row) => weights.reduce((sum, each) => sum + each[row]!, 0));
  return weights.map(([a, b, c]) => d.vec3f(a! / totals[0]!, b! / totals[1]!, c! / totals[2]!));
};
/** How much sample `i` counts towards the regions of the left and the right column. */
export const LEFT = tgpu.const(d.arrayOf(d.vec3f, COUNT), shares(0));
export const RIGHT = tgpu.const(d.arrayOf(d.vec3f, COUNT), shares(1));

/** Ink in the six regions of a cell, top to bottom in each column. */
export const Shape = d.struct({ left: d.vec3f, right: d.vec3f });

export type Glyphs = ReturnType<typeof createGlyphs>;

export function createGlyphs(root: TgpuRoot) {
  const { segments, ranges } = flatten();
  const lines = root.createReadonly(
    d.arrayOf(d.vec4f, segments.length),
    segments.map(([a, b, c, e]) => d.vec4f(a!, b!, c!, e!)),
  );
  const spans = root.createReadonly(
    d.arrayOf(d.vec2u, GLYPHS),
    ranges.map(([first, end]) => d.vec2u(first!, end!)),
  );
  const atlas = root
    .createTexture({ size: [TILE.width * ACROSS, TILE.height * ROWS], format: 'r16float' })
    .$usage('sampled', 'render');
  const distances = atlas.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const shapes = root.createBuffer(d.arrayOf(Shape, GLYPHS)).$usage('storage');
  const writable = shapes.as('mutable');

  const draw = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: tgpu.fragmentFn({ in: { at: d.builtin.position }, out: d.vec4f })(({ at }) => {
      'use gpu';
      const size = d.vec2f(TILE.width, TILE.height);
      const tile = std.floor(at.xy / size);
      const glyph = d.u32(tile.x + tile.y * ACROSS);
      if (glyph >= GLYPHS) return d.vec4f(9, 0, 0, 1);
      const point = ((at.xy - tile * size) / size) * d.vec2f(EM.width, EM.height);
      if (glyph === BLOCK) {
        const edge = std.abs(point - d.vec2f(EM.width, EM.height) / 2) - d.vec2f(4.6, 8.2) + PEN;
        return d.vec4f(std.max(edge.x, edge.y), 0, 0, 1);
      }
      let nearest = d.f32(9);
      const span = spans.$[glyph];
      for (let i = span.x; i < span.y; i++) {
        const line = lines.$[i];
        const along = line.zw - line.xy;
        const from = point - line.xy;
        const t = std.saturate(std.dot(from, along) / std.max(std.dot(along, along), 1e-6));
        nearest = std.min(nearest, std.length(from - along * t));
      }
      return d.vec4f(nearest, 0, 0, 1);
    }),
    targets: { format: 'r16float' },
  });

  const measure = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const glyph = gid.x;
      if (glyph >= GLYPHS) return;
      const corner = d.vec2u(glyph % ACROSS, std.intdiv(glyph, ACROSS));
      const first = corner * d.vec2u(TILE.width, TILE.height);
      const step = d.vec2u(TILE.width / SAMPLES.across, TILE.height / SAMPLES.down);
      let left = d.vec3f();
      let right = d.vec3f();
      for (let i = d.u32(0); i < COUNT; i++) {
        const sample = d.vec2u(i % SAMPLES.across, std.intdiv(i, SAMPLES.across));
        let ink = d.f32(0);
        for (let y = d.u32(0); y < step.y; y++) {
          for (let x = d.u32(0); x < step.x; x++) {
            const texel = first + sample * step + d.vec2u(x, y);
            const distance = std.textureLoad(distances.$, d.vec2i(texel), 0).x;
            ink += std.saturate((PEN - distance) * 4 + 0.5);
          }
        }
        ink /= d.f32(step.x * step.y);
        left += LEFT.$[i] * ink;
        right += RIGHT.$[i] * ink;
      }
      writable.$[glyph] = Shape({ left, right });
    }),
  });

  /** Each region's share of ink over the most any letter has there, so full light asks for it. */
  const level = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      let left = d.vec3f(1e-3);
      let right = d.vec3f(1e-3);
      for (let i = d.u32(0); i < BLOCK; i++) {
        left = std.max(left, writable.$[i].left);
        right = std.max(right, writable.$[i].right);
      }
      for (let i = d.u32(0); i < GLYPHS; i++) {
        writable.$[i] = Shape({
          left: writable.$[i].left / left,
          right: writable.$[i].right / right,
        });
      }
    }),
  });

  /**
   * How much of a pixel `glyph` covers at `cell`, 0 to 1 across its cell. `blur` is a pixel's size
   * in the font's units and `weight` thickens the pen.
   */
  const ink = tgpu.fn(
    [d.u32, d.vec2f, d.f32, d.f32],
    d.f32,
  )((glyph, cell, blur, weight) => {
    'use gpu';
    const size = d.vec2f(TILE.width, TILE.height);
    const corner = d.vec2f(d.f32(glyph % ACROSS), d.f32(std.intdiv(glyph, ACROSS)));
    const inside = std.clamp(cell * size, d.vec2f(0.5), size - 0.5);
    const uv = (corner * size + inside) / (size * d.vec2f(ACROSS, ROWS));
    const distance = std.textureSampleLevel(distances.$, smooth.$, uv, 0).x;
    return std.saturate((PEN * weight - distance) / std.max(blur, 0.2) + 0.5);
  });

  let measured = false;
  return {
    ink,
    /** Every glyph's ink by region, for kernels. */
    shapes: shapes.as('readonly'),
    /** Draws and measures the font, once, or again if that frame came to nothing. */
    bake(frame: Frame) {
      if (measured) return;
      measured = true;
      frame.onSettle((outcome) => {
        measured = outcome !== 'discarded';
      });
      const { encoder } = frame;
      draw.with(encoder).withColorAttachment({ view: atlas }).draw(3);
      measure.with(encoder).dispatchWorkgroups(Math.ceil(GLYPHS / 8));
      level.with(encoder).dispatchWorkgroups(1);
    },
  };
}

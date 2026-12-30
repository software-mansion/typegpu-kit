// The legends on the GPU: a distance field of every glyph to draw them from, and what each covers of
// the nine regions of a cap, to choose them by

import { images } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { LEGENDS, OWN, strokes } from './strokes.ts';

/** Regions along each side of a cap that shapes are compared in. */
export const SIDE = 3;
export const REGIONS = SIDE * SIDE;
export const Shape = d.arrayOf(d.f32, REGIONS);

/** Half the width of the strokes that shapes are measured with, from -1 to 1 across a cap. */
export const BOLD = 0.165;

const COUNT = LEGENDS.length;
const ATLAS = { across: 10, texels: 48, format: 'rgba8unorm' } as const;
const DOWN = Math.ceil(COUNT / ATLAS.across);
/** How far a glyph's tile reaches from its middle, and the longest distance it holds. */
const EXTENT = 1.3;
const FAR = 0.6;
/** Points along each side of a region that its coverage is measured at. */
const TAPS = 6;

export function createLegends(root: TgpuRoot) {
  const { segments, spans } = strokes();
  const lines = root.createReadonly(
    d.arrayOf(d.vec4f, segments.length),
    segments.map((s) => d.vec4f(...s)),
  );
  const ranges = root.createReadonly(
    d.arrayOf(d.vec2u, COUNT),
    spans.map((s) => d.vec2u(...s)),
  );
  const shapes = root.createMutable(d.arrayOf(Shape, COUNT));
  const atlas = root
    .createTexture({
      size: [ATLAS.across * ATLAS.texels, DOWN * ATLAS.texels],
      format: ATLAS.format,
    })
    .$usage('storage', 'sampled');
  const field = atlas.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** Distance from `p` to the middle of a glyph's strokes. */
  const strokeAt = (legend: number, p: d.v2f) => {
    'use gpu';
    const range = ranges.$[legend];
    let nearest = d.f32(9);
    for (let i = range.x; i < range.y; i++) {
      const line = lines.$[i];
      const way = line.zw - line.xy;
      const along = std.saturate(std.dot(p - line.xy, way) / (std.dot(way, way) + 1e-6));
      nearest = std.min(nearest, std.distance(p, line.xy + way * along));
    }
    return nearest;
  };

  const baking = images.baker(root, atlas, {
    texel: (uv) => {
      'use gpu';
      const tile = uv * d.vec2f(ATLAS.across, DOWN);
      const at = d.vec2u(tile);
      const legend = at.y * ATLAS.across + at.x;
      if (legend >= COUNT) return d.vec4f();
      const p = (std.fract(tile) * 2 - 1) * d.vec2f(EXTENT, -EXTENT);
      return d.vec4f(d.vec3f(strokeAt(legend, p) / FAR), 1);
    },
  });

  const measure = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    let most = d.f32(0);
    for (let legend = d.u32(0); legend < OWN; legend++) {
      for (let region = d.u32(0); region < REGIONS; region++) {
        const corner = d.vec2f(d.f32(region % SIDE), d.f32(std.intdiv(region, SIDE)));
        let covered = d.f32(0);
        for (let tap = d.u32(0); tap < TAPS * TAPS; tap++) {
          const inside = (d.vec2f(d.f32(tap % TAPS), d.f32(std.intdiv(tap, TAPS))) + 0.5) / TAPS;
          const p = ((corner + inside) / SIDE) * 2 - 1;
          covered += std.smoothstep(0.03, -0.03, strokeAt(legend, p * d.vec2f(1.1, -1.1)) - BOLD);
        }
        const share = covered / (TAPS * TAPS);
        shapes.$[legend][region] = share;
        most = std.max(most, share);
      }
    }
    // Over the most that any glyph covers of a region, so that shapes span the whole range
    for (let legend = d.u32(0); legend < OWN; legend++) {
      for (let region = d.u32(0); region < REGIONS; region++) {
        shapes.$[legend][region] = shapes.$[legend][region] / most;
      }
    }
  });
  const measuring = root.createComputePipeline({ compute: measure });

  return {
    /** How many legends, from the first, a cell may choose from. */
    choices: OWN,

    /** What a glyph covers of each region, row by row from the top left. */
    shapes: shapes.buffer.as('readonly'),

    /** Distance from `p`, from -1 to 1 across a cap's top, to the middle of a glyph's strokes. */
    distanceTo: (legend: number, p: d.v2f) => {
      'use gpu';
      const at = d.vec2f(d.f32(legend % ATLAS.across), d.f32(std.intdiv(legend, ATLAS.across)));
      const inside = std.clamp((p * d.vec2f(1, -1)) / EXTENT, d.vec2f(-0.96), d.vec2f(0.96));
      const uv = (at + inside * 0.5 + 0.5) / d.vec2f(ATLAS.across, DOWN);
      return std.textureSampleLevel(field.$, smooth.$, uv, 0).x * FAR;
    },

    /** Bakes the field and measures the shapes, once, in the open pass. */
    bake(pass: TgpuComputePass) {
      baking.record(pass);
      measuring.with(pass).dispatchWorkgroups(1);
    },
  };
}

export type Legends = ReturnType<typeof createLegends>;

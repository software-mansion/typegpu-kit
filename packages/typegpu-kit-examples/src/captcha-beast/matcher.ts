// Picks a character for every cell by shape: the ink of the source picture in six regions of the
// cell, sharpened against the regions around it, goes to the character whose own six lie nearest

import { bindings } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { AROUND, RADIUS, REGIONS, type Glyphs } from './glyphs.ts';
import { MOST_CELLS, TEXELS, type Board } from './layout.ts';
import type { Source } from './source.ts';

/** What a cell draws: the street, the cat, or the coloured parts of its face. */
export const LAYER = { street: 0, cat: 1, eye: 2, nose: 3 } as const;

export const Matching = d.struct({
  /** How much the darker side of an edge pushes the lighter one down. */
  edges: d.f32,
  /** How much a cell's own differences are widened. */
  contrast: d.f32,
  /** How much nearer another character must lie to replace the last one, against flicker. */
  hold: d.f32,
});

/** For each region, the regions outside the cell that border it. */
const BORDERS = [
  [0, 2, 1, 4],
  [1, 3, 0, 5],
  [4, 2, 6, 4],
  [5, 3, 7, 5],
  [8, 6, 9, 4],
  [9, 7, 8, 5],
] as const;
/** Taps on a ring around a region's middle. */
const RING = Array.from({ length: 6 }, (_, i) => {
  const angle = (i / 6) * Math.PI * 2;
  return d.vec2f(Math.cos(angle), Math.sin(angle)) as d.v2f;
});

export function createMatcher(
  root: TgpuRoot,
  board: TgpuUniform<typeof Board>,
  glyphs: Glyphs,
  source: Source['inks'],
) {
  /** A character's index, its layer from bit 8 and its ink from bit 16. */
  const cells = root.createMutable(d.arrayOf(d.u32, MOST_CELLS));
  const settings = root.createUniform(Matching);
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const shared = bindings.share(root, [source]);
  const texels = d.vec2f(TEXELS.across, TEXELS.down);

  const inkAt = (cell: d.v2f, at: d.v2f) => {
    'use gpu';
    const size = d.vec2f(std.textureDimensions(source.$));
    const middle = (cell + at) * texels;
    let sum = std.textureSampleLevel(source.$, sampler.$, middle / size, 0) * 1.5;
    for (const way of tgpu.unroll(RING)) {
      const near = (middle + way * (RADIUS * TEXELS.across * 0.72)) / size;
      sum += std.textureSampleLevel(source.$, sampler.$, near, 0);
    }
    return sum / 7.5;
  };

  const match = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const count = board.$.cells;
    if (gid.x >= count.x || gid.y >= count.y) {
      return;
    }
    const cell = d.vec2f(gid.xy);
    const index = gid.y * count.x + gid.x;

    const inside = d.arrayOf(d.vec4f, 6)();
    let total = d.vec4f();
    for (const i of tgpu.unroll(std.range(6))) {
      inside[i] = inkAt(cell, d.vec2f(REGIONS[i]![0], REGIONS[i]![1]));
      total += inside[i]! / 6;
    }

    // One thing owns a cell, so that the cat's outline is never blurred by the street behind it
    let owner = d.vec4f(1, 0, 0, 0);
    let layer = d.u32(LAYER.street);
    if (total.w > 0.16) {
      owner = d.vec4f(0, 1, 0, 0);
      layer = LAYER.cat;
      if (total.z > 0.3 && total.z > total.y) {
        owner = d.vec4f(0, 0, 1, 0);
        layer = LAYER.eye;
      }
    }

    const ink = d.arrayOf(d.f32, 6)();
    for (const i of tgpu.unroll(std.range(6))) {
      ink[i] = std.dot(inside[i]!, owner);
    }
    const around = d.arrayOf(d.f32, 10)();
    for (const i of tgpu.unroll(std.range(10))) {
      around[i] = std.dot(inkAt(cell, d.vec2f(AROUND[i]![0], AROUND[i]![1])), owner);
    }

    let most = d.f32(1e-4);
    for (const i of tgpu.unroll(std.range(6))) {
      const beside = std.max(
        around[BORDERS[i]![0]]!,
        around[BORDERS[i]![1]]!,
        around[BORDERS[i]![2]]!,
        around[BORDERS[i]![3]]!,
      );
      const peak = std.max(ink[i]!, beside, 1e-4);
      ink[i] = std.pow(ink[i]! / peak, settings.$.edges) * peak;
      most = std.max(most, ink[i]!);
    }
    for (const i of tgpu.unroll(std.range(6))) {
      ink[i] = std.pow(ink[i]! / most, settings.$.contrast) * most;
    }

    const upper = d.vec3f(ink[0]!, ink[1]!, ink[2]!);
    const lower = d.vec3f(ink[3]!, ink[4]!, ink[5]!);
    const last = cells.$[index]! & 0xff;
    let best = d.u32(0);
    let nearest = d.f32(1e9);
    for (let k = d.u32(0); k < glyphs.count; k++) {
      const shape = glyphs.table.$[k]!;
      const above = shape.upper - upper;
      const below = shape.lower - lower;
      let off = std.dot(above, above) + std.dot(below, below);
      if (k === last) {
        off -= settings.$.hold;
      }
      if (off < nearest) {
        nearest = off;
        best = k;
      }
    }
    cells.$[index] = best | (layer << 8) | (d.u32(std.saturate(most) * 255) << 16);
  });

  const pipeline = root.pipe(shared.inject()).createComputePipeline({ compute: match });

  return {
    cells: cells.buffer.as('readonly'),
    settings,
    record(pass: TgpuComputePass, across: number, down: number) {
      pass.setPipeline(pipeline);
      shared.bind(pass);
      pass.dispatchWorkgroups(Math.ceil(across / 8), Math.ceil(down / 8));
    },
  };
}

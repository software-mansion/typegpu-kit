// Sets the picture in type: for each cell, the character whose shape is nearest to what the cell
// shows, found by comparing how much ink lies in each of 15 regions rather than how bright it is

import { bindings, frames, type cameras, type Frame } from '@typegpu/kit';
import type { Target } from '@typegpu/kit/targets';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuReadonly, type TgpuRoot } from 'typegpu';
import { coverages, REGIONS, SAMPLES } from './glyphs.ts';
import { BOX, Box, SHOWS } from './towers.ts';

/** The most cells a picture is set in. */
export const CELLS = 1 << 16;
const COUNT = REGIONS.x * REGIONS.y;
const GROUP = 8;
/** Ink the regions of a cell may differ by for it to count as one tone. */
const EVEN = 0.16;

export const Grid = d.struct({
  /** A cell's size and the first one's top left, in pixels of the surface, and that surface. */
  cell: d.vec2f,
  origin: d.vec2f,
  size: d.vec2f,
  count: d.vec2u,
  /** How far shapes are sharpened, from 1 for not at all. */
  contrast: d.f32,
  /** How strongly a letter that stands on the spot is preferred to its look-alikes, 0 to 1. */
  exact: d.f32,
  /** 1 to pick characters by brightness alone, as ASCII art without shapes does. */
  plain: d.u32,
});

/** What a cell shows: ink by region, the colour, and what stands there. */
const Seen = d.struct({
  ink: d.arrayOf(d.vec4f, 4),
  color: d.vec3f,
  shows: d.u32,
});

/** A character, how bold it is set, and its linear colour. */
export const Cell = d.struct({ color: d.vec3f, glyph: d.u32, weight: d.f32 });

export function createMatcher(
  root: TgpuRoot,
  picture: {
    readonly color: Target<{ format: 'rgba16float'; sampled: true }>;
    readonly shows: Target<{ format: 'r32uint'; sampled: true }>;
  },
  options: {
    /** Characters the source is written in, the only ones it may be drawn with. */
    readonly characters: ReadonlySet<number>;
    readonly boxes: TgpuReadonly<d.WgslArray<typeof Box>>;
    /** Every building's word, one after another. */
    readonly letters: TgpuReadonly<d.WgslArray<d.U32>>;
    readonly camera: cameras.View;
    /** Where a building's corner is in clip space, for its words to stay on its walls. */
    readonly cornerAt: (box: number) => d.v4f;
  },
) {
  const { characters, boxes, letters, camera, cornerAt } = options;
  const grid = root.createUniform(Grid);
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  // The fullest region of any character counts as all ink, so white is set in the densest ones
  const shapes = coverages();
  const fullest = Math.max(...shapes.map((shape) => Math.max(...shape)));
  const usable = shapes
    .map((shape, glyph) => ({ shape, glyph }))
    .filter(({ glyph }) => glyph === 0 || characters.has(glyph));
  const Glyph = d.struct({ ink: d.arrayOf(d.vec4f, 4), glyph: d.u32, mean: d.f32 });
  const glyphs = root.createReadonly(
    d.arrayOf(Glyph, usable.length),
    usable.map(({ shape, glyph }) => ({
      ink: [0, 4, 8, 12].map((i) =>
        d.vec4f(
          shape[i]! / fullest,
          shape[i + 1]! / fullest,
          shape[i + 2]! / fullest,
          shape[i + 3]! / fullest,
        ),
      ),
      glyph,
      mean: shape.reduce((sum, ink) => sum + ink, 0) / COUNT / fullest,
    })),
  );

  const seen = root.createMutable(d.arrayOf(Seen, CELLS));
  const cells = root.createMutable(d.arrayOf(Cell, CELLS));

  const look = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const g = grid.$;
    if (gid.x >= g.count.x || gid.y >= g.count.y) return;
    const index = gid.x + gid.y * g.count.x;
    if (index >= CELLS) return;

    const corner = g.origin + d.vec2f(gid.xy) * g.cell;
    const ink = d.arrayOf(d.vec4f, 4)();
    let color = d.vec3f(0);
    let weight = d.f32(0);
    const each = 1 / ((SAMPLES.x / REGIONS.x) * (SAMPLES.y / REGIONS.y));
    for (let y = d.u32(0); y < SAMPLES.y; y++) {
      for (let x = d.u32(0); x < SAMPLES.x; x++) {
        const at = (d.vec2f(d.f32(x), d.f32(y)) + 0.5) / d.vec2f(SAMPLES.x, SAMPLES.y);
        const uv = (corner + at * g.cell) / g.size;
        const texel = std.textureSampleLevel(picture.color.$, linear.$, uv, 0);
        const tone = std.saturate(texel.w);
        const region =
          std.intdiv(x * REGIONS.x, SAMPLES.x) + std.intdiv(y * REGIONS.y, SAMPLES.y) * REGIONS.x;
        ink[region >>> 2]![region & 3]! += tone * each;
        color += texel.rgb * (tone + 0.01);
        weight += tone + 0.01;
      }
    }
    const size = d.vec2f(std.textureDimensions(picture.shows.$));
    const middle = ((corner + g.cell * 0.5) / g.size) * size;
    const inside = std.clamp(middle, d.vec2f(0), size - 1);
    const shows = std.textureLoad(picture.shows.$, d.vec2u(inside), 0).x;
    seen.$[index] = Seen({ ink, color: color / weight, shows });
  });

  /** Ink of a region of the whole picture, counted from its top left. */
  const inkAt = (x: number, y: number) => {
    'use gpu';
    const most = d.vec2i(grid.$.count) * d.vec2i(REGIONS.x, REGIONS.y) - 1;
    const at = d.vec2u(std.clamp(d.vec2i(x, y), d.vec2i(0), most));
    const size = d.vec2u(REGIONS.x, REGIONS.y);
    const cell = at / size;
    const inner = at - cell * size;
    const region = inner.x + inner.y * REGIONS.x;
    const index = std.min(cell.x + cell.y * grid.$.count.x, CELLS - 1);
    return seen.$[index]!.ink[region >>> 2]![region & 3]!;
  };

  const match = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const g = grid.$;
    if (gid.x >= g.count.x || gid.y >= g.count.y) return;
    const index = gid.x + gid.y * g.count.x;
    if (index >= CELLS) return;

    const own = d.arrayOf(d.f32, COUNT)();
    let most = d.f32(0);
    let fewest = d.f32(1);
    let total = d.f32(0);
    for (let r = d.u32(0); r < COUNT; r++) {
      own[r] = seen.$[index]!.ink[r >>> 2]![r & 3]!;
      most = std.max(most, own[r]!);
      fewest = std.min(fewest, own[r]!);
      total += own[r]!;
    }
    const mean = total / COUNT;

    const shows = seen.$[index]!.shows;
    const box = shows & 0x1fff;
    const standing = (shows >>> SHOWS.glyph) & 0x7f;
    const roof = (shows & SHOWS.letter) !== 0;
    let word = d.vec3u(0);
    if (box > 0) word = d.vec3u(boxes.$[box - 1]!.letters);

    let wall = d.u32(0);
    if (box > 0) wall = boxes.$[box - 1]!.kind;

    let best = d.u32(0);
    let least = d.f32(1e9);
    if (g.exact > 0.99 && roof) {
      // The map lies flat: its letters are the page's own
      best = standing;
    } else if (g.plain === 1) {
      for (let i = d.u32(0); i < usable.length; i++) {
        const far = std.abs(mean - glyphs.$[i]!.mean);
        if (far < least) {
          least = far;
          best = glyphs.$[i]!.glyph;
        }
      }
    } else if (box > 0 && !roof && wall < BOX.car && most - fewest < EVEN && mean > 0.05) {
      // Where a wall is all one tone no shape fits better than another, so it is set in its word,
      // written over and over
      const from = boxes.$[box - 1];
      const long = d.i32(from.high.x - from.low.x + 0.5);
      const corner = cornerAt(box - 1);
      let begins = d.vec2i(0);
      if (corner.w > 0.01) {
        const place = (corner.xy / corner.w) * d.vec2f(0.5, -0.5) + 0.5;
        begins = d.vec2i(std.floor((place * g.size - g.origin) / g.cell));
      }
      const off = d.vec2i(gid.xy) - begins;
      const letter = (((off.x + off.y * 2) % long) + long) % long;
      best = letters.$[from.text + d.u32(letter)]!;
    } else if (most > 0.004) {
      // Contrast twice over: against the brightest region of the cell, and against the brightest one
      // next to each, in this cell or the next, so an edge that only grazes a cell still shapes it
      const shape = d.arrayOf(d.vec4f, 4)();
      for (let r = d.u32(0); r < COUNT; r++) {
        const x = d.i32(gid.x * REGIONS.x + (r % REGIONS.x));
        const y = d.i32(gid.y * REGIONS.y + std.intdiv(r, REGIONS.x));
        let beside = std.max(inkAt(x - 1, y), inkAt(x + 1, y));
        beside = std.max(beside, std.max(inkAt(x, y - 1), inkAt(x, y + 1)));
        let ink = own[r]!;
        if (most > 0.001) {
          ink = std.pow(ink / most, g.contrast) * most;
        }
        if (beside > ink && beside > 0.001) {
          ink = std.pow(ink / beside, 1 + (g.contrast - 1) * 0.5) * beside;
        }
        shape[r >>> 2]![r & 3] = ink;
      }

      for (let i = d.u32(0); i < usable.length; i++) {
        let far = d.f32(0);
        for (let k = d.u32(0); k < 4; k++) {
          const off = shape[k]! - glyphs.$[i]!.ink[k]!;
          far += std.dot(off, off);
        }
        const glyph = glyphs.$[i]!.glyph;
        // A building is set in the letters of its own word where they fit nearly as well
        const bit = (word[glyph >>> 5]! >>> (glyph & 31)) & 1;
        if (bit === 1) far *= 0.62;
        if (glyph === standing && standing > 0) {
          far *= std.select(d.f32(0.75), 1 - g.exact, roof);
        }
        if (far < least) {
          least = far;
          best = glyph;
        }
      }
    }

    cells.$[index] = Cell({
      color: d.vec3f(seen.$[index]!.color),
      glyph: best,
      weight: std.saturate(std.max(most * 0.75, mean * 1.6)),
    });
  });

  const shared = bindings.share(root, [picture.color, picture.shows]);
  const looking = root.pipe(shared.inject()).createComputePipeline({ compute: look });
  const matching = root.pipe(camera.inject()).createComputePipeline({ compute: match });

  return {
    grid,
    cells: cells.buffer.as('readonly'),
    /** Sets the picture into a grid of `columns` by `rows` cells. */
    record(target: Frame | TgpuCommandEncoder, columns: number, rows: number) {
      const pass = frames.encoderOf(target).beginComputePass();
      shared.bind(pass);
      const [x, y] = [Math.ceil(columns / GROUP), Math.ceil(rows / GROUP)];
      for (const pipeline of [looking, matching]) {
        pass.setPipeline(pipeline);
        pass.dispatchWorkgroups(x, y);
      }
      pass.end();
    },
  };
}

export type Matcher = ReturnType<typeof createMatcher>;

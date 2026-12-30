// The fit: reads the 32 samples behind every cell and finds the character shaped like them, the ink
// to print it in and the paper to print it on

import { bindings, type Target } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { cast, GLYPHS, glyphOf, REGIONS, regionWeight, STROKE } from './strokes.ts';

/** Samples of the scene behind one cell, across and down. */
export const SAMPLES = { across: 4, down: 8 };
const COUNT = SAMPLES.across * SAMPLES.down;
/** The most cells a screen is cut into. */
export const CAPACITY = 1 << 16;

/** The characters the old donut was shaded with, darkest first. */
const RAMP = [...'.,-~:;=!*#$@'].map(glyphOf);
/** Characters that fit nearly anywhere, and would read as an error. */
const QUERY = glyphOf('?');
const QUOTE = glyphOf('"');
/** Lines of the terminal and characters in a line. */
export const TERMINAL = { lines: 3, length: 44, left: 3, top: 1 };

/** How the page looks on one side of the iris. */
export const Look = d.struct({ page: d.vec3f, classic: d.f32 });

/** The grid, the iris between two looks and how characters are fitted. */
export const Print = d.struct({
  /** A cell's size and the grid's top left corner, in pixels. */
  cell: d.vec2f,
  origin: d.vec2f,
  grid: d.vec2u,
  /** The iris, in pixels. */
  centre: d.vec2f,
  radius: d.f32,
  /** 1 to match shapes, 0 to match brightness alone. */
  shape: d.f32,
  inside: Look,
  outside: Look,
  /** Raises the contrast between the two sides of an edge. */
  crisp: d.f32,
  /** How much of the paper behind the characters is coloured, 0 for bare characters. */
  tint: d.f32,
  /** The headline's right, its top, how softly the picture ends round it, and how far it does. */
  caption: d.vec4f,
});

/** A printed cell: its glyph and stroke radius, and packed ink and paper with their opacity. */
export const Cell = d.struct({ glyph: d.u32, weight: d.f32, ink: d.u32, paper: d.u32 });

type Row = d.v4f;
/** A value per region, a row of the cell in each vector. */
const Shape = d.struct({ a: d.vec4f, b: d.vec4f, c: d.vec4f });

/** Regions' shares of each sample, twelve to a sample. */
const shares = () => {
  const table = Array.from({ length: REGIONS.count }, (_, k) => {
    const row = Array.from({ length: COUNT }, (__, i) =>
      regionWeight(
        k,
        ((i % SAMPLES.across) + 0.5) / SAMPLES.across,
        (Math.floor(i / SAMPLES.across) + 0.5) / SAMPLES.down,
      ),
    );
    const sum = row.reduce((a, b) => a + b);
    return row.map((one) => one / sum);
  });
  const of = (i: number, from: number): Row =>
    d.vec4f(table[from]![i]!, table[from + 1]![i]!, table[from + 2]![i]!, table[from + 3]![i]!);
  return Array.from({ length: COUNT }, (_, i) => Shape({ a: of(i, 0), b: of(i, 4), c: of(i, 8) }));
};
const SHARES = tgpu.const(d.arrayOf(Shape, COUNT), shares());
const RAMPS = tgpu.const(d.arrayOf(d.u32, RAMP.length), RAMP);

export function createFit(
  root: TgpuRoot,
  source: Target<{ format: 'rgba16float'; sampled: true }>,
) {
  const { atlas, coverage } = cast();
  const shapes = root.createReadonly(d.arrayOf(Shape, GLYPHS));
  shapes.buffer.write(coverage.buffer);
  const print = root.createUniform(Print);
  const cells = root.createMutable(d.arrayOf(Cell, CAPACITY));
  const terminal = root.createReadonly(d.arrayOf(d.u32, TERMINAL.lines * TERMINAL.length));
  const shared = bindings.share(root, [source]);

  const samples = tgpu.privateVar(d.arrayOf(d.vec4f, COUNT));

  /** The look a point of the screen has, in pixels. */
  const lookAt = (point: d.v2f) => {
    'use gpu';
    if (std.distance(point, print.$.centre) < print.$.radius) return Look(print.$.inside);
    return Look(print.$.outside);
  };

  /**
   * The glyph whose coverage is nearest `wanted`. The one printed last frame has a small lead, and
   * each cell its own favourites, by `taste`, so an even surface is not rows of one character.
   */
  const nearest = (wanted: d.InferGPU<typeof Shape>, last: number, cell: number, taste: number) => {
    'use gpu';
    let best = d.u32(0);
    let error = d.f32(1e9);
    for (let glyph = d.u32(0); glyph < GLYPHS; glyph++) {
      const shape = shapes.$[glyph];
      const a = shape.a - wanted.a;
      const b = shape.b - wanted.b;
      const c = shape.c - wanted.c;
      const dislike = d.f32((glyph * 193 + cell * 71) % 101) / 101;
      const common = std.select(d.f32(0), d.f32(0.1), glyph === QUERY || glyph === QUOTE);
      const off =
        std.dot(a, a) +
        std.dot(b, b) +
        std.dot(c, c) +
        dislike * taste +
        common -
        std.select(0, 0.05, glyph === last);
      if (off < error) {
        error = off;
        best = glyph;
      }
    }
    return d.vec2f(d.f32(best), error);
  };

  /** The paper under a surface of this colour: paler, in the same hue. */
  const paperOf = (color: d.v3f) => {
    'use gpu';
    return std.pow(std.max(color, d.vec3f(0.01)), d.vec3f(0.3 + 0.7 * print.$.tint));
  };

  const kernel = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const grid = print.$.grid;
    if (gid.x >= grid.x || gid.y >= grid.y) return;
    const index = gid.y * grid.x + gid.x;
    if (index >= CAPACITY) return;
    const from = gid.xy * d.vec2u(SAMPLES.across, SAMPLES.down);
    const look = lookAt(print.$.origin + (d.vec2f(gid.xy) + 0.5) * print.$.cell);
    const last = cells.$[index].glyph;

    // What is there: solid samples hold 1 plus how lit they are in w, shadows on the page below 1
    let solid = d.f32(0);
    let light = d.f32(0);
    let shade = d.f32(0);
    let vivid = d.f32(0);
    let mean = d.vec3f();
    for (let i = d.u32(0); i < COUNT; i++) {
      const at = from + d.vec2u(i % SAMPLES.across, std.intdiv(i, SAMPLES.across));
      const sample = std.textureLoad(source.$, at, 0);
      samples.$[i] = d.vec4f(sample);
      if (sample.w >= 1) {
        solid += 1;
        vivid = std.max(vivid, std.step(3, sample.w));
        light += sample.w - std.select(d.f32(1), d.f32(3), sample.w >= 3);
        mean += sample.xyz;
      } else {
        shade += sample.w;
      }
    }

    if (look.classic > 0.5) {
      let glyph = d.u32(0);
      // From the first whole cell on the screen
      const first = d.vec2u(std.ceil(std.max(print.$.origin * -1, d.vec2f()) / print.$.cell));
      const line = gid.y - first.y - TERMINAL.top;
      const column = gid.x - first.x - TERMINAL.left;
      if (line < TERMINAL.lines && column < TERMINAL.length) {
        glyph = terminal.$[line * TERMINAL.length + column];
      }
      // Typed characters are one more than their glyph, so a space keeps its cell as well
      if (glyph > 0) {
        glyph -= 1;
        vivid = 0;
      } else if (solid > COUNT / 3) {
        const level = std.saturate(light / solid) * (RAMP.length - 0.01);
        glyph = RAMPS.$[d.u32(level)];
      }
      // What pours in comes from the other side, in its own colour
      const inked = d.vec4f(std.mix(d.vec3f(0.9, 0.91, 0.88), mean / std.max(solid, 1), vivid), 1);
      const weight = STROKE.thin + 0.25 * vivid;
      cells.$[index] = Cell({ glyph, weight, ink: std.pack4x8unorm(inked), paper: 0 });
      return;
    }

    if (solid < 1) {
      // A shadow on the page is a tone, thinner towards its edge
      const tone = shade / COUNT;
      const ink = look.page * look.page * 0.86;
      let glyph = d.u32(0);
      if (tone > 0.06) {
        glyph = RAMPS.$[d.u32(std.saturate(tone) * (RAMP.length - 0.01))];
      }
      cells.$[index] = Cell({
        glyph,
        weight: STROKE.thin + 0.25 * tone,
        ink: std.pack4x8unorm(d.vec4f(ink, 1)),
        paper: 0,
      });
      return;
    }

    mean /= solid;
    const tone = light / solid;
    let ink = d.vec4f(mean, 1);
    let paper = d.vec4f(mean, 0);
    /** How sharp the edge in the cell is, against a cell of one colour. */
    let edge = d.f32(1);
    /** Where each side of the edge lies: a point, and the way across to the other. */
    let origin = d.vec3f();
    let across = d.vec3f();
    const silhouette = solid < COUNT - 1;

    if (!silhouette) {
      // The two colours furthest apart, then the middle of the samples nearer to each
      let far = d.f32(-1);
      let one = d.vec3f();
      for (let i = d.u32(0); i < COUNT; i++) {
        const away = std.distance(samples.$[i].xyz, mean);
        if (samples.$[i].w >= 1 && away > far) {
          far = away;
          one = d.vec3f(samples.$[i].xyz);
        }
      }
      far = -1;
      let other = d.vec3f();
      for (let i = d.u32(0); i < COUNT; i++) {
        const away = std.distance(samples.$[i].xyz, one);
        if (samples.$[i].w >= 1 && away > far) {
          far = away;
          other = d.vec3f(samples.$[i].xyz);
        }
      }
      let sumOne = d.vec4f();
      let sumOther = d.vec4f();
      for (let i = d.u32(0); i < COUNT; i++) {
        const color = samples.$[i].xyz;
        if (samples.$[i].w < 1) {
          continue;
        }
        if (std.distance(color, one) < std.distance(color, other)) {
          sumOne += d.vec4f(color, 1);
        } else {
          sumOther += d.vec4f(color, 1);
        }
      }
      if (sumOne.w > 0 && sumOther.w > 0) {
        one = sumOne.xyz / sumOne.w;
        other = sumOther.xyz / sumOther.w;
      }
      // The smaller side is the ink, as strokes cover less than half of any cell
      if (sumOne.w > sumOther.w) {
        const swap = d.vec3f(one);
        one = d.vec3f(other);
        other = d.vec3f(swap);
      }
      origin = d.vec3f(other);
      across = one - other;
      // An edge has its samples on two sides; a gradient has them in between
      let sides = d.f32(0);
      const span = std.max(std.dot(across, across), 1e-5);
      for (let i = d.u32(0); i < COUNT; i++) {
        const side = std.saturate(std.dot(samples.$[i].xyz - origin, across) / span);
        sides += std.abs(side - 0.5) * 2;
      }
      // Dark colours lie closer together
      const depth = 0.35 + 0.65 * std.max(mean.x, mean.y, mean.z);
      edge = std.smoothstep(0.14, 0.32, std.distance(one, other) / depth);
      edge *= std.smoothstep(0.62, 0.8, sides / COUNT) * print.$.shape;
      const deep = mean * mean * 0.45 + mean * 0.33;
      ink = d.vec4f(std.mix(deep, one * (0.55 + 0.45 * one), edge), 1);
      paper = d.vec4f(paperOf(std.mix(mean, other, edge)), 1);
    } else {
      ink = d.vec4f(mean * mean * 0.45 + mean * 0.4, 1);
      paper = d.vec4f(look.page, 0);
    }

    const reach = std.max(std.dot(across, across), 1e-5);
    let wanted = Shape();
    for (let i = d.u32(0); i < COUNT; i++) {
      const sample = samples.$[i];
      let there = std.select(d.f32(0), d.f32(1), sample.w >= 1);
      if (!silhouette) {
        there = std.saturate(std.dot(sample.xyz - origin, across) / reach);
      }
      const share = SHARES.$[i];
      wanted.a += share.a * there;
      wanted.b += share.b * there;
      wanted.c += share.c * there;
    }

    // Contrast: each region against the fullest of the cell, so an edge falls between characters
    // that commit to a side rather than on a grey one
    const most = std.max(
      std.max(
        std.max(wanted.a.x, wanted.a.y, wanted.a.z),
        std.max(wanted.a.w, wanted.b.x, wanted.b.y),
      ),
      std.max(
        std.max(wanted.b.z, wanted.b.w, wanted.c.x),
        std.max(wanted.c.y, wanted.c.z, wanted.c.w),
      ),
    );
    const sharpen = std.max(most, 0.01);
    const power = d.vec4f(print.$.crisp);
    wanted.a = std.pow(wanted.a / sharpen, power) * sharpen;
    wanted.b = std.pow(wanted.b / sharpen, power) * sharpen;
    wanted.c = std.pow(wanted.c / sharpen, power) * sharpen;

    // A cell of one colour is as full as it is lit, and still leans the way its light runs
    const flat = 0.95 - 0.6 * tone;
    const lean = 0.5 * print.$.shape;
    wanted.a = std.mix(flat + (wanted.a - 0.5) * lean, wanted.a, edge);
    wanted.b = std.mix(flat + (wanted.b - 0.5) * lean, wanted.b, edge);
    wanted.c = std.mix(flat + (wanted.c - 0.5) * lean, wanted.c, edge);
    if (print.$.shape < 0.5) {
      const even = std.select(flat, solid / COUNT, silhouette);
      wanted = Shape({ a: d.vec4f(even), b: d.vec4f(even), c: d.vec4f(even) });
    }

    let found = nearest(wanted, last, index, (1 - edge) * 0.16);
    if (edge > 0.5 && solid > COUNT * 0.55) {
      // The other way round, the page's own colour cutting into the donut's, when that fits better
      const inverse = Shape({ a: 1 - wanted.a, b: 1 - wanted.b, c: 1 - wanted.c });
      const turned = nearest(inverse, last, index, d.f32(0));
      if (turned.y < found.y * 0.75 && turned.x > 0) {
        found = d.vec2f(turned);
        const swap = d.vec4f(ink);
        ink = d.vec4f(paper);
        paper = d.vec4f(swap);
        ink.w = 1;
      }
    }
    cells.$[index] = Cell({
      glyph: d.u32(found.x),
      weight: STROKE.full,
      ink: std.pack4x8unorm(ink),
      paper: std.pack4x8unorm(paper),
    });
  });

  const pipeline = root.pipe(shared.inject()).createComputePipeline({ compute: kernel });

  return {
    atlas,
    print,
    /** Reads a printed cell. */
    cells: cells.buffer.as('readonly'),

    /** Sets what the terminal says, a string per line. */
    say(lines: readonly string[]) {
      const codes = new Uint32Array(TERMINAL.lines * TERMINAL.length);
      for (const [row, line] of lines.entries())
        for (let i = 0; i < Math.min(line.length, TERMINAL.length); i++)
          codes[row * TERMINAL.length + i] = glyphOf(line[i]!) + 1;
      terminal.buffer.write(codes.buffer);
    },

    /** Fits every cell of a grid this size. */
    prepare(pass: TgpuComputePass, columns: number, rows: number) {
      pass.setPipeline(pipeline);
      shared.bind(pass);
      pass.dispatchWorkgroups(Math.ceil(columns / 8), Math.ceil(rows / 8));
    },
  };
}

export type Fit = ReturnType<typeof createFit>;

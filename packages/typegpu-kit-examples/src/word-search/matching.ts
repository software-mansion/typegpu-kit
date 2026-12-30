// Who goes where: a parallel assignment of the page's own letters to the cells of the figures. No
// letter is made, copied or changed, so a cell that needs a V waits for one of the page's

import { randf } from '@typegpu/noise';
import type { Font, text } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Cell, CELL, CELL_EM, CELLS, COLUMNS, ROWS, type FiguresOf } from './figures.ts';
import { ALPHABET, CHARACTERS } from './letterforms.ts';
import { LETTERS, LOOSE, type Page } from './layout.ts';

/** Rounds of the assignment in a frame. */
const ROUNDS = 24;
/** Rounds in which letters step to a cell nearby, each reaching one cell further than the last. */
const SLIDES = 12;
/** How much worse than the best letter one may fit and still step over. */
const LOYAL = 2.6;
/**
 * `cell × STRIDE + shift` modulo `PRIME` gives each cell a letter of its own, which is what keeps two
 * cells from taking one letter at once. It holds while the prime is past the number of cells.
 */
export const PRIME = 9949;
const STRIDE = 3571;
/** Shape error a letter saves before two cells trade, more for each cell between them. */
const TRADE = { least: 0.45, far: 0.04 };

/** A letter as the page printed it. */
export const Printed = d.struct({
  at: d.vec2f,
  em: d.f32,
  glyph: d.u32,
  kind: d.u32,
  /** 1 while the word it belongs to has not been found: it may not leave. */
  kept: d.u32,
  /** Its place in the word found last, from 1, or 0. */
  turn: d.u32,
  /** 1 once its word is found: it is red from then on. */
  found: d.u32,
});

/** A letter's outline in the atlas, in em from its middle, and its ink in each region of a cell. */
export const Glyph = d.struct({
  plane: d.vec4f,
  uv: d.vec4f,
  a: d.vec4f,
  b: d.vec4f,
  c: d.vec4f,
  mean: d.f32,
  /** How much narrower it is set in a cell than on the page, so W fits where I does. */
  narrow: d.f32,
});

/** How much narrower than printed a letter `advance` em wide is set, to fit a cell. */
const narrowed = (advance: number, cell: d.v2f) =>
  Math.min((cell.x / CELL_EM) * (1.02 / advance), 1);

/** The share of ink in each region of a cell, three across and four down, for each letter. */
function coverages(drawer: text.Drawer, cell: d.v2f) {
  const found = new Map<string, number[]>();
  for (const character of ALPHABET) {
    const drawn = drawer.draw(character);
    const em = drawer.emSize;
    const regions = Array.from({ length: 12 }, () => 0);
    const narrow = narrowed(drawn.advance / em, cell);
    const [width, height] = [(cell.x / CELL_EM / narrow) * em, (cell.y / CELL_EM) * em];
    for (let y = 0; y < drawn.height; y++) {
      for (let x = 0; x < drawn.width; x++) {
        const across = (x + drawn.left - drawn.advance / 2) / width + 0.5;
        const down = (y - drawn.top + em / 2) / height + 0.5;
        const column = Math.floor(across * 3);
        const row = Math.floor(down * 4);
        if (column < 0 || column > 2 || row < 0 || row > 3) continue;
        regions[row * 3 + column]! += drawn.coverage[y * drawn.width + x]! / 255;
      }
    }
    found.set(
      character,
      regions.map((ink) => ink / ((width * height) / 12)),
    );
  }
  return found;
}

export function createMatching(
  root: TgpuRoot,
  font: Font,
  drawer: text.Drawer,
  figures: FiguresOf,
) {
  const glyphs = root.createReadonly(d.arrayOf(Glyph, CHARACTERS.length + 1));
  const inks = coverages(drawer, CELL);
  // As dark as the darkest letter makes any region
  const darkest = Math.max(...[...inks.values()].flat());
  const { width, height } = font.data.atlas;
  glyphs.write(
    Array.from({ length: CHARACTERS.length + 1 }, (_, i) => {
      const character = CHARACTERS[i];
      const data = character === undefined ? undefined : font.data.glyphs[character];
      const plane = data?.plane ?? [0, 0, 0, 0];
      const atlas = data?.atlas ?? [0, 0, 0, 0];
      const middle = (data?.advance ?? 0) / 2;
      const ink = (inks.get(character ?? '') ?? Array.from({ length: 12 }, () => 0)).map(
        (share) => share / darkest,
      );
      return {
        plane: d.vec4f(plane[0] - middle, plane[1] - 0.5, plane[2] - middle, plane[3] - 0.5),
        uv: d.vec4f(atlas[0] / width, atlas[1] / height, atlas[2] / width, atlas[3] / height),
        a: d.vec4f(ink[0]!, ink[1]!, ink[2]!, ink[3]!),
        b: d.vec4f(ink[4]!, ink[5]!, ink[6]!, ink[7]!),
        c: d.vec4f(ink[8]!, ink[9]!, ink[10]!, ink[11]!),
        mean: ink.reduce((sum, share) => sum + share, 0) / 12,
        narrow: narrowed(data?.advance ?? 1, CELL),
      };
    }),
  );

  const printed = root.createReadonly(d.arrayOf(Printed, LETTERS));
  /** The letter in each cell and the cell of each letter, one past the index, 0 for none. */
  const letterIn = root.createMutable(d.arrayOf(d.u32, CELLS));
  const cellOf = root.createMutable(d.arrayOf(d.u32, LETTERS));
  /** Numbers that change each frame, for the rounds to draw from. */
  const seed = root.createUniform(d.vec2f);
  const asked = figures.cells;
  const cells = asked.buffer.as('readonly');
  const layout = tgpu.bindGroupLayout({ round: { uniform: d.u32 } });
  const rounds = Array.from({ length: ROUNDS }, (_, i) =>
    root.createBindGroup(layout, { round: root.createUniform(d.u32, i) }),
  );

  /** How badly a glyph's ink fits what a cell asks for, region by region. */
  const misfit = (cell: d.Infer<typeof Cell>, index: number) => {
    'use gpu';
    const glyph = glyphs.$[index];
    // Ink spreads or starves to suit, so a shape counts for more than how dark it was cut
    const press = std.clamp(cell.want / std.max(glyph.mean, 0.01), 0.55, 1.35);
    const a = cell.a - glyph.a * press;
    const b = cell.b - glyph.b * press;
    const c = cell.c - glyph.c * press;
    return std.dot(a, a) + std.dot(b, b) + std.dot(c, c);
  };
  const misfitOf = (cell: d.Infer<typeof Cell>, letter: number) => {
    'use gpu';
    return misfit(cell, printed.$[letter].glyph);
  };

  /** Finds how near the alphabet comes to each cell's shape, to judge a letter by. */
  const judge = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= CELLS || asked.$[gid.x].want <= 0) return;
    const cell = Cell(asked.$[gid.x]);
    let best = d.f32(100);
    for (let i = d.u32(0); i < ALPHABET.length; i++) best = std.min(best, misfit(cell, i));
    asked.$[gid.x].best = best;
  });

  /**
   * Hands letters over where a figure moves: a cell that wants none gives its letter to an empty one
   * nearby, so ink flows along a leg rather than going home. Tiles strewn anew each round pair their
   * cells by mirroring, so no two cells claim a letter.
   */
  const slide = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= CELLS) return;
    // Cells that want a letter are only written here, by the one they are paired with
    if (cells.$[gid.x].want > 0) return;
    const own = letterIn.$[gid.x];
    if (own === 0) return;
    const slot = std.intdiv(gid.x, COLUMNS * ROWS);
    const at = gid.x % (COLUMNS * ROWS);
    const place = d.vec2i(d.i32(at % COLUMNS), d.i32(std.intdiv(at, COLUMNS)));
    randf.seed3(d.vec3f(seed.$.x, d.f32(layout.$.round) + 90.5, seed.$.y));
    const wide = 2 + std.intdiv(layout.$.round * 2, 3);
    const near = d.f32(wide);
    const tile = d.vec2i(d.i32(wide));
    const strewn = d.vec2i(d.i32(randf.sample() * near), d.i32(randf.sample() * near));
    const mirror = d.vec2i(d.i32(randf.sample() * near), d.i32(randf.sample() * near));
    const within = (place + strewn) % tile;
    const other = place - within + ((mirror - within + tile) % tile);
    if (other.x < 0 || other.y < 0 || other.x >= COLUMNS || other.y >= ROWS) return;
    const pair = slot * COLUMNS * ROWS + d.u32(other.y) * COLUMNS + d.u32(other.x);
    if (letterIn.$[pair] !== 0) return;
    const there = Cell(cells.$[pair]);
    if (there.want <= 0 || misfitOf(there, own - 1) > there.best + LOYAL) return;
    letterIn.$[pair] = own;
    letterIn.$[gid.x] = 0;
    cellOf.$[own - 1] = pair + 1;
  });

  /** Lets go of letters whose cells no longer want one. */
  const release = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= CELLS) return;
    const held = letterIn.$[gid.x];
    if (held === 0 || cells.$[gid.x].want > 0) return;
    cellOf.$[held - 1] = 0;
    letterIn.$[gid.x] = 0;
  });

  /** Offers each empty cell one letter of the page, a different one to each. */
  const recruit = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= CELLS || letterIn.$[gid.x] !== 0) return;
    const cell = Cell(cells.$[gid.x]);
    if (cell.want <= 0) return;
    randf.seed3(d.vec3f(seed.$.x, d.f32(layout.$.round), seed.$.y));
    const shift = d.u32(randf.sample() * PRIME);
    const letter = (gid.x * STRIDE + shift) % PRIME;
    if (letter >= LETTERS || cellOf.$[letter] !== 0) return;
    const print = Printed(printed.$[letter]);
    if (print.kind !== LOOSE || print.kept === 1) return;
    const figure = figures.poses.$[std.intdiv(gid.x, COLUMNS * ROWS)];
    randf.seed2(d.vec2f(d.f32(gid.x), seed.$.x + d.f32(layout.$.round)));
    // The word's own letters always go, into the thick of it
    if (print.turn > 0 && cell.want > 0.3) {
      letterIn.$[gid.x] = letter + 1;
      cellOf.$[letter] = gid.x + 1;
      return;
    }
    // The nearest answer first, so the page empties outward from the word
    const far = std.distance(print.at, figure.heart) / figure.reach;
    if (randf.sample() > std.exp(-far * far * far)) return;
    // Whatever has waited a while takes what there is
    const patience = std.min(figure.time, 2.5) * 0.35;
    // Outlines wait for a letter that fits, bulk takes most
    if (misfitOf(cell, letter) > cell.best + 0.35 + patience + 2.5 * randf.sample() ** 4) return;
    letterIn.$[gid.x] = letter + 1;
    cellOf.$[letter] = gid.x + 1;
  });

  /**
   * Pairs every cell with another by mirroring the grid about a random point, and trades their
   * letters where the two fit better the other way round.
   */
  const trade = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= CELLS) return;
    const slot = std.intdiv(gid.x, COLUMNS * ROWS);
    const at = gid.x % (COLUMNS * ROWS);
    const x = d.i32(at % COLUMNS);
    const y = d.i32(std.intdiv(at, COLUMNS));
    randf.seed3(d.vec3f(seed.$.y, d.f32(layout.$.round) + 40.5, seed.$.x));
    const mirror = d.vec2i(
      d.i32(randf.sample() * (2 * COLUMNS - 1)),
      d.i32(randf.sample() * (2 * ROWS - 1)),
    );
    const other = mirror - d.vec2i(x, y);
    if (other.x < 0 || other.y < 0 || other.x >= COLUMNS || other.y >= ROWS) return;
    const pair = slot * COLUMNS * ROWS + d.u32(other.y) * COLUMNS + d.u32(other.x);
    // The first of the two sees to both
    if (pair <= gid.x) return;
    const own = letterIn.$[gid.x];
    const their = letterIn.$[pair];
    if (own === 0 || their === 0) return;
    const here = Cell(cells.$[gid.x]);
    const there = Cell(cells.$[pair]);
    const saved =
      misfitOf(here, own - 1) +
      misfitOf(there, their - 1) -
      misfitOf(here, their - 1) -
      misfitOf(there, own - 1);
    const far = std.length(d.vec2f(other - d.vec2i(x, y)));
    if (saved < TRADE.least + TRADE.far * far) return;
    letterIn.$[gid.x] = their;
    letterIn.$[pair] = own;
    cellOf.$[their - 1] = gid.x + 1;
    cellOf.$[own - 1] = pair + 1;
  });

  const judging = root.createComputePipeline({ compute: judge });
  const sliding = root.createComputePipeline({ compute: slide });
  const releasing = root.createComputePipeline({ compute: release });
  const recruiting = root.createComputePipeline({ compute: recruit });
  const trading = root.createComputePipeline({ compute: trade });
  const groups = Math.ceil(CELLS / 64);
  let frames = 0;

  return {
    glyphs,
    printed,
    cellOf,
    letterIn,

    /** Sets where letters live, and which may leave. */
    print(page: Page, found: readonly boolean[], latest = -1) {
      printed.write(
        Array.from({ length: LETTERS }, (_, i) => {
          const letter = page.letters[i];
          if (!letter)
            return {
              at: d.vec2f(),
              em: 0,
              glyph: CHARACTERS.length,
              kind: 0,
              kept: 1,
              turn: 0,
              found: 0,
            };
          return {
            at: d.vec2f(letter.x, letter.y),
            em: letter.em,
            glyph: letter.glyph,
            kind: letter.kind,
            kept: letter.word >= 0 && !found[letter.word] ? 1 : 0,
            turn: letter.word === latest ? letter.turn : 0,
            found: found[letter.word] ? 1 : 0,
          };
        }),
      );
    },

    /** Forgets who went where, for a page whose letters are not the last one's. */
    clear() {
      letterIn.write(new Uint32Array(CELLS));
      cellOf.write(new Uint32Array(LETTERS));
    },

    /**
     * Finds letters for the cells the figures ask with now. Letters whose figure moved step over to
     * a cell nearby, the rest whose cell wants none go home, and then rounds of offers fill the
     * empty cells while trades improve the full ones.
     */
    prepare(pass: TgpuComputePass) {
      frames = (frames + 1) % 65521;
      seed.write(d.vec2f(frames * 0.618, (frames * 7919) % 1013));
      judging.with(pass).dispatchWorkgroups(groups);
      for (const round of rounds.slice(0, SLIDES)) {
        sliding.with(pass).with(round).dispatchWorkgroups(groups);
      }
      releasing.with(pass).dispatchWorkgroups(groups);
      for (const round of rounds) {
        recruiting.with(pass).with(round).dispatchWorkgroups(groups);
        trading.with(pass).with(round).dispatchWorkgroups(groups);
      }
    },
  };
}

export type Matching = ReturnType<typeof createMatching>;

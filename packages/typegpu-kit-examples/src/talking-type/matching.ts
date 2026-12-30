import { randf } from '@typegpu/noise';
import {
  d,
  std,
  tgpu,
  type SampledFlag,
  type TgpuComputePass,
  type TgpuMutable,
  type TgpuReadonly,
  type TgpuRoot,
  type TgpuTexture,
} from 'typegpu';
import { BLANK, CELL, CELLS, COLUMNS, KEPT, LETTER, REACH, REGIONS, ROWS } from './grid.ts';
import type { Shape } from './shapes.ts';
import { Flight, Letter, type Place } from './rows.ts';

const WORKERS = 256;
/** Pairs of cells each worker weighs in a round, and the rounds of a frame. */
const EACH = Math.ceil(CELLS / WORKERS);
const ROUNDS = 28;
/** Covered to this share, a cell wants a letter. */
const COVERED = 0.42;
/** What a letter in an empty cell costs, or a bare cell in the body. */
const FILL = 4.5;
/** What it costs to leave a cell, per em on the way, and the farthest that counts. */
const TRAVEL = 0.09;
const FARTHEST = 20;
/** What a swap has to gain, so that nothing trades places back and forth. */
const GAIN = 0.35;
/** What a bare cell costs more where the outline runs through it. */
const BARED = 2.5;
/** What the space between two words is worth, beside two letters that hold on to each other. */
const SPACE = 3;
/** Under this much edge a covered cell keeps the text as it was set. */
const PLAIN = 0.15;
/** How far round the eye there are no letters, in em. */
const SOCKET = 1.5;
/** How far to the side of a cell its neighbours' ink is felt, in em. */
const BESIDE = 0.34;

/** Where a region is read, in em from its middle. */
const TAPS = [
  [0, 0],
  [0.6, 0],
  [-0.6, 0],
  [0.3, 0.52],
  [-0.3, 0.52],
  [0.3, -0.52],
  [-0.3, -0.52],
].map(([x, y]) => d.vec2f(x! * REACH, y! * REACH));

/** How far apart neighbours trade: along a line, up and down, and across. */
const STRIDES = tgpu.const(d.arrayOf(d.u32), [
  1,
  COLUMNS,
  COLUMNS + 1,
  COLUMNS - 1,
  2,
  COLUMNS * 2,
]);

/** What is in a cell: its regions as in `Shape`, enhanced at edges, and how it is inked. */
export const Cell = d.struct({
  left: d.vec3f,
  cover: d.f32,
  right: d.vec3f,
  ink: d.f32,
  hue: d.f32,
  edge: d.f32,
  /** How far from the middle it is, 1 at the grid's top. */
  far: d.f32,
  /** Where it is on the page, in pixels. */
  at: d.vec2f,
});

/** What the matching weighs. */
export const Rule = d.struct({
  frame: d.u32,
  /** Characters of the answer, how many are letters, and how many cells they should cover. */
  length: d.u32,
  letters: d.u32,
  wanted: d.f32,
  /** How much shape counts at an edge, and keeping words together. */
  shape: d.f32,
  words: d.f32,
  contrast: d.f32,
  /** The characters of the phrase that stays together: its first, how many, and its row. */
  phrase: d.vec3u,
  /** How fast its size is fitted to the letters, per second: 0 while it turns round. */
  fit: d.f32,
  /** Seconds. */
  dt: d.f32,
});

export interface MatchingOptions {
  readonly picture: TgpuTexture<{ size: [number, number]; format: 'rgba8unorm' }> & SampledFlag;
  /** World units to em, which it eases until the creature covers as many cells as there are letters. */
  readonly scale: TgpuMutable<d.F32>;
  readonly shapes: TgpuReadonly<d.WgslArray<typeof Shape>>;
  readonly letters: TgpuReadonly<d.WgslArray<typeof Letter>>;
  readonly flights: TgpuReadonly<d.WgslArray<typeof Flight>>;
  /** Letters it can place. */
  readonly capacity: number;
  /** Where a cell is on the page, and the pixels of an em. */
  readonly placeOf: (cell: number, aside: number) => d.Infer<typeof Place>;
  readonly em: () => number;
  /** Where the creature's eye is on the page, or far off it. */
  readonly gazeAt: () => d.v2f;
}

/** Ink as the matching sees it: a lit part of the body still counts against bare paper. */
const weigh = (texel: d.v4f) => {
  'use gpu';
  return texel.w * 0.45 + texel.x * 0.55;
};

/**
 * Gives each cell of the creature the letter whose shape fits it best. There are only the letters of
 * the answer, so it is an assignment: pairs of cells trade what they hold when both are better off.
 */
export function createMatching(root: TgpuRoot, options: MatchingOptions) {
  const { shapes, letters, flights, capacity, placeOf, gazeAt, em } = options;
  const rule = root.createUniform(Rule);
  const { scale } = options;
  const covered = root.createMutable(d.atomic(d.u32));
  const cells = root.createMutable(d.arrayOf(Cell, CELLS));
  /** The letter in each cell, and the cell of each letter. */
  const held = root.createMutable(d.arrayOf(d.u32, CELLS));
  const places = root.createMutable(d.arrayOf(d.u32, capacity));
  /** The answer in reading order: a letter's row, or `BLANK` for a space. */
  const order = root.createReadonly(d.arrayOf(d.u32, capacity));

  /** What the body covers, a texel to a cell, for its shadow. */
  const coverage = root
    .createTexture({ size: [COLUMNS, ROWS], format: 'rgba8unorm' })
    .$usage('sampled', 'storage');
  const covers = coverage.createView(d.textureStorage2d('rgba8unorm'));
  const picture = options.picture.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const texelAt = (at: d.v2f) => {
    'use gpu';
    const uv = d.vec2f(at.x / (COLUMNS * CELL.x), at.y / (ROWS * CELL.y));
    return std.textureSampleLevel(picture.$, smooth.$, uv, 0);
  };
  /** The ink in a region round `at`, in em from the grid's corner. */
  const inkAt = (at: d.v2f) => {
    'use gpu';
    let sum = d.vec4f();
    for (const tap of tgpu.unroll(TAPS)) sum += texelAt(at + tap);
    return sum / TAPS.length;
  };

  const look = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= CELLS) return;
    const column = gid.x % COLUMNS;
    const row = std.intdiv(gid.x, COLUMNS);
    const middle = (d.vec2f(d.f32(column), d.f32(row)) + 0.5) * CELL;
    const inks = d.arrayOf(d.f32, 6)();
    let all = d.vec4f();
    let most = d.f32(0);
    let least = d.f32(1);
    for (const r of tgpu.unroll(std.range(6))) {
      const region = REGIONS[r]!;
      const at = middle + d.vec2f(region.x, -region.y);
      const texel = inkAt(at);
      all += texel / 6;
      const own = weigh(texel);
      // Ink just outside the cell pushes a fainter region further down, which sharpens outlines
      const side = std.sign(region.x) * BESIDE;
      const beside = weigh(texelAt(at + d.vec2f(side, 0)));
      const past = weigh(texelAt(at + d.vec2f(0, -std.sign(region.y) * BESIDE)));
      const around = std.max(own, beside, past);
      const sharp = around * std.pow(own / std.max(around, 1e-3), rule.$.contrast);
      inks[r] = sharp;
      most = std.max(most, sharp);
      least = std.min(least, sharp);
    }
    for (const r of tgpu.unroll(std.range(6))) {
      inks[r] = most * std.pow(inks[r]! / std.max(most, 1e-3), rule.$.contrast);
    }
    // A strand between two columns goes to the one that has more of it
    let cover = all.w;
    if (cover < 0.8) {
      const left = inkAt(middle - d.vec2f(CELL.x, 0)).w;
      const right = inkAt(middle + d.vec2f(CELL.x, 0)).w;
      const past = std.select(
        inkAt(middle + d.vec2f(CELL.x * 2, 0)).w,
        inkAt(middle - d.vec2f(CELL.x * 2, 0)).w,
        left > right,
      );
      if (std.max(left, right) > cover + 0.05 && past < 0.3) cover *= 0.3;
    }
    const place = placeOf(gid.x, 0);
    // Round the eye the body is bare
    if (std.distance(place.at, gazeAt()) < SOCKET * em()) cover = 0;
    const body = std.max(all.w, 1e-3);
    const off =
      (d.vec2f(d.f32(column), d.f32(row)) + 0.5) * CELL - d.vec2f(COLUMNS, ROWS) * CELL * 0.5;
    cells.$[gid.x] = Cell({
      left: d.vec3f(inks[0]!, inks[2]!, inks[4]!),
      cover,
      right: d.vec3f(inks[1]!, inks[3]!, inks[5]!),
      ink: all.x / body,
      hue: all.y / body,
      edge: most - least,
      far: std.length(off) / (ROWS * CELL.y * 0.5),
      at: place.at,
    });
    std.textureStore(covers.$, d.vec2u(column, row), d.vec4f(all.w, 0, 0, 1));
    if (cover > COVERED) std.atomicAdd(covered.$, 1);
  });

  const settle = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const cover = std.max(d.f32(std.atomicExchange(covered.$, 0)), 40);
    const wanted = std.sqrt(rule.$.wanted / cover);
    const eased = std.pow(std.clamp(wanted, 0.8, 1.25), std.min(rule.$.dt * rule.$.fit, 1));
    scale.$ = std.clamp(scale.$ * eased, 3, 24);
  });

  /** Sets the answer into the creature as text, line by line, before shape has a say. */
  const compose = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    // The phrase goes on the row nearest to its own that is wide enough, in the middle of it
    const phrase = rule.$.phrase;
    let room = d.u32(0);
    let run = d.i32(0);
    let best = d.f32(-1e6);
    let start = d.u32(0);
    for (let cell = d.u32(0); cell < CELLS; cell++) {
      held.$[cell] = BLANK;
      if (cell % COLUMNS === 0) run = 0;
      if (cells.$[cell].cover <= COVERED) {
        run = 0;
        continue;
      }
      room++;
      run++;
      const off = std.abs(d.f32(std.intdiv(cell, COLUMNS)) - d.f32(phrase.z));
      const fits = std.min(d.f32(run - d.i32(phrase.y)), 12) - off * 1.5;
      if (run >= d.i32(phrase.y) && fits >= best) {
        best = fits;
        start = cell - std.intdiv(d.u32(run) + phrase.y, 2) + 1;
      }
    }
    const kept = std.select(d.u32(0), phrase.y, best > -1e5);
    for (let k = d.u32(0); k < kept; k++) {
      const letter = order.$[phrase.x + k];
      held.$[start + k] = letter | KEPT;
      if (letter !== BLANK) places.$[letter] = start + k;
    }
    const spare = std.max(d.f32(room) - d.f32(rule.$.letters), 0);
    const share = std.min(spare / d.f32(rule.$.length - rule.$.letters + 1), 1);
    let owed = d.f32(0);
    let next = d.u32(0);
    for (let cell = d.u32(0); cell < CELLS; cell++) {
      if (next === phrase.x) next += kept;
      if ((held.$[cell] & KEPT) !== 0) continue;
      if (cells.$[cell].cover > COVERED && next < rule.$.length) {
        if (order.$[next] === BLANK) {
          owed += share;
          if (owed < 1) next++;
          else owed -= 1;
        }
        if (next === phrase.x) next += kept;
        if (next >= rule.$.length) continue;
        const letter = order.$[next];
        held.$[cell] = letter;
        if (letter !== BLANK) places.$[letter] = cell;
        next++;
      }
    }
    // The rest wait in the bare cells nearest the middle row, to be traded in
    for (let k = d.u32(0); k < CELLS; k++) {
      while (next < rule.$.length && order.$[next] === BLANK) next++;
      if (next === phrase.x) next += kept;
      if (next >= rule.$.length) break;
      const out = d.i32((k + 1) >>> 1) * std.select(d.i32(-1), d.i32(1), (k & 1) === 0);
      const cell = d.u32((d.i32(CELLS / 2) + out + CELLS) % CELLS);
      if (held.$[cell] !== BLANK || cells.$[cell].cover > COVERED) continue;
      held.$[cell] = order.$[next];
      places.$[order.$[next]] = cell;
      next++;
    }
  });

  const desk = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), CELLS));
  const at = (cell: number) => {
    'use gpu';
    return std.atomicLoad(desk.$[cell]) & LETTER;
  };

  /** What it costs that `cell` holds `letter` while `other` holds `its`. */
  const costOf = (letter: number, cell: number, other: number, its: number) => {
    'use gpu';
    const seen = cells.$[cell];
    const edge = 0.35 + rule.$.shape * seen.edge;
    const before = std.select(at(std.max(cell, 1) - 1), its, cell - 1 === other);
    const after = std.select(at(std.min(cell + 1, CELLS - 1)), its, cell + 1 === other);
    // Letters that follow each other in the answer hold on to each other, with the space of theirs
    const words = rule.$.words * std.saturate(1.2 - seen.edge);
    if (letter === BLANK) {
      const between = before !== BLANK && before + 1 === after && letters.$[before].ends === 1;
      const bare = std.dot(seen.left, seen.left) + std.dot(seen.right, seen.right);
      const empty =
        bare * edge * 0.5 + FILL * seen.cover * (0.8 + 0.2 * seen.ink) + BARED * seen.edge;
      return empty - std.select(d.f32(0), SPACE * words, between);
    }
    const shape = shapes.$[letters.$[letter].glyph];
    const left = shape.left - seen.left;
    const right = shape.right - seen.right;
    const away = std.distance(flights.$[letter].at, seen.at) / em();
    let cost = (std.dot(left, left) + std.dot(right, right)) * edge;
    cost += FILL * (1 - seen.cover) * (0.6 + seen.far);
    cost += TRAVEL * std.min(away, FARTHEST);
    if (before + 1 === letter && letters.$[before].ends === 0) cost -= words;
    if (after === letter + 1 && letters.$[letter].ends === 0) cost -= words;
    return cost;
  };

  const trade = tgpu.computeFn({
    workgroupSize: [WORKERS],
    in: { id: d.builtin.localInvocationIndex },
  })(({ id }) => {
    'use gpu';
    for (let k = d.u32(0); k < EACH; k++) {
      const cell = id + k * WORKERS;
      if (cell < CELLS) std.atomicStore(desk.$[cell], held.$[cell]);
    }
    std.workgroupBarrier();
    randf.seed(d.f32(rule.$.frame % 65521) + 0.5);
    for (let round = d.u32(0); round < ROUNDS; round++) {
      // Every worker draws the same numbers, so they agree on who pairs with whom
      const drawn = d.u32(randf.sample() * CELLS);
      const parity = d.u32(randf.sample() * 2);
      const near = round % 4 !== 3;
      const step = STRIDES.$[drawn % STRIDES.$.length]!;
      for (let k = d.u32(0); k < EACH; k++) {
        const cell = id + k * WORKERS;
        if (cell >= CELLS) continue;
        let other = (drawn + CELLS - cell) % CELLS;
        if (near) {
          // Blocks of `step` cells pair with the block after them
          if ((std.intdiv(cell, step) + parity) % 2 === 1) continue;
          other = cell + step;
          const apart = std.abs(d.i32(cell % COLUMNS) - d.i32(other % COLUMNS));
          if (other >= CELLS || apart > 3) continue;
        } else if (other <= cell) {
          continue;
        }
        const fixed = (std.atomicLoad(desk.$[cell]) | std.atomicLoad(desk.$[other])) & KEPT;
        const mine = at(cell);
        const theirs = at(other);
        if (mine === theirs || fixed !== 0) continue;
        // Inside the body it stays a text to read, and the outline is fitted by shape
        const edged = std.max(cells.$[cell].edge, cells.$[other].edge) > PLAIN;
        const full = std.min(cells.$[cell].cover, cells.$[other].cover) > COVERED;
        if (full && !edged) continue;
        const now = costOf(mine, cell, other, theirs) + costOf(theirs, other, cell, mine);
        const then = costOf(theirs, cell, other, mine) + costOf(mine, other, cell, theirs);
        if (then + GAIN < now) {
          std.atomicStore(desk.$[cell], theirs);
          std.atomicStore(desk.$[other], mine);
        }
      }
      std.workgroupBarrier();
    }
    for (let k = d.u32(0); k < EACH; k++) {
      const cell = id + k * WORKERS;
      if (cell >= CELLS) continue;
      const letter = at(cell);
      held.$[cell] = std.atomicLoad(desk.$[cell]);
      if (letter !== BLANK) places.$[letter] = cell;
    }
  });

  const pipelines = {
    look: root.createComputePipeline({ compute: look }),
    settle: root.createComputePipeline({ compute: settle }),
    compose: root.createComputePipeline({ compute: compose }),
    trade: root.createComputePipeline({ compute: trade }),
  };

  return {
    rule,
    cells,
    places,
    held,
    coverage,
    order,
    /** Samples the creature's cells, and eases its size. */
    look(pass: TgpuComputePass) {
      pipelines.look.with(pass).dispatchWorkgroups(Math.ceil(CELLS / 64));
      pipelines.settle.with(pass).dispatchWorkgroups(1);
    },
    /** Sets the answer into the creature line by line. */
    compose(pass: TgpuComputePass) {
      pipelines.compose.with(pass).dispatchWorkgroups(1);
    },
    /** Trades letters between cells. */
    trade(pass: TgpuComputePass) {
      pipelines.trade.with(pass).dispatchWorkgroups(1);
    },
  };
}

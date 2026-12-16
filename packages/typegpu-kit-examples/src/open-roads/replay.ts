// The collapse you see. The planner solves out of sight, as it has to clear and retry. Its answer
// is known by then, so this plays the solve again by the same rules: painted cells open to every
// tile that fits, narrow as their neighbours settle, and each takes its answer when its turn
// comes. Every cell always still holds its answer, so options only ever go and nothing is undone

import { pipelines } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Cell, DECIDED, UNKNOWN, type Collapse } from './collapse.ts';
import type { Grid } from './grid.ts';
import { STEEP, WET, type Ground } from './land.ts';
import { CHOSEN, type Plan } from './plan.ts';
import { both, countIn, either, has, only } from './options.ts';

/** Passes that the rivers take to run through the open cells, from the highest to the sea. */
export const RUNS = 14;
/** The height the first of them start from. */
const SOURCE_HEIGHT = 7;
/** Passes after which every cell takes its answer, whatever is around it. */
export const LASTS = 80;

/** What the map has published for a cell: the variant it ends up as, and for which stroke. */
interface Answers {
  readonly answerOf: (i: number) => number;
  readonly strokeOf: (i: number) => number;
}

const Play = d.struct({
  /** Passes played of this map. */
  played: d.f32,
  /** 1 while the planner works out what you chose, as the answers don't know of it yet. */
  asks: d.u32,
});

/** What `clearing` is in this wave for a cell of the heap you raised, which waits for you. */
export const HELD = 1;

export function createReplay(
  root: TgpuRoot,
  grid: Grid,
  wave: Collapse,
  land: Ground,
  plan: Plan,
  { answerOf, strokeOf }: Answers,
) {
  const copy = wave.another('replay cells');
  const play = root.createUniform(Play);
  const { tables, everyAt, holding } = wave;
  const { inside, indexOf, cellAt } = grid;

  const narrowed = copy.narrowed.as('readonly');
  const writing = copy.cells.as('mutable');
  const planned = plan.as('readonly');
  const take = grid.kernel('take answers', (i) => {
    'use gpu';
    const at = cellAt(i);
    let cell = Cell(narrowed.$[i]);
    const answer = answerOf(i);
    const asks = play.$.asks !== 0;
    const last = play.$.played >= LASTS;

    // Fresh paint opens a cell, and it waits for the plan that knows of the paint
    const waits = strokeOf(i) !== land.land.$[i].stroke;
    // The land decides first: what a river crosses, and what is too steep or wet to build on
    const site = land.sites.$[i];
    const due = (1 - std.saturate(site.level / SOURCE_HEIGHT)) * RUNS;
    let options = d.vec2u(cell.options);
    if (!waits && cell.entropy !== DECIDED && play.$.played >= due) {
      let fits = d.vec2u(tables.$.rivers[site.rivers]);
      if ((site.kind & d.u32(WET | STEEP)) !== 0) fits = both(fits, tables.$.plain);
      options = both(options, either(fits, only(answer)));
    }
    // What you chose is decided as soon as the rest of the map fits it
    const inHeap = cell.clearing === HELD && !last;
    const chosen = !asks && !inHeap && (planned.$[i] & d.u32(CHOSEN)) !== 0;
    if (waits || (!inHeap && !asks && !has(options, answer))) {
      cell = holding(cell, everyAt(at), UNKNOWN);
    } else if (countIn(options) < countIn(cell.options)) {
      cell = holding(cell, options, UNKNOWN);
    } else if (cell.entropy < DECIDED || last) {
      let least = !asks && !inHeap;
      for (let y = -1; y <= 1; y++) {
        for (let x = -1; x <= 1; x++) {
          const beside = at + d.vec2i(x, y);
          if (!inside(beside)) continue;
          const j = indexOf(beside);
          if (narrowed.$[j].clearing === HELD) continue;
          const other = narrowed.$[j].entropy;
          if (j !== i && (other < cell.entropy || (other === cell.entropy && j < i))) least = false;
        }
      }
      if (least || chosen || last) cell = holding(cell, only(answer), DECIDED);
    }
    if (!inHeap) cell.clearing = 0;
    writing.$[i] = Cell(cell);
  });

  const cells = copy.cells.as('readonly');

  return {
    play,
    buffer: copy.cells,
    /** The options a cell has left. */
    optionsAt: (i: number) => {
      'use gpu';
      return d.vec2u(cells.$[i].options);
    },
    /** Whether a cell has come to its answer. */
    decidedAt: (i: number) => {
      'use gpu';
      return cells.$[i].entropy === DECIDED && cells.$[i].clearing !== HELD;
    },
    /** Whether a cell is in the heap you raised. */
    heldAt: (i: number) => {
      'use gpu';
      return cells.$[i].clearing === HELD;
    },

    initAsync: () => pipelines.compile([take]),

    /** Plays `passes` of the solve. */
    step(pass: TgpuComputePass, passes: number) {
      for (let k = 0; k < passes; k++) {
        copy.narrow(pass);
        take.run(pass);
      }
    },

    reset: () => copy.cells.clear(),
    destroy: () => copy.destroy(),
  };
}

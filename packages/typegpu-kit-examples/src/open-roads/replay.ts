// The collapse you see: plays the solve again towards the planned answer so options only ever go

import { pipelines } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Cell, DECIDED, UNKNOWN, type Collapse } from './collapse.ts';
import { STEPS, type Grid } from './grid.ts';
import { STEEP, WET, type Ground } from './land.ts';
import { both, countIn, has, only } from './options.ts';
import { CHOSEN, type Plan } from './plan.ts';
import { SIDES } from './rules.ts';

export const RUNS = 14;
export const LASTS = 80;
export const HELD = 1;

interface Answers {
  readonly answerOf: (i: number) => number;
  readonly strokeOf: (i: number) => number;
}

const Play = d.struct({ played: d.f32, asks: d.u32 });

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
    const waits = strokeOf(i) !== land.land.$[i].stroke;
    const site = land.sites.$[i];
    const due = (1 - std.saturate(site.level / 7)) * RUNS;
    let options = d.vec2u(cell.options);
    if (!waits && cell.entropy !== DECIDED && play.$.played >= due) {
      let fits = d.vec2u(tables.$.rivers[site.rivers]);
      if ((site.kind & d.u32(WET | STEEP)) !== 0) fits = both(fits, tables.$.plain);
      const ans = only(answer);
      options = both(options, d.vec2u(fits.x | ans.x, fits.y | ans.y));
    }
    const inHeap = cell.clearing === HELD && !last;
    const chosen = !asks && !inHeap && (planned.$[i] & d.u32(CHOSEN)) !== 0;
    if (waits || (!inHeap && !asks && !has(options, answer))) {
      cell = holding(cell, everyAt(at), UNKNOWN);
    } else if (countIn(options) < countIn(cell.options)) {
      cell = holding(cell, options, UNKNOWN);
    } else if (cell.entropy < DECIDED || last) {
      let least = !asks && !inHeap;
      for (let s = d.u32(0); s < SIDES; s++) {
        const p = at + STEPS.$[s];
        if (!inside(p)) continue;
        const j = indexOf(p);
        const o = narrowed.$[j];
        if (
          o.clearing !== HELD &&
          (o.entropy < cell.entropy || (o.entropy === cell.entropy && j < i))
        ) {
          least = false;
        }
      }
      if (least || chosen || last) cell = holding(cell, only(answer), DECIDED);
    }
    if (!inHeap) cell.clearing = 0;
    writing.$[i] = Cell(cell);
  });

  return {
    play,
    cells: copy.cells.as('readonly'),
    buffer: copy.cells,

    initAsync: () => pipelines.compile([take]),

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

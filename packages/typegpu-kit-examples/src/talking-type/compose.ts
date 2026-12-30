import { d, std, tgpu, type TgpuMutable, type TgpuReadonly, type TgpuUniform } from 'typegpu';
import { BLANK, CELLS, COLUMNS, KEPT } from './grid.ts';
import type { Cell, Rule } from './matching.ts';

/** Covered to this share, a cell wants a letter. */
export const COVERED = 0.42;

export interface ComposeOptions {
  readonly rule: TgpuUniform<typeof Rule>;
  readonly cells: TgpuMutable<d.WgslArray<typeof Cell>>;
  readonly held: TgpuMutable<d.WgslArray<d.U32>>;
  readonly places: TgpuMutable<d.WgslArray<d.U32>>;
  /** The answer in reading order: a letter's row, or `BLANK` for a space. */
  readonly order: TgpuReadonly<d.WgslArray<d.U32>>;
}

/** The kernel that sets the answer into the creature as text, before shape has a say. */
export const createCompose = ({ rule, cells, held, places, order }: ComposeOptions) =>
  tgpu.computeFn({ workgroupSize: [1] })(() => {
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
      if (next === phrase.x) next += kept;
      while (next < rule.$.length && order.$[next] === BLANK) {
        next++;
        if (next === phrase.x) next += kept;
      }
      if (next >= rule.$.length) break;
      const out = d.i32((k + 1) >>> 1) * std.select(d.i32(-1), d.i32(1), (k & 1) === 0);
      const cell = d.u32((d.i32(CELLS / 2) + out + CELLS) % CELLS);
      if (held.$[cell] !== BLANK || cells.$[cell].cover > COVERED) continue;
      held.$[cell] = order.$[next];
      places.$[order.$[next]] = cell;
      next++;
    }
  });

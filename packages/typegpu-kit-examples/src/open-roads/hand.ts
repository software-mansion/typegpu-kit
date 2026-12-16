// The heaps you raise: tapping narrows the surrounding 7x7 patch in workgroup shared memory,
// hovering tries a card instantly, and taking or leaving hands the heap back to the planner

import { pipelines, readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { crosses, STEPS, type Grid } from './grid.ts';
import { WET, type Ground } from './land.ts';
import { CHOICE, CHOSEN, PINNED, RENEW, WILD } from './plan.ts';
import type { Planner } from './planner.ts';
import {
  BRIDGE_FIRST,
  DRY_COUNT,
  narrowEdge,
  RIVER_VARIANT,
  riverMask,
  roadsOf,
  SIDES,
  stateOf,
  VARIANTS,
} from './rules.ts';
import { deckOf, HELD, type Display } from './shown.ts';
import { TILE_NAMES, type TileName } from './tiles.ts';

export const HEAP_REACH = 3;
const PATCH = HEAP_REACH * 2 + 1;
const SHRUGS = 0.5;
const RAISE = 1;
const TAKE = 2;
const DROP = 3;
const TRY = 4;
const Act = d.struct({ kind: d.u32, card: d.u32 });

export interface Kind {
  readonly tile: TileName;
  readonly first: number;
  readonly count: number;
}

export const KINDS = TILE_NAMES.map((tile): Kind => ({
  tile,
  first: VARIANTS.findIndex((variant) => variant.tile === tile),
  count: VARIANTS.filter((variant) => variant.tile === tile).length,
}));

export interface Offer {
  readonly kind: number;
  readonly variant: number;
}

export function countOf(bits: number) {
  let count = 0;
  for (let left = bits; left !== 0; left &= left - 1) count++;
  return count;
}

const variantOfCpu = (state: number, rivers: number) =>
  rivers === 0 ? state : state === 0 ? RIVER_VARIANT[rivers] : BRIDGE_FIRST + (state === 2 ? 1 : 0);

export function deal(options: number, rivers: number, meets: number, turns: number): Offer[] {
  const open = new Set<number>();
  for (let st = 0; st < DRY_COUNT; st++) {
    if (((options >>> st) & 1) === 1) open.add(variantOfCpu(st, rivers));
  }
  const joins = (variant: number) => {
    const { roads } = VARIANTS[variant];
    return countOf(roads & meets) * 4 - countOf(roads & ~meets);
  };
  return KINDS.flatMap(({ first, count }, kind) => {
    const fitting = Array.from({ length: count }, (_, k) => first + k).filter((v) => open.has(v));
    if (fitting.length === 0) return [];
    const best = fitting.reduce((a, b) => (joins(b) > joins(a) ? b : a));
    return [{ kind, variant: fitting[(fitting.indexOf(best) + turns) % fitting.length] }];
  });
}

export function createHand(
  root: TgpuRoot,
  grid: Grid,
  land: Ground,
  planner: Planner,
  display: Display,
) {
  const { wave } = planner;
  const { inside, indexOf, cellAt } = grid;
  const aimed = land.aim.as('readonly');
  const shown = display.buffer.as('mutable');
  const choice = display.choice.as('mutable');
  const plan = planner.plan.as('mutable');
  const did = root.createUniform(Act);

  const isChosen = (j: number) => {
    'use gpu';
    return ((plan.$[j] | shown.$[j].asks) & d.u32(CHOSEN)) !== 0;
  };

  // One [7, 7] workgroup runs 8 passes of local WFC narrowing in shared memory in a single dispatch
  const opts = tgpu.workgroupVar(d.arrayOf(d.u32, PATCH * PATCH));
  const act = root
    .createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [PATCH, PATCH],
        in: { lid: d.builtin.localInvocationId },
      })(({ lid }) => {
        'use gpu';
        const dx = d.i32(lid.x) - HEAP_REACH;
        const dy = d.i32(lid.y) - HEAP_REACH;
        const idx = lid.y * PATCH + lid.x;
        const inCircle = dx * dx + dy * dy <= HEAP_REACH * HEAP_REACH + 1;
        const centre = dx === 0 && dy === 0;
        const was = d.u32(choice.$.cell);
        const kind = did.$.kind;
        const card = did.$.card;
        const oldMid = cellAt(std.max(was, 1) - 1);
        const aimedAt = d.vec2i(std.floor(aimed.$.now));
        const raising = kind === RAISE && aimed.$.on !== 0 && inside(aimedAt);
        const trying = kind === TRY && was !== 0;

        if (was !== 0 && kind !== TRY && inCircle) {
          const p = oldMid + d.vec2i(dx, dy);
          if (inside(p)) {
            const j = indexOf(p);
            const chosen = isChosen(j);
            if (kind === TAKE && centre) {
              const sides = roadsOf(card - 1);
              shown.$[j].next = card - 1;
              shown.$[j].options = d.u32(1) << stateOf(card - 1);
              shown.$[j].wait = 0;
              shown.$[j].asks = (card << CHOICE) | d.u32(PINNED | RENEW) | sides;
            } else if (!chosen || centre) {
              const keep = kind === TAKE && roadsOf(card - 1) === 0;
              if (!chosen) shown.$[j].asks = std.select(d.u32(RENEW | WILD), d.u32(RENEW), keep);
              if (shown.$[j].wait < 0) shown.$[j].wait = 0.01;
            }
          }
        }
        std.workgroupBarrier();

        const p = std.select(oldMid, aimedAt, raising) + d.vec2i(dx, dy);
        let myOpt = d.u32(1);
        let free = false;
        if ((raising || trying) && inside(p)) {
          const j = indexOf(p);
          const site = land.sites.$[j];
          const locked = !inCircle || (site.kind & WET) !== 0 || (isChosen(j) && !centre);
          if (locked) myOpt = d.u32(1) << stateOf(shown.$[j].next & 255);
          else if (trying && centre && card !== 0) myOpt = d.u32(1) << stateOf(card - 1);
          else {
            myOpt = wave.everyAt(p) & riverMask(site.rivers);
            free = true;
          }
        }
        opts.$[idx] = myOpt;

        for (let pass = d.u32(0); pass < 8; pass++) {
          std.workgroupBarrier();
          if (free) {
            if (lid.y > 0) myOpt = narrowEdge(myOpt, opts.$[idx - PATCH], d.u32(0));
            if (lid.x < PATCH - 1) myOpt = narrowEdge(myOpt, opts.$[idx + 1], d.u32(1));
            if (lid.y < PATCH - 1) myOpt = narrowEdge(myOpt, opts.$[idx + PATCH], d.u32(2));
            if (lid.x > 0) myOpt = narrowEdge(myOpt, opts.$[idx - 1], d.u32(3));
          }
          std.workgroupBarrier();
          opts.$[idx] = myOpt;
        }
        std.workgroupBarrier();

        if ((raising || trying) && inCircle && inside(p)) {
          const j = indexOf(p);
          if ((land.sites.$[j].kind & WET) === 0 && (!isChosen(j) || centre)) {
            shown.$[j].options = myOpt;
            shown.$[j].wait = HELD;
          }
        }
        if (centre) {
          if (trying) choice.$.tries = card;
          else if (raising) {
            let meets = d.u32(0);
            for (let s = d.u32(0); s < SIDES; s++) {
              const nb = aimedAt + STEPS.$[s];
              if (inside(nb) && crosses(roadsOf(shown.$[indexOf(nb)].next & 255), s ^ 2)) {
                meets = meets | (d.u32(1) << s);
              }
            }
            const j = indexOf(aimedAt);
            choice.$.options = myOpt;
            choice.$.rivers = shown.$[j].site.rivers;
            choice.$.meets = meets;
            choice.$.tries = 0;
            choice.$.cell = j + 1;
          } else {
            choice.$.cell = 0;
            choice.$.tries = 0;
          }
        }
      }),
    })
    .$name('raise a heap');

  const adopt = grid.kernel('plan what came down', (i) => {
    'use gpu';
    const asks = d.u32(shown.$[i].asks);
    if (asks !== 0) {
      plan.$[i] = asks;
      shown.$[i].asks = 0;
    }
  });

  const reader = readback.create(root, display.choice, { hz: 1000 });
  let acted = false;
  let raisedAt = 0;
  let next: { kind: number; card: number } | undefined;
  let tried = 0;
  let turns = 0;
  let took: number | undefined;
  const heard = () => !acted || reader.latest !== undefined;
  const opened = () => (heard() && reader.latest?.cell ? reader.latest : undefined);
  const busy = () => next !== undefined || !heard() || opened() !== undefined;

  return {
    initAsync: () => pipelines.compile([act, adopt]),

    get busy() {
      return busy();
    },

    get choice() {
      const choosing = opened();
      if (!choosing || (next && next.kind !== TRY)) return undefined;
      const { cell, options, rivers, meets } = choosing;
      const count = countOf(options);
      if (count < 2) return undefined;
      return { cell: cell - 1, high: deckOf(count), offers: deal(options, rivers, meets, turns) };
    },
    get took() {
      return took;
    },

    raise() {
      next = { kind: RAISE, card: 0 };
      took = undefined;
    },
    take(variant: number) {
      next = { kind: TAKE, card: variant + 1 };
      took = variant;
    },
    drop() {
      if (busy()) next = { kind: DROP, card: 0 };
    },
    try(variant?: number) {
      const card = variant === undefined ? 0 : variant + 1;
      if (!next && card !== tried && opened()) next = { kind: TRY, card };
    },
    turn() {
      turns++;
    },

    act(pass: TgpuComputePass, now: number) {
      const choosing = opened();
      if (choosing && now - raisedAt > SHRUGS && countOf(choosing.options) < 2)
        next ??= { kind: DROP, card: 0 };
      if (!next) return { changed: false, fell: false };
      const { kind, card } = next;
      const fell = kind !== TRY && (kind !== RAISE || choosing !== undefined || !heard());
      next = undefined;
      tried = kind === TRY ? card : 0;
      if (kind !== TRY) {
        reader.reset();
        acted = true;
        turns = 0;
        raisedAt = now;
      }
      did.write({ kind, card });
      display.reopen();
      pass.setPipeline(act);
      pass.dispatchWorkgroups(1);
      return { changed: true, fell };
    },

    plan: adopt.run,

    capture(frame: Frame) {
      if (busy()) reader.capture(frame);
    },

    reset() {
      reader.reset();
      next = undefined;
      took = undefined;
      acted = false;
      tried = 0;
    },

    destroy: () => reader.destroy(),
  };
}

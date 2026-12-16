// The heaps you raise: tapping puts surrounding tiles back to open options, hovering tries a card,
// and taking or leaving hands the heap back to the planner

import { pipelines, readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { DECIDED, UNKNOWN } from './collapse.ts';
import { crosses, STEPS, type Grid } from './grid.ts';
import { WET, type Ground } from './land.ts';
import { CHOICE, CHOSEN, PINNED, RENEW, WILD } from './plan.ts';
import type { Planner } from './planner.ts';
import { HELD } from './replay.ts';
import {
  BRIDGE_FIRST,
  DRY_COUNT,
  RIVER_VARIANT,
  riverMask,
  roadsOf,
  SIDES,
  stateOf,
  VARIANTS,
} from './rules.ts';
import { deckOf, type Display } from './shown.ts';
import { TILE_NAMES, type TileName } from './tiles.ts';

export const HEAP_REACH = 3;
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
  const cells = display.replay.buffer.as('mutable');
  const shown = display.buffer.as('mutable');
  const choice = display.choice.as('mutable');
  const plan = planner.plan.as('mutable');
  const did = root.createUniform(Act);

  const raise = (middle: d.v2i, card: number, state: number, asks: number) => {
    'use gpu';
    for (let y = -HEAP_REACH; y <= HEAP_REACH; y++) {
      for (let x = -HEAP_REACH; x <= HEAP_REACH; x++) {
        const p = middle + d.vec2i(x, y);
        if (x * x + y * y > HEAP_REACH * HEAP_REACH + 1 || !inside(p)) continue;
        const j = indexOf(p);
        const centre = x === 0 && y === 0;
        const chosen = ((plan.$[j] | shown.$[j].asks) & d.u32(CHOSEN)) !== 0;
        if (chosen && !centre) continue;
        if (asks !== 0 && !chosen) shown.$[j].asks = asks;
        const site = land.sites.$[j];
        if ((site.kind & WET) !== 0) continue;
        let opt = wave.everyAt(p) & riverMask(site.rivers);
        if (centre && card !== 0) opt = d.u32(1) << stateOf(card - 1);
        cells.$[j].options = opt;
        cells.$[j].entropy = UNKNOWN;
        cells.$[j].clearing = state;
      }
    }
  };

  const act = root
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        const was = d.u32(choice.$.cell);
        const card = did.$.card;
        const middle = cellAt(std.max(was, 1) - 1);
        if (did.$.kind === TRY) {
          if (was === 0) return;
          raise(middle, card, d.u32(HELD), d.u32(0));
          choice.$.tries = card;
          return;
        }
        choice.$.cell = 0;
        choice.$.tries = 0;
        if (was !== 0 && did.$.kind === TAKE) {
          const sides = roadsOf(card - 1);
          raise(middle, card, d.u32(0), std.select(d.u32(RENEW), d.u32(RENEW | WILD), sides !== 0));
          cells.$[was - 1].entropy = DECIDED;
          shown.$[was - 1].next = card - 1;
          shown.$[was - 1].asks = (card << CHOICE) | d.u32(PINNED | RENEW) | sides;
        } else if (was !== 0) raise(middle, d.u32(0), d.u32(0), d.u32(RENEW | WILD));
        if (did.$.kind !== RAISE) return;
        const at = d.vec2i(std.floor(aimed.$.now));
        if (aimed.$.on === 0 || !inside(at)) return;
        let meets = d.u32(0);
        for (let s = d.u32(0); s < SIDES; s++) {
          const p = at + STEPS.$[s];
          if (inside(p) && crosses(roadsOf(shown.$[indexOf(p)].next & 255), s ^ 2)) {
            meets = meets | (d.u32(1) << s);
          }
        }
        raise(at, d.u32(0), d.u32(HELD), d.u32(0));
        choice.$.options = 0;
        choice.$.meets = meets;
        choice.$.cell = indexOf(at) + 1;
      }),
    })
    .$name('raise a heap');

  const adopt = grid.kernel('plan what came down', (i) => {
    'use gpu';
    const asks = d.u32(shown.$[i].asks);
    if (asks !== 0) {
      plan.$[i] = asks;
      shown.$[i].asks = 0;
    } else if (
      ((cells.$[i].options >>> stateOf(shown.$[i].next & 255)) & 1) === 0 &&
      cells.$[i].clearing !== HELD
    ) {
      plan.$[i] = plan.$[i] | RENEW;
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

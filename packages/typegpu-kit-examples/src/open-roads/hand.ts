// The heaps you raise. A tap puts the tiles around a cell back to everything they could be, and they
// wait for you there. The cell in the middle takes the tile you choose, and as you try one the heap
// loses what would not fit around it. Once you take it, or leave, the heap comes down and the planner
// works out new tiles for it

import { pipelines, readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Cell, DECIDED, roadsOf, UNKNOWN, type Collapse } from './collapse.ts';
import { bitOf, crosses, opposite, STEPS, type Grid } from './grid.ts';
import { CHOICE, CHOSEN, PINNED, RENEW, WET, WILD, type Ground } from './land.ts';
import { has, only } from './options.ts';
import { HELD } from './replay.ts';
import type { Roads } from './roads.ts';
import { SIDES, type Rules } from './rules.ts';
import { deckOf, type Display } from './shown.ts';
import type { TileName } from './tiles.ts';

/** How far a heap reaches around its middle, in cells. */
export const REACH = 3;
/** Frames after which something you did that nothing is heard of is taken for done. */
const PATIENCE = 60;
/** Seconds a heap waits that has nothing to choose in its middle. */
const SHRUGS = 0.5;

/** What you did: raised a heap, took a tile, let the heap come down or tried a tile. */
const RAISE = 1;
const TAKE = 2;
const DROP = 3;
const TRY = 4;
const Act = d.struct({
  kind: d.u32,
  /** 1 more than the variant you took or try, or 0. */
  card: d.u32,
  /** How many acts there have been, with this one. A try is not counted. */
  acts: d.u32,
});

/** A tile in every way it can be turned: its variants follow each other from `first`. */
export interface Kind {
  readonly tile: TileName;
  readonly first: number;
  readonly count: number;
}

export function kindsOf({ variants }: Rules): Kind[] {
  return variants.flatMap(({ tile }, first) =>
    variants[first - 1]?.tile === tile
      ? []
      : [{ tile, first, count: variants.filter((variant) => variant.tile === tile).length }],
  );
}

/** A tile to choose: which of `kindsOf` it is, and how it is turned. */
export interface Offer {
  readonly kind: number;
  readonly variant: number;
}

/** How many bits are set. */
export function countOf(bits: number) {
  let count = 0;
  for (let left = bits; left !== 0; left &= left - 1) count++;
  return count;
}

/**
 * Returns what picks one tile of each kind among `options`, a set of variants. Each is turned as
 * meets the roads on the sides in `meets` best, and `turns` times on from there.
 */
export function dealerOf(rules: Rules) {
  const roads = roadsOf(rules);
  const kinds = kindsOf(rules);
  return ({ x, y }: { x: number; y: number }, meets: number, turns: number): Offer[] => {
    const open = (variant: number) => (((variant < 32 ? x : y) >>> (variant & 31)) & 1) === 1;
    /** More for each road it goes on with, and less for each it ends in the open. */
    const joins = (variant: number) =>
      countOf(roads[variant] & meets) * 4 - countOf(roads[variant] & ~meets);
    return kinds.flatMap(({ first, count }, kind) => {
      const fitting = Array.from({ length: count }, (_, k) => first + k).filter(open);
      if (fitting.length === 0) return [];
      const best = fitting.reduce((a, b) => (joins(b) > joins(a) ? b : a));
      return [{ kind, variant: fitting[(fitting.indexOf(best) + turns) % fitting.length] }];
    });
  };
}

/** Whether a cell that far from the middle is in its heap. */
const within = (x: number, y: number) => {
  'use gpu';
  return x * x + y * y <= REACH * REACH + 1;
};

export function createHand(
  root: TgpuRoot,
  grid: Grid,
  land: Ground,
  rules: Rules,
  wave: Collapse,
  display: Display,
  roads: Roads,
) {
  const { inside, indexOf, cellAt } = grid;
  const aimed = land.aim.as('readonly');
  const cells = display.replay.buffer.as('mutable');
  const shown = display.buffer.as('mutable');
  const choice = display.choice.as('mutable');
  const plan = land.plan.as('mutable');
  const did = root.createUniform(Act);
  const deal = dealerOf(rules);

  /**
   * Puts the cells around `middle` back to everything they could be, but for tiles you took, and
   * asks `asks` of the plan for them, unless that is 0. The middle has only `card` left, 1 more than
   * its variant, unless that is 0. `state` is `HELD` while the heap waits.
   */
  const raise = (middle: d.v2i, card: number, state: number, asks: number) => {
    'use gpu';
    for (let y = -REACH; y <= REACH; y++) {
      for (let x = -REACH; x <= REACH; x++) {
        const beside = middle + d.vec2i(x, y);
        if (!within(x, y) || !inside(beside)) continue;
        const j = indexOf(beside);
        const centre = x === 0 && y === 0;
        const yours = ((plan.$[j] | shown.$[j].asks) & d.u32(CHOSEN)) !== 0;
        if (yours && !centre) continue;
        if (asks !== 0 && !yours) shown.$[j].asks = asks;
        // Nothing but its bed fits in a lake
        if ((land.sites.$[j].kind & WET) !== 0) continue;
        let options = wave.everyAt(beside);
        if (centre && card !== 0) options = only(card - 1);
        const cell = wave.holding(cells.$[j], options, UNKNOWN);
        cell.clearing = state;
        cells.$[j] = Cell(cell);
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

        choice.$.acts = did.$.acts;
        choice.$.cell = 0;
        choice.$.tries = 0;
        if (was !== 0 && did.$.kind === TAKE) {
          // Roads spread from a road, and open ground stays open
          const sides = roads.$[card - 1].sides;
          raise(middle, card, d.u32(0), std.select(d.u32(RENEW), d.u32(RENEW | WILD), sides !== 0));
          cells.$[was - 1].entropy = DECIDED;
          shown.$[was - 1].next = card - 1;
          shown.$[was - 1].asks = (card << CHOICE) | d.u32(PINNED | RENEW) | sides;
        } else if (was !== 0) raise(middle, d.u32(0), d.u32(0), d.u32(RENEW | WILD));
        if (did.$.kind !== RAISE) return;

        const at = d.vec2i(std.floor(aimed.$.now));
        if (aimed.$.on === 0 || !inside(at)) return;
        let meets = d.u32(0);
        for (let side = d.u32(0); side < SIDES; side++) {
          const beside = at + STEPS.$[side];
          if (!inside(beside)) continue;
          const leaves = roads.$[shown.$[indexOf(beside)].next & 255].sides;
          if (crosses(leaves, opposite(side))) meets = meets | bitOf(side);
        }
        raise(at, d.u32(0), d.u32(HELD), d.u32(0));
        choice.$.options = d.vec2u();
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
      return;
    }
    // What has been ruled out can't stay
    const fits = has(cells.$[i].options, shown.$[i].next & 255);
    if (!fits && cells.$[i].clearing !== HELD) plan.$[i] = plan.$[i] | RENEW;
  });

  // What the GPU has made of it, a few frames late
  const reader = readback.create(root, display.choice, { hz: 1000 });
  let acts = 0;
  let waited = 0;
  let raisedAt = 0;
  let next: { kind: number; card: number } | undefined;
  let tried = 0;
  let turns = 0;
  let took: number | undefined;
  const heard = () => (reader.latest?.acts ?? 0) === acts;
  /** The cell you are choosing for, as far as is known. */
  const opened = () => (heard() && reader.latest?.cell ? reader.latest : undefined);
  const busy = () =>
    next !== undefined || (!heard() && waited < PATIENCE) || opened() !== undefined;
  const left = ({ options: { x, y } }: NonNullable<typeof reader.latest>) =>
    countOf(x) + countOf(y);

  return {
    initAsync: () => pipelines.compile([act, adopt]),

    /** Whether a heap waits for you, or may as far as is known. */
    get busy() {
      return busy();
    },

    /**
     * The index of the cell in the middle of the heap, how high its deck stands and the tiles for it,
     * or undefined with nothing to choose.
     */
    get choice() {
      const choosing = opened();
      if (!choosing || (next && next.kind !== TRY)) return undefined;
      const { cell, options, meets } = choosing;
      const count = left(choosing);
      if (count < 2) return undefined;
      return { cell: cell - 1, high: deckOf(count), offers: deal(options, meets, turns) };
    },
    /** The variant you took last, until you raise a heap again. */
    get took() {
      return took;
    },

    /** Raises a heap around the cell under the pointer, and lets the last one come down. */
    raise() {
      next = { kind: RAISE, card: 0 };
      took = undefined;
    },
    /** Takes a tile for the middle. */
    take(variant: number) {
      next = { kind: TAKE, card: variant + 1 };
      took = variant;
    },
    /** Lets the heap come down by chance. */
    drop() {
      if (busy()) next = { kind: DROP, card: 0 };
    },
    /** Shows what the heap would lose around a tile, or around none. */
    try(variant?: number) {
      const card = variant === undefined ? 0 : variant + 1;
      if (!next && card !== tried && opened()) next = { kind: TRY, card };
    },
    /** Turns every tile to choose on to the next way it fits. */
    turn() {
      turns++;
    },

    /**
     * Does what you did since the last frame. Returns whether the heap `changed`, and whether one
     * `fell`, which is for the planner to fill.
     */
    act(pass: TgpuComputePass, now: number) {
      waited++;
      const choosing = opened();
      // The land leaves no choice in a lake or on a cliff
      const shrugs = choosing && now - raisedAt > SHRUGS && left(choosing) < 2;
      if (shrugs) next ??= { kind: DROP, card: 0 };
      if (!next) return { changed: false, fell: false };
      const { kind, card } = next;
      const fell = kind !== TRY && (kind !== RAISE || choosing !== undefined || !heard());
      next = undefined;
      tried = kind === TRY ? card : 0;
      if (kind !== TRY) {
        acts++;
        waited = 0;
        turns = 0;
        raisedAt = now;
      }
      did.write({ kind, card, acts });
      display.reopen();
      pass.setPipeline(act);
      pass.dispatchWorkgroups(1);
      return { changed: true, fell };
    },

    /** Writes what came down since the last plan into the next one. */
    plan: adopt.run,

    /** Reads back what there is to choose from, after the frame's compute pass. */
    capture(frame: Frame) {
      if (busy()) reader.capture(frame);
    },

    /** Forgets the heap, as the display has. */
    reset() {
      reader.reset();
      next = undefined;
      took = undefined;
      acts = 0;
      tried = 0;
    },

    destroy: () => reader.destroy(),
  };
}

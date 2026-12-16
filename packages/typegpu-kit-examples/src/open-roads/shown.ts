// What the map shows. Once the solver and the links are done, each cell learns its tile, and the
// replay of the solve says when it takes it. Until then the cell is a deck of cards, one for every
// tile it may still get, with a guess on top. The guess turns over when it is ruled out, the deck
// shrinks as options go, and the last card lands as the ground

import { pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Collapse } from './collapse.ts';
import { bitOf, CELLS, crosses, opposite, STEPS, type Grid } from './grid.ts';
import { CHOSEN, WET, type Ground } from './land.ts';
import { countIn, has, MAX_VARIANTS, optionOf, Options } from './options.ts';
import type { Made } from './planner.ts';
import { createReplay, LASTS, RUNS } from './replay.ts';
import { roadsOf, SIDES } from './rules.ts';

/** Seconds a card takes to turn over. */
export const TURNS = 0.42;
/** How thick a card is, in tiles. */
export const CARD = 0.03;
/** How fast a deck rises, and how it falls and bounces. */
const SPRING = { pull: 210, drag: 21 };
const GRAVITY = 13;
const BOUNCE = 0.24;
/** How high over its cards the deck you are choosing for stands, and how much faster it turns over. */
const YOURS = { lifts: 0.42, faster: 1.7 };
/** How high the deck of the cell you are choosing for stands with `count` cards, in tiles. */
export const deckOf = (count: number) => {
  'use gpu';
  return d.f32(count) * CARD + YOURS.lifts;
};
/** How long the cards of a heap lie still, in turns: at least, and up to how much more. */
const BOILS = { least: 6, more: 16 };
/** Passes a frame, at most. */
const MOST = 8;
/** How near a town's centre the ground is paved, from 0 to 1. */
const PAVING = 0.4;

/** Set on a look where the ground is paved. */
export const PAVED = 1 << 8;
/** Set on a look that is a guess. */
export const GUESS = 1 << 9;

const Shown = d.struct({
  /** The variant on top, with `PAVED` or `GUESS`. */
  look: d.u32,
  /** What it turns to once it is decided. */
  next: d.u32,
  /** When its last card landed, in seconds, or -1 while it is in the air. */
  at: d.f32,
  /** What you did there asks of the next plan, in the plan's own bits, or 0. */
  asks: d.u32,
  /** How far the top card has turned over, from 0 to 1. It is another card from 0.5 on. */
  turn: d.f32,
  /** The side it turns towards. */
  side: d.u32,
  /** 1 while you are choosing its tile. */
  yours: d.u32,
  /** How high the deck stands, in tiles, and how fast that grows. */
  height: d.f32,
  speed: d.f32,
  /** Its height a frame before. */
  was: d.f32,
  /** What the cell's site was when this was published. */
  town: d.f32,
  centre: d.f32,
  farm: d.f32,
  kind: d.u32,
  /** The last stroke over the cell that `next` knows of. */
  stroke: d.u32,
});

/** The cell you are choosing a tile for, in the middle of its heap. */
const Choice = d.struct({
  /** What fits there while you try none. */
  options: Options,
  /** 1 more than the cell, or 0 with none. */
  cell: d.u32,
  /** 1 more than the variant you try there, or 0. */
  tries: d.u32,
  /** The sides a road came to it from as you raised the heap, a bit each. */
  meets: d.u32,
  /** How many of the things you did this knows of. */
  acts: d.u32,
});

/** The sides of a cell that lie towards the middle of its heap, which is `away` from it. */
const inwards = (away: d.v2i) => {
  'use gpu';
  let sides = d.u32(0);
  for (let side = d.u32(0); side < SIDES; side++) {
    const step = STEPS.$[side];
    if (step.x * away.x + step.y * away.y > 0) sides = sides | bitOf(side);
  }
  return sides;
};

interface Change {
  readonly waits: boolean;
  readonly asked: boolean;
  readonly least: number;
}

/** The first option from the `nth` on with just the roads `met` over `sides`, or else the `nth`. */
const agreeing = (options: d.v2u, count: number, nth: number, sides: number, met: number) => {
  'use gpu';
  for (let k = d.u32(0); k < MAX_VARIANTS; k++) {
    if (k >= count) break;
    const variant = optionOf(options, (nth + k) % count);
    if ((roadsOf(variant) & sides) === met) return variant;
  }
  return optionOf(options, nth);
};

export type Display = ReturnType<typeof createDisplay>;

export function createDisplay(root: TgpuRoot, grid: Grid, land: Ground, wave: Collapse) {
  const buffer = root.createBuffer(d.arrayOf(Shown, CELLS)).$usage('storage').$name('shown');
  const choice = root.createBuffer(Choice).$usage('storage').$name('choice');
  const writing = buffer.as('mutable');
  const { cellAt, inside, indexOf, kernel } = grid;

  const publish = kernel('publish tiles', (i) => {
    'use gpu';
    const cell = Shown(writing.$[i]);
    const site = land.sites.$[i];
    const held = wave.heldBy(i);
    const at = d.vec2f(cellAt(i));
    // Ragged edges rather than a ring
    randf.seed2(at + 3.1);
    const centre = site.centre + (randf.sample() - 0.5) * 0.12 > PAVING;
    let beside = false;
    for (let side = d.u32(0); side < SIDES; side++) {
      const next = cellAt(i) + STEPS.$[side];
      if (inside(next) && roadsOf(wave.heldBy(indexOf(next))) !== 0) beside = true;
    }
    const road = roadsOf(held) !== 0;
    const paved = (centre && (road || beside)) || (road && (site.kind & WET) !== 0);
    // What you took since this was planned still stands
    if ((cell.asks & d.u32(CHOSEN)) === 0) cell.next = held | std.select(d.u32(0), PAVED, paved);
    cell.stroke = site.stroke;
    cell.town = site.town;
    cell.centre = site.centre;
    cell.farm = site.farm;
    cell.kind = site.kind;
    writing.$[i] = Shown(cell);
  });

  const shown = buffer.as('readonly');
  const replay = createReplay(root, grid, wave, land, {
    answerOf: (i) => {
      'use gpu';
      return shown.$[i].next & 255;
    },
    strokeOf: (i) => {
      'use gpu';
      return shown.$[i].stroke;
    },
  });

  const yours = choice.as('mutable');

  /** The roads that come to a cell over `sides`, by what its neighbours there show. */
  const roadsTo = (i: number, sides: number) => {
    'use gpu';
    let found = d.u32(0);
    for (let side = d.u32(0); side < SIDES; side++) {
      const beside = cellAt(i) + STEPS.$[side];
      if (!crosses(sides, side) || !inside(beside)) continue;
      // One that turns over in this very frame may be read before or after it has
      const leaves = roadsOf(writing.$[indexOf(beside)].look & 255);
      if (crosses(leaves, opposite(side))) found = found | bitOf(side);
    }
    return found;
  };
  const change = kernel('change tiles', (i) => {
    'use gpu';
    const cell = Shown(writing.$[i]);
    const dt = grid.now.$.dt;
    const options = replay.optionsAt(i);
    const count = countIn(options);
    const decided = count > 0 && replay.decidedAt(i);
    // The last option, which a plan on its way may not know of yet
    const only = optionOf(options, d.u32(0));
    const now = cell.look & 255;
    const mine = !decided && yours.$.cell === i + 1;
    cell.was = cell.height;
    if (mine && yours.$.tries === 0) yours.$.options = d.vec2u(options);
    const goal = std.select(only, cell.next, (cell.next & 255) === only);
    cell.yours = std.select(d.u32(0), 1, mine);
    // The card you try, or else the one that is there
    const wanted = std.select(only, now, count === 0 || has(options, now));

    // The deck follows its cards: up on a spring, and down as they fall
    if (!decided) {
      let high = d.f32(std.max(count, 1)) * CARD;
      if (mine) high = deckOf(countIn(yours.$.options));
      const pull = high - cell.height;
      cell.speed += (pull * SPRING.pull - cell.speed * SPRING.drag) * dt;
      cell.height += cell.speed * dt;
    } else if (cell.height > 0) {
      if (cell.at < 0 && cell.look !== goal) cell.speed = std.min(cell.speed, 0);
      cell.speed -= GRAVITY * dt;
      cell.height += cell.speed * dt;
      if (cell.height <= 0) {
        cell.height = 0;
        cell.speed = std.select(d.f32(0), -cell.speed * BOUNCE, cell.speed < -0.9);
        cell.height = std.max(cell.speed * dt, 0);
      }
    }

    // What shows turns over once it is ruled out, and for good once the cell is decided
    let fits = (cell.look & GUESS) !== 0 && has(options, now);
    if (decided) fits = cell.look === goal;
    else if (mine) fits = cell.look === (wanted | GUESS);
    // In a heap the cards agree from its middle outwards, and keep turning over
    const boils = !decided && !mine && count > 0 && replay.heldAt(i);
    let sides = d.u32(0);
    let met = d.u32(0);
    if (boils && yours.$.cell !== 0) {
      sides = inwards(cellAt(yours.$.cell - 1) - cellAt(i));
      met = roadsTo(i, sides);
      const best = agreeing(options, count, d.u32(0), sides, met);
      const can = (roadsOf(best) & sides) === met;
      if (can && (roadsOf(now) & sides) !== met) fits = false;
    }
    randf.seed3(d.vec3f(d.vec2f(cellAt(i)), d.f32(cell.look & 255)));
    const rests = BOILS.least + randf.sample() * BOILS.more;
    const before = d.f32(cell.turn);
    if (before < 1 || (boils && fits && before < rests)) {
      cell.turn = before + (dt / TURNS) * std.select(d.f32(1), YOURS.faster, mine);
    } else if (!fits || boils) {
      cell.turn = 0;
      // Away from a neighbour that has settled, which is what rules things out
      randf.seed3(d.vec3f(d.vec2f(cellAt(i)), grid.now.$.time));
      cell.side = d.u32(randf.sample() * 4) & 3;
      for (let side = d.u32(0); side < SIDES; side++) {
        const beside = cellAt(i) + STEPS.$[side];
        if (inside(beside) && replay.decidedAt(indexOf(beside))) cell.side = opposite(side);
      }
    }
    if (before < 0.5 && cell.turn >= 0.5) {
      if (decided) cell.look = goal;
      else if (mine) cell.look = wanted | GUESS;
      else if (count > 0) {
        randf.seed3(d.vec3f(d.vec2f(cellAt(i)) + 0.5, grid.now.$.time));
        const pick = std.min(d.u32(randf.sample() * d.f32(count)), count - 1);
        cell.look = agreeing(options, count, pick, sides, met) | GUESS;
      }
    }

    if (!decided) cell.at = -1;
    else if (cell.at < 0 && cell.look === goal && cell.turn >= 1 && cell.height < 0.02) {
      cell.at = grid.now.$.time;
    }
    writing.$[i] = Shown(cell);
  });

  /** Passes played since the last news, and what is owed of the next. */
  let played = LASTS;
  let owed = 0;

  return {
    shown,
    buffer,
    choice,
    replay,
    /** Whether cells are still open. */
    get playing() {
      return played < LASTS;
    },
    /**
     * How far the top card of a cell has turned over, in radians, and how far a frame before. The
     * old card leaves, and from halfway the new one arrives from the other side.
     */
    flipAt: (i: number) => {
      'use gpu';
      const turn = shown.$[i].turn;
      const arrives = std.select(d.f32(0), 1, turn >= 0.5);
      const before = std.smoothstep(0, 1, turn - grid.now.$.dt / TURNS);
      return d.vec2f(std.smoothstep(0, 1, turn) - arrives, before - arrives) * Math.PI;
    },
    /** The sides of a cell that its road crosses, or none until the road is there. */
    openAt: (i: number) => {
      'use gpu';
      const cell = shown.$[i];
      if (cell.look !== cell.next || cell.at < 0) return d.u32(0);
      return roadsOf(cell.look & 255);
    },

    initAsync: () => pipelines.compile([publish, change, replay]),

    /** Keeps the cells that were painted open, until a map that knows of the paint is published. */
    open: () => (played = 0),
    /** Goes on with the cells of a heap, whose land has told its own rules already. */
    reopen: () => (played = Math.min(played, RUNS)),
    /** Takes over the map the planner has made, for the replay to come to. */
    publish(pass: TgpuComputePass, made: Made) {
      played = made === 'heap' ? Math.min(played, RUNS) : 0;
      publish.run(pass);
    },
    /**
     * Plays the solve on by a frame, at `pace` passes in a 60th of a second but at least `least`. It
     * comes to no end while a heap `waits` or the planner is `asked` for one.
     */
    change(pass: TgpuComputePass, dt: number, pace: number, { waits, asked, least }: Change) {
      owed = Math.min(owed + dt * 60 * pace, MOST);
      const passes = played < LASTS ? Math.max(Math.floor(owed), least) : 0;
      owed %= 1;
      played = Math.min(played + passes, waits || asked ? LASTS - 1 : LASTS);
      replay.play.write({ played, asks: asked ? 1 : 0 });
      replay.step(pass, passes);
      change.run(pass);
    },

    reset() {
      buffer.clear();
      choice.clear();
      replay.reset();
    },
    destroy() {
      for (const made of [buffer, choice, replay]) made.destroy();
    },
  };
}

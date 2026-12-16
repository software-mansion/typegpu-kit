// What the map shows: each cell's tile, flipping guess card and deck height during the solve

import { pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { DECIDED } from './collapse.ts';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { Site, WET, type Ground } from './land.ts';
import { CHOSEN } from './plan.ts';
import type { Made, Planner } from './planner.ts';
import { createReplay, HELD, LASTS, RUNS } from './replay.ts';
import {
  ALL_DRY,
  DRY_COUNT,
  MAY_RIVER,
  nthBit,
  RIVER_COUNT,
  roadsOf,
  stateOf,
  variantOf,
} from './rules.ts';

export const TURNS = 0.42;
export const CARD = 0.03;
const MOST = 8;
export const PAVED = 1 << 8;
export const GUESS = 1 << 9;

export const deckOf = (count: number) => count * CARD + 0.42;

const Shown = d.struct({
  look: d.u32,
  next: d.u32,
  at: d.f32,
  asks: d.u32,
  turn: d.f32,
  side: d.u32,
  yours: d.u32,
  height: d.f32,
  speed: d.f32,
  was: d.f32,
  site: Site,
});

const Choice = d.struct({ options: d.u32, rivers: d.u32, cell: d.u32, tries: d.u32, meets: d.u32 });

interface Change {
  readonly waits: boolean;
  readonly asked: boolean;
  readonly least: number;
}

export type Display = ReturnType<typeof createDisplay>;
export type ShownReadonly = Display['shown'];

export function createDisplay(root: TgpuRoot, grid: Grid, land: Ground, planner: Planner) {
  const { wave } = planner;
  const buffer = root.createBuffer(d.arrayOf(Shown, CELLS)).$usage('storage').$name('shown');
  const choice = root.createBuffer(Choice).$usage('storage').$name('choice');
  const writing = buffer.as('mutable');
  const { cellAt, inside, indexOf, kernel } = grid;

  const publish = kernel('publish tiles', (i) => {
    'use gpu';
    const cell = Shown(writing.$[i]);
    const site = land.sites.$[i];
    const at = cellAt(i);
    const answer = wave.heldBy(i);
    randf.seed2(d.vec2f(at) + 3.1);
    const centre = site.centre + (randf.sample() - 0.5) * 0.12 > 0.4;
    const road = roadsOf(answer) !== 0;
    let beside = road;
    for (const s of tgpu.unroll(std.range(4))) {
      const p = at + STEPS.$[s];
      if (inside(p) && roadsOf(wave.heldBy(indexOf(p))) !== 0) beside = true;
    }
    const paved = (centre && beside) || (road && (site.kind & WET) !== 0);
    if ((cell.asks & d.u32(CHOSEN)) === 0) cell.next = answer | std.select(d.u32(0), PAVED, paved);
    cell.site = Site(site);
    writing.$[i] = Shown(cell);
  });

  const shown = buffer.as('readonly');
  const replay = createReplay(root, grid, wave, land, planner.plan, shown);
  const choosing = choice.as('mutable');

  const change = kernel('change tiles', (i) => {
    'use gpu';
    const cell = Shown(writing.$[i]);
    const at = cellAt(i);
    const dt = grid.now.$.dt;
    const rc = replay.cells.$[i];
    const dry = rc.options & ALL_DRY;
    const dryCount = std.countOneBits(dry);
    const mayRiver = (rc.options & MAY_RIVER) !== 0;
    const count = dryCount + std.select(d.u32(0), RIVER_COUNT, mayRiver);
    const decided = dryCount > 0 && !mayRiver && rc.entropy === DECIDED && rc.clearing !== HELD;
    const rivers = cell.site.rivers;
    const only = variantOf(std.select(d.u32(0), std.firstTrailingBit(dry), dry !== 0), rivers);
    const now = cell.look & 255;
    const yours = !decided && choosing.$.cell === i + 1;
    cell.was = cell.height;
    if (yours && choosing.$.tries === 0) {
      choosing.$.options = dry;
      choosing.$.rivers = rivers;
    }
    const goal = std.select(only, cell.next, (cell.next & 255) === only);
    cell.yours = d.u32(yours);
    const stNow = stateOf(now);
    let hasNow = ((dry >>> stNow) & 1) !== 0 && variantOf(stNow, rivers) === now;
    if (mayRiver) hasNow = now >= DRY_COUNT || ((dry >>> now) & 1) !== 0;
    const wanted = std.select(only, now, count === 0 || hasNow);

    if (!decided) {
      const high = std.select(
        d.f32(std.max(count, 1)) * CARD,
        d.f32(std.countOneBits(choosing.$.options)) * CARD + 0.42,
        yours,
      );
      cell.speed += ((high - cell.height) * 210 - cell.speed * 21) * dt;
      cell.height += cell.speed * dt;
    } else if (cell.height > 0) {
      if (cell.at < 0 && cell.look !== goal) cell.speed = std.min(cell.speed, 0);
      cell.speed -= 13 * dt;
      cell.height += cell.speed * dt;
      if (cell.height <= 0) {
        cell.speed = std.select(d.f32(0), -cell.speed * 0.24, cell.speed < -0.9);
        cell.height = std.max(cell.speed * dt, 0);
      }
    }

    let fits = std.select((cell.look & GUESS) !== 0 && hasNow, cell.look === goal, decided);
    if (yours) fits = cell.look === (wanted | GUESS);
    const boils = !decided && !yours && count > 0 && rc.clearing === HELD;
    randf.seed3(d.vec3f(d.vec2f(at), d.f32(now)));
    const before = d.f32(cell.turn);
    if (before < 1 || (boils && fits && before < 6 + randf.sample() * 16)) {
      cell.turn = before + (dt / TURNS) * std.select(d.f32(1), 1.7, yours);
    } else if (!fits || boils) {
      cell.turn = 0;
      randf.seed3(d.vec3f(d.vec2f(at), grid.now.$.time));
      cell.side = d.u32(randf.sample() * 4) & 3;
      for (const s of tgpu.unroll(std.range(4))) {
        const p = at + STEPS.$[s];
        if (inside(p)) {
          const nb = replay.cells.$[indexOf(p)];
          if (nb.entropy === DECIDED && nb.clearing !== HELD) cell.side = d.u32(s ^ 2);
        }
      }
    }
    if (before < 0.5 && cell.turn >= 0.5) {
      if (decided) cell.look = goal;
      else if (yours) cell.look = wanted | GUESS;
      else if (count > 0) {
        randf.seed3(d.vec3f(d.vec2f(at) + 0.5, grid.now.$.time));
        const pick = std.min(d.u32(randf.sample() * d.f32(count)), count - 1);
        let guess = d.u32(DRY_COUNT) + (pick - dryCount);
        if (pick < dryCount) {
          guess = variantOf(nthBit(dry, pick), std.select(rivers, d.u32(0), mayRiver));
        }
        cell.look = guess | GUESS;
      }
    }
    if (!decided) cell.at = -1;
    else if (cell.at < 0 && cell.look === goal && cell.turn >= 1 && cell.height < 0.02) {
      cell.at = grid.now.$.time;
    }
    writing.$[i] = Shown(cell);
  });

  let played = LASTS;
  let owed = 0;

  return {
    shown,
    buffer,
    choice,
    replay,
    get playing() {
      return played < LASTS;
    },
    flipAt: (i: number) => {
      'use gpu';
      const turn = shown.$[i].turn;
      const arrives = std.select(d.f32(0), 1, turn >= 0.5);
      const before = std.smoothstep(0, 1, turn - grid.now.$.dt / TURNS);
      return d.vec2f(std.smoothstep(0, 1, turn) - arrives, before - arrives) * Math.PI;
    },
    openAt: (i: number) => {
      'use gpu';
      const cell = shown.$[i];
      if (cell.look !== cell.next || cell.at < 0) return d.u32(0);
      return roadsOf(cell.look & 255);
    },

    initAsync: () => pipelines.compile([publish, change, replay]),

    open: () => (played = 0),
    reopen: () => (played = Math.min(played, RUNS)),
    publish(pass: TgpuComputePass, made: Made) {
      played = made === 'heap' ? Math.min(played, RUNS) : 0;
      publish.run(pass);
    },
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

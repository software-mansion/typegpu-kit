// What the map shows: each cell's tile, wave-cascade countdown, flipping guess cards and deck height

import { pipelines } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { Site, STEEP, WET, type Ground } from './land.ts';
import { CHOSEN } from './plan.ts';
import type { Made, Planner } from './planner.ts';
import {
  ALL_DRY,
  DRY_COUNT,
  MAY_RIVER,
  nthBit,
  RIVER_COUNT,
  riverMask,
  roadsOf,
  SIDES,
  stateOf,
  variantOf,
} from './rules.ts';

export const TURNS = 0.42;
export const CARD = 0.03;
export const PAVED = 1 << 8;
export const GUESS = 1 << 9;
export const HELD = -1;
const WAVE_TIME = 4.6;
const HEAP_TIME = 1.4;
const DEFAULT_PACE = 0.28;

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
  options: d.u32,
  wait: d.f32,
  site: Site,
});
const Choice = d.struct({ options: d.u32, rivers: d.u32, cell: d.u32, tries: d.u32, meets: d.u32 });
const Play = d.struct({ step: d.f32, heap: d.u32 });

interface Change {
  readonly waits: boolean;
  readonly asked: boolean;
}

export type Display = ReturnType<typeof createDisplay>;
export type ShownReadonly = Display['shown'];

export function createDisplay(root: TgpuRoot, grid: Grid, land: Ground, planner: Planner) {
  const { wave } = planner;
  const buffer = root.createBuffer(d.arrayOf(Shown, CELLS)).$usage('storage').$name('shown');
  const choice = root.createBuffer(Choice).$usage('storage').$name('choice');
  const play = root.createUniform(Play);
  const writing = buffer.as('mutable');
  const { cellAt, inside, indexOf, kernel } = grid;

  const publish = kernel('publish tiles', (i) => {
    'use gpu';
    const cell = Shown(writing.$[i]);
    const site = land.sites.$[i];
    const at = cellAt(i);
    const answer = wave.heldBy(i);
    const road = roadsOf(answer) !== 0;
    let beside = road;
    for (let s = d.u32(0); s < SIDES; s++) {
      const p = at + STEPS.$[s];
      if (inside(p) && roadsOf(wave.heldBy(indexOf(p))) !== 0) beside = true;
    }
    const paved = (site.centre > 0.4 && beside) || (road && (site.kind & WET) !== 0);
    const next = answer | (d.u32(paved) * PAVED);
    const changed = next !== cell.next || site.stroke !== cell.site.stroke;
    if ((cell.asks & d.u32(CHOSEN)) === 0) cell.next = next;
    cell.site = Site(site);
    if (changed && cell.wait >= 0) {
      randf.seed2(d.vec2f(at) + 3.1);
      const order = perlin2d.sample(d.vec2f(at) * 0.08 + wave.seed.$ * 3.31 + 40.7);
      const waveDelay =
        (1 - std.saturate(site.level / 7)) * 1.9 +
        std.max(order + 0.5, 0) * 1.3 +
        randf.sample() * 0.35;
      cell.wait = std.select(waveDelay, 0.2 + randf.sample() * 0.7, play.$.heap !== 0);
      if (play.$.heap === 0) cell.options = wave.everyAt(at) | MAY_RIVER;
    }
    writing.$[i] = Shown(cell);
  });

  const shown = buffer.as('readonly');
  const chosen = choice.as('readonly');

  const change = kernel('change tiles', (i) => {
    'use gpu';
    const cell = Shown(writing.$[i]);
    const at = cellAt(i);
    const dt = grid.now.$.dt;
    const waits = cell.site.stroke !== land.land.$[i].stroke;
    const inHeap = cell.wait < 0;
    const rivers = cell.site.rivers;
    const ans = stateOf(cell.next & 255);
    const ansBit = d.u32(1) << ans;
    if (waits) {
      cell.options = wave.everyAt(at) | MAY_RIVER;
      cell.wait = 2.8;
    } else if (cell.wait > 0) {
      cell.wait = std.max(cell.wait - play.$.step, 0);
      if (cell.wait <= 0) {
        cell.options = ansBit;
      } else if (cell.wait < 1.5) {
        let fits = wave.everyAt(at) & riverMask(rivers);
        if ((cell.site.kind & d.u32(WET | STEEP)) !== 0) fits = fits & 1;
        // Shrink dry stacks smoothly as the wave closes in on the cell
        if (cell.wait < 0.75 && rivers === 0) fits = fits & d.u32(0x01ff);
        if (cell.wait < 0.35 && rivers === 0) fits = fits & d.u32(0x001f);
        cell.options = fits | ansBit;
      }
    }

    const dry = cell.options & ALL_DRY;
    const dryCount = std.countOneBits(dry);
    const mayRiver = (cell.options & MAY_RIVER) !== 0;
    const count = dryCount + d.u32(mayRiver) * RIVER_COUNT;
    const decided = !waits && !inHeap && cell.wait <= 0;
    const only = variantOf(std.select(d.u32(0), std.firstTrailingBit(dry), dry !== 0), rivers);
    const now = cell.look & 255;
    const yours = inHeap && chosen.$.cell === i + 1;
    cell.was = cell.height;
    const goal = std.select(only, cell.next, (cell.next & 255) === only);
    cell.yours = d.u32(yours);
    const stNow = stateOf(now);
    let hasNow = ((dry >>> stNow) & 1) !== 0 && variantOf(stNow, rivers) === now;
    if (mayRiver) hasNow = now >= DRY_COUNT || ((dry >>> now) & 1) !== 0;
    const wanted = std.select(only, now, count === 0 || hasNow);

    if (!decided) {
      const high =
        std.select(
          d.f32(std.max(count, 1)),
          d.f32(std.countOneBits(chosen.$.options)) + 14,
          yours,
        ) * CARD;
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
    const boils = inHeap && !yours && count > 0;
    randf.seed3(d.vec3f(d.vec2f(at), d.f32(now)));
    const before = d.f32(cell.turn);
    if (before < 1 || (boils && fits && before < 6 + randf.sample() * 16)) {
      cell.turn = before + (dt / TURNS) * std.select(d.f32(1), 1.7, yours);
    } else if (!fits || boils) {
      cell.turn = 0;
      randf.seed3(d.vec3f(d.vec2f(at), grid.now.$.time));
      cell.side = d.u32(randf.sample() * 4) & 3;
      for (let s = d.u32(0); s < SIDES; s++) {
        const p = at + STEPS.$[s];
        if (inside(p) && writing.$[indexOf(p)].wait === 0) cell.side = s ^ 2;
      }
    }
    if (before < 0.5 && cell.turn >= 0.5) {
      if (decided) cell.look = goal;
      else if (yours) cell.look = wanted | GUESS;
      else if (count > 0) {
        randf.seed3(d.vec3f(d.vec2f(at) + 0.5, grid.now.$.time));
        const pick = std.min(d.u32(randf.sample() * d.f32(count)), count - 1);
        let guess = d.u32(DRY_COUNT) + (pick - dryCount);
        if (pick < dryCount)
          guess = variantOf(nthBit(dry, pick), std.select(rivers, d.u32(0), mayRiver));
        cell.look = guess | GUESS;
      }
    }
    if (!decided) cell.at = -1;
    else if (cell.at < 0 && cell.look === goal && cell.turn >= 1 && cell.height < 0.02) {
      cell.at = grid.now.$.time;
    }
    writing.$[i] = Shown(cell);
  });

  let left = 0;

  return {
    shown,
    buffer,
    choice,
    get playing() {
      return left > 0;
    },
    flipAt: (i: number) => {
      'use gpu';
      const turn = shown.$[i].turn;
      const arrives = d.f32(turn >= 0.5);
      const before = std.smoothstep(0, 1, turn - grid.now.$.dt / TURNS);
      return d.vec2f(std.smoothstep(0, 1, turn) - arrives, before - arrives) * Math.PI;
    },
    openAt: (i: number) => {
      'use gpu';
      const cell = shown.$[i];
      if (cell.look !== cell.next || cell.at < 0) return d.u32(0);
      return roadsOf(cell.look & 255);
    },
    initAsync: () => pipelines.compile([publish, change]),
    open: () => (left = WAVE_TIME),
    reopen: () => (left = Math.max(left, HEAP_TIME)),
    publish(pass: TgpuComputePass, made: Made) {
      left = made === 'heap' ? HEAP_TIME : WAVE_TIME;
      play.write({ step: 0, heap: made === 'heap' ? 1 : 0 });
      publish.run(pass);
    },
    change(pass: TgpuComputePass, dt: number, pace: number, { waits, asked }: Change) {
      const step = dt * (pace / DEFAULT_PACE);
      if (!waits && !asked) left = Math.max(left - step, 0);
      play.write({ step: waits || asked ? 0 : step, heap: 0 });
      change.run(pass);
    },
    reset() {
      left = 0;
      buffer.clear();
      choice.clear();
    },
    destroy() {
      for (const made of [buffer, choice]) made.destroy();
    },
  };
}

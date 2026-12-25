import * as coroutines from '@typegpu/kit/coroutines';
import { lists, passes, quads, table, type RowId } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { HALF } from './hero.ts';
import type { Level } from './level.ts';
import { snapped, sprite, type ArtOptions } from './sprites.ts';

const Coin = table.define('Coin', {
  host: {
    position: d.vec2f,
    /** Collection time in seconds, or -1 before collection. */
    takenAt: d.f32,
  },
});

/** Seconds a taken coin flies up before it goes. */
export const VANISH = 0.4;
/** Tiles a second a taken coin flies up. */
const RISE = 4;

/** A coin's radius, in tiles. */
const RADIUS = 0.3;
/** How far a coin's centre may be from the hero's for the hero to take it, in tiles. */
const REACH = [HALF[0] + RADIUS, HALF[1] + RADIUS] as const;
/**
 * Spin rate in radians per second, phase change per tile in radians, and minimum width as a
 * fraction of face-on width.
 */
const SPIN = { rate: 3, stagger: 0.7, edge: 0.25 };
const GOLD = d.vec3f(1, 0.8, 0.22);
const RIM = d.vec3f(0.78, 0.47, 0.1);
const SHINE = d.vec3f(1, 0.97, 0.8);

export interface CoinsOptions extends ArtOptions {
  readonly capacity: number;
  /** Runs taken coins' flights. */
  readonly scheduler: coroutines.Coroutines;
}

/** Stores coins in a CPU-written table and lists them with live lists. */
export function createCoins(root: TgpuRoot, options: CoinsOptions) {
  const { capacity, time, scheduler } = options;

  const coins = table.create(root, Coin, { capacity, defaults: { takenAt: -1 } });
  const live = lists.create(root, coins.live(), { draws: [quads.STRIP] });
  const coin = coins.gpu;
  const taken = coins.fields.takenAt;

  /** Coins not yet taken, bottom row first and left to right in a row. */
  let waiting: { id: RowId<typeof Coin>; x: number; y: number }[] = [];

  const drawing = passes.drawing({
    label: 'coins',
    ...quads.each(live.groups[0], (row) => {
      'use gpu';
      const center = coin.position(row);
      const takenAt = coin.takenAt(row);
      const age = std.select(0, time.$ - takenAt, takenAt >= 0);
      const size = 2 * RADIUS * std.saturate(1 - age / VANISH);

      // Retain some width so the coin remains visible edge-on
      const turn = std.abs(std.cos(time.$ * SPIN.rate + center.x * SPIN.stagger));
      const at = snapped(center + d.vec2f(0, age * RISE));
      return quads.facing(d.vec3f(at, 0), d.vec2f(std.max(turn, SPIN.edge), 1) * size);
    }),

    cutout: ({ local, size }) => {
      'use gpu';
      return std.length(local / size) > 0.5;
    },

    pixelOf: ({ local, size }) => {
      'use gpu';
      const at = (local / size) * 2;
      if (std.length(at) > 0.72) return sprite(RIM);
      if (std.abs(at.x + at.y * 0.5 + 0.2) < 0.18) return sprite(SHINE);
      return sprite(GOLD);
    },
  });

  function* vanish(id: RowId<typeof Coin>) {
    yield* coroutines.seconds(VANISH);

    // A reset can remove the coin before its animation ends
    if (coins.has(id)) coins.remove(id);
  }

  return {
    table: coins,
    compact: live.compact,
    initAsync: () => live.initAsync(),
    drawing,

    reset(level: Level) {
      coins.clear();
      waiting = level.coins.map(([x, y]) => ({ id: coins.add({ position: [x, y] }), x, y }));
      waiting.sort((a, b) => a.y - b.y || a.x - b.x);
    },

    /**
     * Collects coins touching the hero at `position`. Calls `onTake` with each coin position
     * and returns the count.
     */
    collect(
      position: readonly [number, number],
      now: number,
      onTake?: (x: number, y: number) => void,
    ) {
      const [x, y] = position;
      let count = 0;

      for (let i = 0; i < waiting.length; i++) {
        const near = waiting[i];
        if (Math.abs(near.x - x) >= REACH[0] || Math.abs(near.y - y) >= REACH[1]) continue;

        waiting.splice(i--, 1);
        taken.set(near.id, now);
        scheduler.start(vanish(near.id));
        onTake?.(near.x, near.y);
        count++;
      }

      return count;
    },

    destroy() {
      coins.destroy();
      live.destroy();
    },
  };
}

export type Coins = ReturnType<typeof createCoins>;

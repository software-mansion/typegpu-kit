// Fish that leave their lanes for food, on the CPU: each swims along a geodesic to the pellet,
// eats, then returns to the place its lane kept

import {
  ahead,
  apart,
  apply,
  bit,
  inverse,
  lane,
  reach,
  settle,
  SIDE,
  slide,
  STILL,
  chain,
  turn,
  type Complex,
  type Move,
  type Tile,
} from './plane.ts';

/** Distance from a fish's middle to the pellet it nibbles at. */
const MOUTH = 0.6;
/**
 * Largest |a| of a move worth keeping, 4.8 from the middle, where a fish is a few pixels long. A move's
 * numbers grow as e^(distance / 2), so far ones would lose their digits.
 */
const FAR = Math.cosh(2.4);
const RUSH = 1.9;
/** How far away a fish sees food, and the seconds until a pellet nobody eats is gone. */
const SIGHT = 2.3;
const STALE = 9;
const TURNS = 5;
/** Distance between middles below which feeding fish push each other aside. */
const ROOM = 0.58;

export interface Fish {
  now: Move;
  /** Takes the disk to the lane, and the fish's distance along it. */
  track: Move;
  along: number;
  readonly name: number;
  beat: number;
  food: Food | undefined;
}

export interface Food {
  at: Complex;
  age: number;
  /** 0 once eaten. */
  size: number;
  /** Whether lane fish have come for it. */
  called: boolean;
}

/** How much of a stroke a fish's tail lags the lanes', from -π to π. */
const behind = (one: Fish, beat: number) => {
  const strokes = (beat - one.beat) / (2 * Math.PI);
  return (strokes - Math.round(strokes)) * 2 * Math.PI;
};

export function createFeeding(limits: { fish: number; drops: number }) {
  const fish: Fish[] = [];
  const drops: Food[] = [];

  const home = (one: Fish) => chain(one.track, ahead(-one.along));

  /** The lane fish round a point, nearest first. */
  const around = (tile: Tile, at: Complex, swum: number) => {
    const found: { fish: Fish; far: number }[] = [];
    for (let i = 0; i < 19; i++) {
      const out = i === 0 ? 0 : i < 7 ? 0.35 : 0.6;
      const probe = apply(slide(at), [out * Math.cos(i), out * Math.sin(i)]);
      const here = settle(tile, probe);
      for (let side = 0; side < 6; side++) {
        const track = lane(here, side);
        const lead = swum + (side % 2) * SIDE * 0.5;
        const along = lead - Math.round(lead / SIDE) * SIDE;
        const now = chain(track, ahead(-along));
        const middle = apply(inverse(now), [0, 0]);
        if (found.some((other) => apart(apply(inverse(other.fish.now), [0, 0]), middle) < 0.05)) {
          continue;
        }
        const name =
          side * 8 +
          bit(here.sides, side + 2) * 4 +
          bit(here.sides, side + 3) * 2 +
          bit(here.sides, side + 4);
        found.push({
          fish: { now, track, along, name, beat: 0, food: undefined },
          far: apart(middle, at),
        });
      }
    }
    found.sort((a, b) => a.far - b.far);
    return found;
  };

  return {
    fish,
    drops,
    home,

    drop(at: Complex) {
      // The oldest goes, and the fish after it turn home
      if (drops.length === limits.drops) drops.shift()!.size = 0;
      drops.push({ at, age: 0, size: 0.1, called: false });
    },

    /** Calls the nearest lane fish to food that is new or that nobody is after, while there are places. */
    call(tile: Tile, swum: number, beat: number) {
      for (const food of drops) {
        if (fish.length === limits.fish) return;
        if (food.size === 0) continue;
        if (food.called && fish.some((one) => one.food === food)) continue;
        food.called = true;
        for (const { fish: one, far } of around(tile, food.at, swum)) {
          if (fish.length === limits.fish || far > SIGHT) break;
          if (Math.hypot(...one.now.a) > FAR) continue;
          const place = apply(inverse(one.now), [0, 0]);
          if (fish.some((other) => apart(apply(inverse(home(other)), [0, 0]), place) < 0.05)) {
            continue;
          }
          fish.push({ ...one, beat, food });
        }
      }
    },

    /** Moves everything on the water with it. */
    carry(move: Move) {
      const back = inverse(move);
      for (const one of fish) {
        one.now = chain(back, one.now);
        one.track = chain(back, one.track);
      }
      for (let i = fish.length - 1; i >= 0; i--) {
        const { now } = fish[i]!;
        if (Math.max(Math.hypot(...now.a), Math.hypot(...home(fish[i]!).a)) > FAR)
          fish.splice(i, 1);
      }
      for (let i = drops.length - 1; i >= 0; i--) {
        const drop = drops[i]!;
        drop.at = apply(move, drop.at);
        if (Math.hypot(...drop.at) > 0.97) drops.splice(i, 1)[0]!.size = 0;
      }
    },

    /** Swims on, and tells whether the last of a pellet went. */
    update(dt: number, swimming: number, beat: number, stroke: number) {
      let finished = false;
      for (const drop of drops) {
        drop.age += dt;
        if (drop.age > STALE) drop.size = 0;
      }
      for (const one of fish) {
        one.along += swimming;
        const { food } = one;
        const eaten = !food || food.size === 0;
        // One with nothing to eat takes the next pellet in sight, on its way home
        if (eaten) {
          one.food = drops.find((drop) => drop.size > 0 && reach(apply(one.now, drop.at)) < SIGHT);
        }
        const place = home(one);
        // While feeding, the mouth goes to the food; afterwards the fish aims ahead of its place
        const goal = eaten ? apply(inverse(chain(place, ahead(-0.35))), [0, 0]) : food.at;
        const seen = apply(one.now, goal);
        const far = reach(seen);
        const lost = apart(apply(inverse(one.now), [0, 0]), apply(inverse(place), [0, 0]));
        const off = chain(inverse(place), one.now);
        if (eaten && lost < 0.7 && Math.abs(off.a[1]) < 0.7) {
          // Close to home and facing its way, it eases into place
          const sign = off.a[0] < 0 ? -1 : 1;
          const keep = Math.exp(-dt * 4);
          const size = Math.hypot(...off.b) + Math.abs(off.a[1]);
          one.now =
            size < 0.004
              ? place
              : chain(
                  place,
                  chain(
                    { a: [sign, off.a[1] * keep], b: [off.b[0] * keep, off.b[1] * keep] },
                    STILL,
                  ),
                );
          // Its tail falls in with the lane's
          one.beat += stroke + behind(one, beat) * (1 - keep);
          continue;
        }
        const angle = Math.atan2(seen[1], seen[0]);
        const swing = Math.max(-TURNS * dt, Math.min(TURNS * dt, angle));
        const facing = Math.max(0.25, Math.cos(angle));
        const speed = eaten ? RUSH : RUSH * Math.max(-0.25, Math.min(1, (far - MOUTH) * 3));
        one.now = chain(one.now, chain(turn(-swing), ahead(-speed * facing * dt)));
        one.beat += dt * 17;
        for (const other of fish) {
          if (other === one) continue;
          const near = apply(one.now, apply(inverse(other.now), [0, 0]));
          const gap = reach(near);
          if (gap > ROOM || gap < 1e-4) continue;
          const push = ((ROOM - gap) * 5 * dt) / Math.hypot(...near);
          one.now = chain(one.now, slide([near[0] * push, near[1] * push]));
        }
        if (!eaten && far < MOUTH + 0.08) food.size = Math.max(0, food.size - dt * 0.018);
        if (!eaten && food.size > 0 && food.size < 0.03) {
          // Its last ring runs out from here
          food.size = 0;
          food.age = 0;
          finished = true;
        }
      }
      for (let i = fish.length - 1; i >= 0; i--) {
        const one = fish[i]!;
        const off = chain(inverse(home(one)), one.now);
        const settled = Math.hypot(...off.b) + Math.abs(off.a[1]) < 0.005;
        if (!one.food && settled && Math.abs(behind(one, beat)) < 0.1) fish.splice(i, 1);
      }
      while (drops[0] && drops[0].size === 0 && drops[0].age > 3) drops.shift();
      return finished;
    },
  };
}

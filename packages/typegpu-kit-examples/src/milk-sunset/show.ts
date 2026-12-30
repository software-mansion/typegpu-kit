// What happens when: the evening that plays by itself, and what a hand changes. CPU only

import { clock } from '@typegpu/kit';
import { DRINKS } from './drinks.ts';
import { INNER, REACH, SEA, TOP } from './glass.ts';

/** Seconds the evening takes from one clear glass to the next. */
const EVENING = 17;
/** When in it the glass is changed, and when the next one is clear. */
const CHANGE = { from: 14, to: 16.2 };
/** Seconds without a touch before it plays by itself again. */
const PATIENCE = 8;
/** Where a drop starts, its radius and the pull on it. */
const HIGH = 4.05;
export const DROP = 0.09;
const FALL = 7.5;
/** Seconds after a drop lands until its milk begins to settle, how long it takes, and how fast. */
const SETTLE = { from: 2.6, over: 2.6, rate: 1.3 };
/** What a step of the flow leaves of the milk while the glass is changed. */
const RINSE = 0.93;
/** Seconds between the drops of one drink. */
const BETWEEN = 0.75;
/** Seconds a stir lasts, and its turns a second. */
const STIR = { lasts: 1.7, turns: 1.5 };
/** The torch's most bearing from straight behind the glass, and its lens's height. */
const BEARING = 1.85;
const HEIGHTS = [0.6, 2.8] as const;
/** Where it stands over a clear glass. */
const NOON = 2.02;
/** Where it stands beside the glass before that, and after the sun has set. */
const BESIDE = 1.02;
const DUSK = 0.6;
/** How close the evening starts, between the whole bar and a sky alone. */
const NEAR = 0.4;
const MOST_MILK = 3.6;
/** How far above the liqueur the olive hangs, and where it waits. */
const MOON = 1.12;
const AWAY = 4;

const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x));

export type Sound = 'drop' | 'stir' | 'olive' | 'pour';

export function createShow(onSound: (sound: Sound) => void) {
  const first = DRINKS[0]!;
  const state = {
    time: 0,
    bearing: BESIDE,
    height: NOON,
    zoom: NEAR,
    drink: 0,
    /** Milk in the glass, in drops, with its fat and the violette in the spirit. */
    milk: 0,
    fat: first.fat,
    violet: first.violet,
    drop: { x: 0, y: HIGH, z: 0, radius: 0 },
    /** Seconds since the last drop landed, and since the milk was last stirred up. */
    since: 60,
    calm: 60,
    swell: 1,
    boat: { x: -0.36, z: -0.02, heading: 1.2 },
    stir: { x: 0, y: 0, z: 0, px: 0, py: 0, pz: 0 },
    /** What a step leaves of the milk. */
    keep: 1,
    olive: AWAY,
  };
  const goal = { bearing: BESIDE, height: NOON, zoom: NEAR, fat: first.fat, violet: first.violet };
  let speed = 0;
  let falling = false;
  let dose = first.dose;
  /** Milk that lands with the next step. */
  let landing = 0;
  let touched = -1e3;
  let played = 0;
  let rinsing = 0;
  let queued = 0;
  let wait = 0;
  let moon = false;
  let stirring = 0;
  let sailing = 0;
  /** Whether the torch goes to its place at its own pace, not a hand's. */
  let slow = false;

  const release = (x: number, z: number) => {
    if (falling) {
      return;
    }
    falling = true;
    speed = 0.4;
    state.drop.x = x;
    state.drop.z = z;
    state.drop.y = HIGH;
  };

  /** Changes the glass, then drops the milk of drink `index` into it. */
  const serve = (index: number) => {
    const drink = DRINKS[index]!;
    state.drink = index;
    dose = drink.dose;
    goal.fat = drink.fat;
    goal.violet = drink.violet;
    queued = drink.drops;
    goal.height = drink.height;
    goal.bearing = 0;
    slow = true;
    wait = state.milk > 0.02 ? 0.95 : 0.05;
    rinsing = state.milk > 0.02 ? 0.95 : 0;
  };

  /**
   * The evening at `t` seconds: a drop beside the torch, the torch going round behind it and down
   * into the sea, the moon, and the way back out to the bar.
   */
  const play = (t: number) => {
    const low = DRINKS[state.drink]!.height;
    const again = smooth(CHANGE.from, EVENING, t);
    const sunk = mix(mix(NOON, low, smooth(2.4, 7, t)), DUSK, smooth(7.6, 11, t));
    goal.height = mix(sunk, NOON, again);
    goal.bearing = mix(mix(BESIDE, 0, smooth(1.5, 4.6, t)), BESIDE, again);
    goal.zoom =
      mix(NEAR, 1, smooth(2.6, 5.8, t)) * (1 - smooth(10.8, 13, t)) + NEAR * smooth(15.2, 17, t);
    moon = t > 9.4 && t < CHANGE.from;
  };

  return {
    state,
    goal,
    release,
    serve,
    /** Milk the drop that has just landed brings, once, and 0 otherwise. */
    take() {
      const milk = landing;
      landing = 0;
      return milk;
    },
    /** How fast the milk settles now, per second. */
    get settling() {
      const { from, over, rate } = SETTLE;
      return rate * smooth(from, from + over, state.since) * smooth(1.2, 4.5, state.calm);
    },
    /** A hand is on it: stops the evening that plays by itself. */
    touch() {
      if (state.time - touched > PATIENCE) {
        rinsing = 0;
        goal.height = state.height;
        goal.bearing = state.bearing;
      }
      touched = state.time;
      goal.zoom = 0;
    },
    /** Sends the torch to a bearing, no further round to the left than `least`, and a height. */
    aim(bearing: number, height: number, least: number) {
      slow = false;
      goal.bearing = clamp(bearing, Math.max(least, -BEARING), BEARING);
      goal.height = clamp(height, HEIGHTS[0], HEIGHTS[1]);
    },
    /** Pushes the drink at a point, as a spoon would. */
    push(x: number, y: number, z: number, px: number, py: number, pz: number) {
      Object.assign(state.stir, { x, y, z, px, py, pz });
      const force = Math.hypot(px, py, pz);
      if (force > 0.004) {
        state.calm = 0;
        state.swell = Math.min(2.6, state.swell + force * 0.5);
      }
    },
    stir() {
      stirring = STIR.lasts;
      onSound('stir');
    },
    /** Drops the olive in, or takes it out. */
    toggleOlive() {
      moon = !moon;
      onSound('olive');
    },
    /** Moves everything on by a frame of `dt` seconds. */
    update(dt: number) {
      state.time += dt;
      if (state.time - touched > PATIENCE) {
        if (touched > 0) {
          // A hand has left: change the glass and begin again
          touched = -1e3;
          played = CHANGE.from;
          rinsing = CHANGE.to - CHANGE.from;
          moon = false;
        }
        const before = played;
        played += dt;
        if (before < CHANGE.from && played >= CHANGE.from) {
          rinsing = CHANGE.to - CHANGE.from;
        }
        if (played >= EVENING) {
          played -= EVENING;
          serve((state.drink + 1) % DRINKS.length);
        } else if (before === 0) {
          serve(state.drink);
        }
        play(played);
      }

      if (queued > 0 && !falling) {
        wait -= dt;
        if (wait <= 0) {
          queued -= 1;
          wait = BETWEEN;
          release(queued % 2 === 0 ? 0.03 : -0.22, -0.12);
        }
      }
      state.since += dt;
      state.calm += dt;
      state.drop.radius = falling ? DROP : 0;
      if (falling) {
        speed += FALL * dt;
        state.drop.y -= speed * dt;
        if (state.drop.y < TOP + 0.02) {
          falling = false;
          landing = dose;
          state.milk = Math.min(MOST_MILK, state.milk + dose);
          state.since = 0;
          state.swell = Math.min(2, state.swell + 0.3);
          onSound('drop');
        }
      }

      rinsing = Math.max(0, rinsing - dt);
      state.keep = rinsing > 0 ? RINSE : 1;
      state.milk *= state.keep ** (dt * 60);
      if (rinsing > 0 && state.milk < 0.004) {
        state.milk = 0;
      }

      if (stirring > 0) {
        stirring -= dt;
        const turn = state.time * STIR.turns * Math.PI * 2;
        const strength = 0.22 * smooth(0, 0.4, stirring);
        const r = INNER * 0.5;
        this.push(
          Math.cos(turn) * r,
          SEA + 0.5 + Math.sin(turn * 0.37) * 0.35,
          Math.sin(turn) * r,
          -Math.sin(turn) * strength,
          (0.35 + Math.sin(turn * 0.7) * 0.6) * strength,
          Math.cos(turn) * strength,
        );
      } else {
        const fade = Math.exp(-dt * 14);
        state.stir.px *= fade;
        state.stir.py *= fade;
        state.stir.pz *= fade;
      }

      // The boat tacks slowly back and forth across the sun
      sailing += dt * (0.7 + 0.3 * state.swell);
      state.boat.x = -0.36 * Math.cos((sailing * Math.PI * 2) / (EVENING * 2));
      state.boat.z = -0.04 + 0.05 * Math.sin(sailing * 0.31);
      state.boat.heading = 1.2 + 0.12 * Math.sin(sailing * 0.4);

      const quick = clock.ease(dt, slow && state.time - touched < PATIENCE ? 1.1 : 10);
      state.bearing += (goal.bearing - state.bearing) * quick;
      state.height += (goal.height - state.height) * quick;
      state.fat += (goal.fat - state.fat) * clock.ease(dt, 3);
      state.violet += (goal.violet - state.violet) * clock.ease(dt, 3);
      state.zoom += (goal.zoom - state.zoom) * clock.ease(dt, 5);
      state.swell += (1 - state.swell) * clock.ease(dt, 0.7);
      state.olive += ((moon ? SEA + MOON : AWAY) - state.olive) * clock.ease(dt, 3.4);
    },
    /** The torch's lens in the scene. */
    torch(): [number, number, number] {
      return [Math.sin(state.bearing) * REACH, state.height, -Math.cos(state.bearing) * REACH];
    },
    /** The hour in the glass, from the sun's height over its horizon. */
    hour() {
      const minutes = Math.round((19 * 60 + 58 - (state.height - 1) * 168) / 2) * 2;
      return `${Math.floor(minutes / 60) - 12}:${String(minutes % 60).padStart(2, '0')} pm`;
    },
  };
}
export type Show = ReturnType<typeof createShow>;

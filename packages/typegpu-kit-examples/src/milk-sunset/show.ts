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
const HIGH = 3.86;
const DROP = 0.12;
/** Radius of the milk a drop brings in. */
const HEAD = 0.198;
const FALL = 3.7;
/** The bead a landing throws back up: its speed, its radius and the seconds it is out. */
const BEAD = { speed: 1.45, radius: 0.055, pull: 5.8, lasts: 0.5 };
/** The thread of milk that follows a drop in: when, its radius, and its density a step. */
const THREAD = { from: 0.1, to: 0.42, radius: 0.075, density: 1.1 };
/** Seconds after a drop lands until its milk begins to settle, how long it takes, and how fast. */
const SETTLE = { from: 2, over: 2, rate: 1.5, spreads: 2.6 };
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
const NOON = 2.6;
/** Where it stands beside the glass before that, and after the sun has set. */
const BESIDE = { wide: 0.86, tall: 0.54 };
const DUSK = 0.6;
/** How close the evening starts, between the whole bar and a sky alone. */
const NEAR = 0.3;
const MOST_MILK = 3.6;
/** How far above the liqueur the olive hangs, and where it waits. */
const MOON = 1.12;
const OUT = 4;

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
    bearing: BESIDE.wide,
    height: NOON,
    zoom: NEAR,
    /** How far the eye looks up to the rim, for a drop on its way. */
    lift: 1,
    /** How much of the light the boat shows itself in. */
    shown: 0,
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
    /** The milk whose light the camera has got used to, in drops. */
    used: 0,
    olive: OUT,
  };
  const goal = {
    bearing: BESIDE.wide,
    height: NOON,
    zoom: NEAR,
    lift: 1,
    shown: 0,
    fat: first.fat,
    violet: first.violet,
  };
  let speed = 0;
  let falling = false;
  let dose = first.dose;
  /** Milk that lands with the next step. */
  let landing = 0;
  /** How much of its dose the last drop could bring, from 0 to 1. */
  let brought = 1;
  let touched = -1e3;
  let played = 0;
  let rinsing = 0;
  let queued = 0;
  /** Whether the first glass has been served. */
  let open = false;
  let wait = 0;
  let moon = false;
  let stirring = 0;
  /** Whether a push still waits for the flow's next step. */
  let pushed = false;
  let sailing = 0;
  /** The side the boat is bound for, where the sun waits for it. */
  let side = 1;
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

  /** Pushes the drink at a point, as a spoon would. */
  const push = (x: number, y: number, z: number, px: number, py: number, pz: number) => {
    const { stir } = state;
    // Several pushes between two steps of the flow add up
    const more = pushed ? 1 : 0;
    Object.assign(stir, {
      x,
      y,
      z,
      px: stir.px * more + px,
      py: stir.py * more + py,
      pz: stir.pz * more + pz,
    });
    pushed = true;
    const force = Math.hypot(px, py, pz);
    if (force > 0.004) {
      state.calm = 0;
      state.swell = Math.min(2.6, state.swell + force * 0.5);
    }
  };

  /** Changes the glass, then drops the milk of drink `index` into it. */
  const serve = (index: number) => {
    const drink = DRINKS[index]!;
    // Milk of the last drink still on its way stays out of this one
    falling = false;
    landing = 0;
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
  const play = (t: number, beside: number) => {
    const low = DRINKS[state.drink]!.height;
    const again = smooth(CHANGE.from, EVENING, t);
    const sunk = mix(mix(NOON, low, smooth(1.2, 5.8, t)), DUSK, smooth(9, 12.6, t));
    goal.height = mix(sunk, NOON, again);
    goal.bearing = mix(mix(beside, side * 0.17, smooth(1.1, 4, t)), beside, again);
    goal.zoom =
      mix(NEAR, 0.86, smooth(4.6, 7.4, t)) * (1 - smooth(8.4, 11, t)) + NEAR * smooth(15.2, 17, t);
    if (t < 0.1) {
      side = Math.sin((sailing * Math.PI) / EVENING) < 0 ? -1 : 1;
    }
    goal.shown = smooth(2.2, 3.8, t) * (1 - smooth(CHANGE.from, CHANGE.to, t));
    goal.lift = 1 - smooth(4.4, 6.6, t) + smooth(15.2, 17, t);
    moon = t > 11 && t < CHANGE.from;
  };

  return {
    state,
    goal,
    release,
    serve,
    /**
     * The milk that comes in with the next steps, with its place, radius and velocity: a drop that
     * has just landed, the thread that follows it, or none. Ends the pushes so far too.
     */
    take(steps: number) {
      const { drop, since, stir } = state;
      // A push is shared among the steps, and what is left of it works on in each
      const share = pushed ? 1 / steps : 1;
      const shared = [stir.px * share, stir.py * share, stir.pz * share] as const;
      pushed = false;
      const milk = landing;
      landing = 0;
      const head = since < 0.12;
      const thread = since > THREAD.from && since < THREAD.to;
      const moves: readonly [number, number, number] = head
        ? [0.75 * brought, -2.5 * brought, 0.35 * brought]
        : thread
          ? [0.15 * brought, -1.1 * brought, 0.05 * brought]
          : [0, 0, 0];
      const sway = thread ? 0.06 * Math.sin(since * 17) : 0;
      return {
        x: drop.x + sway,
        z: drop.z + sway * 0.5,
        radius: head ? HEAD : THREAD.radius,
        density: milk > 0 ? milk * 14 : thread ? THREAD.density * steps * brought : 0,
        moves,
        push: shared,
      };
    },
    /** How fast the milk settles now, per second. */
    get settling() {
      const { from, over, rate } = SETTLE;
      return rate * smooth(from, from + over, state.since) * smooth(1.2, 4.5, state.calm);
    },
    /** How far the settled milk has spread to where the plume never went. */
    get spread() {
      return smooth(SETTLE.from + 1, SETTLE.from + 1 + SETTLE.spreads, state.since) ** 2;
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
      goal.lift = 0;
      goal.shown = 1;
    },
    /** Sends the torch to a bearing, no further round to the left than `least`, and a height. */
    aim(bearing: number, height: number, least: number) {
      slow = false;
      goal.bearing = clamp(bearing, Math.max(least, -BEARING), BEARING);
      goal.height = clamp(height, HEIGHTS[0], HEIGHTS[1]);
    },
    push,
    stir() {
      stirring = STIR.lasts;
      onSound('stir');
    },
    /** Drops the olive in, or takes it out. */
    toggleOlive() {
      moon = !moon;
      onSound('olive');
    },
    /** Moves everything on by a frame of `dt` seconds, for a picture that is `tall` or wide. */
    update(dt: number, tall: boolean) {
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
        } else if (!open) {
          open = true;
          serve(state.drink);
        }
        play(played, tall ? BESIDE.tall : BESIDE.wide);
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
      const bead = !falling && state.since < BEAD.lasts;
      state.drop.radius = falling ? DROP : bead ? BEAD.radius : 0;
      if (bead) {
        state.drop.y = TOP + state.since * (BEAD.speed - 0.5 * BEAD.pull * state.since);
      }
      if (falling) {
        speed += FALL * dt;
        state.drop.y -= speed * dt;
        if (state.drop.y < TOP + 0.02) {
          falling = false;
          landing = Math.min(dose, MOST_MILK - state.milk);
          brought = landing / dose;
          state.milk += landing;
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
        const strength = 0.22 * dt * 60 * smooth(0, 0.4, stirring);
        const r = INNER * 0.5;
        push(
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
      state.shown += (goal.shown - state.shown) * clock.ease(dt, 5);
      state.lift += (goal.lift - state.lift) * clock.ease(dt, 5);
      state.used += (state.milk - state.used) * clock.ease(dt, state.milk > state.used ? 0.55 : 2);
      state.swell += (1 - state.swell) * clock.ease(dt, 0.7);
      state.olive += ((moon ? SEA + MOON : OUT) - state.olive) * clock.ease(dt, 3.4);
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

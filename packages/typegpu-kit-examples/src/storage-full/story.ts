import { d } from 'typegpu';

/** The loop's scenes: files pour in, a heart takes the last gap, the case is full, a photo arrives, it presses, it bursts. */
export type Scene = 'fill' | 'last' | 'full' | 'arrive' | 'press' | 'burst' | 'alone';

/** Seconds of each scene but `fill` and `last`, which wait for the measured share. */
const LENGTHS = { full: 0.6, arrive: 0.6, press: 1.05, burst: 1, alone: 2.3 } as const;
const NEXT = {
  full: 'arrive',
  arrive: 'press',
  press: 'burst',
  burst: 'alone',
  alone: 'fill',
} as const satisfies Record<keyof typeof LENGTHS, Scene>;
/** A measured share this close to 1 leaves less than a cell or two open. */
const FULL = 0.99997;
/** With the last gap open, the rest is full above this share. */
const SETTLED = 0.99;
/** How long after a touch the story goes on alone. */
const PATIENCE = 4;
/** Extra files a full case takes before it bursts. */
const STRAIN = 6;
const REST = { gap: 0.01, swell: 0.016 };

/** The gap the heart takes, in world units. */
export const LAST = { x: -0.42, y: 0.04, radius: 0.118 };
/** Where the heart comes in, above the page, and how long until it drops into the gap. */
const HIGH = -1.4;
const HOVER = 0.78;
/** How far over the gap it waits. */
const ABOVE = 0.3;

/** Orders for one step, as `Step` numbers them. */
export const ORDER = { none: 0, take: 1, bring: 2, release: 3, add: 4, heart: 5 };
export const SWEEP = { none: 0, burst: 1, tidy: 2 };

/** Runs the loop, and lets a hand interrupt it. Keeps what the simulation reads each step. */
export function createStory(options: { pace: () => number }) {
  let scene: Scene = 'fill';
  /** Seconds into the scene. */
  let at = 0.5;
  let touched = Infinity;
  let holding = false;
  /** Seconds since the hand closed, and whether it found a file. */
  let grabbed = 0;
  let lifted = false;
  let extra = 0;
  let note = '';
  let noted = 0;
  let speed = 0;
  let sinceTaken = 9;
  let refill = -9;
  /** The measured share when space was asked for, and its lowest since. */
  let asked = 0;
  let lowest = 0;
  /** How long the case has been full but for the last gap. */
  let waiting = 0;
  /** Whether the heart is still over its gap. */
  let hovering = false;
  const orders: { order: number; hand?: d.v2f }[] = [];

  const state = {
    gap: 0.05,
    swell: 0,
    births: 6,
    bulge: 0,
    shake: 0,
    /** What the photo adds past 100 %, from 0 to 1. */
    over: 0,
    open: 1,
    hand: d.vec2f(0, -2),
    status: 'Adding 47 screenshots',
    sweep: SWEEP.none,
    last: LAST.radius,
    awe: 0,
    /** How far the light narrows to the last gap, from 0 to 1. */
    spot: 0,
    /** The kick the number gets at 100 %, fading from 1. */
    kick: 0,
    order: ORDER.none,
  };

  const enter = (next: Scene) => {
    scene = next;
    at = 0;
    waiting = 0;
    noted = 0;
    hovering = next === 'last';
    if (next === 'full') state.kick = 1;
    if (hovering) orders.push({ order: ORDER.heart, hand: d.vec2f(LAST.x, HIGH) });
    if (next === 'arrive') orders.push({ order: ORDER.bring, hand: d.vec2f(0.1, -1.9) });
    if (next === 'press') orders.push({ order: ORDER.release });
    if (next === 'burst') {
      state.sweep = SWEEP.burst;
      extra = 0;
      // The burst takes what the hand holds
      holding = false;
    }
  };

  const letGo = () => {
    if (hovering) orders.push({ order: ORDER.release });
    hovering = false;
  };

  const touch = () => {
    touched = 0;
    letGo();
    if (scene === 'arrive') {
      orders.push({ order: ORDER.release });
      scene = 'full';
      at = 0;
    }
  };

  const say = (text: string, seconds: number) => {
    note = text;
    noted = seconds;
  };

  return {
    state,
    get scene() {
      return scene;
    },
    /** Whether one gap is left, which every Other watches. */
    get waiting() {
      return scene === 'last' || waiting > 0;
    },
    /** Whether room was just made, so the number shows it. */
    get freeing() {
      return refill > -0.4 || sinceTaken < 1.6;
    },
    get holding() {
      return holding;
    },

    update(dt: number, share: number, held: boolean) {
      const pace = options.pace();
      at += dt * (scene === 'fill' ? pace : 1);
      touched += dt;
      sinceTaken += dt;
      refill -= dt;
      noted -= dt;
      grabbed += dt;
      // The counts tell a moment later whether the hand found a file
      if (grabbed > 0.2) lifted = holding && held;
      if (refill > 0) {
        lowest = Math.min(lowest, share);
        const freed = ((asked - lowest) * 100).toFixed(1);
        if (refill < 0.4 && freed !== '0.0') note = `Freed ${freed}%. Other took it`;
      }
      const alone = touched > PATIENCE && !holding;

      if (scene === 'fill') {
        state.gap = Math.max(REST.gap, 0.24 * Math.exp(-at * 1.0));
        state.births = at < 1 ? 2 : 4;
        state.last = LAST.radius;
        // The files swell shut the last slivers, slower as they close
        state.swell = REST.swell * Math.min(Math.max((at - 3.2) / 1.2, 0), 1) ** 1.6;
        const settled = !holding && ((at > 4.3 && share > SETTLED) || at > 9);
        waiting = settled ? waiting + dt : 0;
        if (waiting > 0.35) enter('last');
      } else if (scene === 'last') {
        if (at > HOVER) letGo();
        if ((share > FULL && at > HOVER + 0.25) || at > 3) enter('full');
      } else if (scene !== 'full' || (alone && share > 0.98)) {
        if (at > LENGTHS[scene]) enter(NEXT[scene]);
      }
      if (scene !== 'fill' && !hovering) state.last = 0;
      if (scene === 'last') {
        state.births = 0;
        state.swell = REST.swell * (1 + Math.min(Math.max(at - HOVER - 0.2, 0) * 2, 0.5));
      }
      if (scene === 'full' || scene === 'arrive' || scene === 'press') {
        state.births = 3;
        // The room a bulge makes goes to fewer, larger files
        state.gap = scene === 'press' || extra > 0 ? 0.026 : REST.gap;
      }
      if (scene === 'burst' || scene === 'alone') {
        state.births = 0;
        state.swell = 0;
        state.gap = 1;
      }
      // Neighbours get a moment to take the room of a file that left, before new ones do
      if (lifted || sinceTaken < 1.2 || refill > 0) state.births = 0;

      if (scene === 'last' && hovering) {
        // Down to over the gap, a wait, then in at once
        const t = Math.min(at / 0.4, 1);
        const waits = LAST.y - ABOVE;
        const fall = Math.min(Math.max((at - HOVER + 0.12) / 0.1, 0), 1) ** 2;
        state.hand = d.vec2f(LAST.x, HIGH + (waits - HIGH) * (1 - (1 - t) ** 3) + ABOVE * fall);
      }
      if (scene === 'arrive') {
        const t = Math.min(at / (LENGTHS.arrive - 0.08), 1);
        state.hand = d.vec2f(0.1 - 0.4 * t * t, -1.9 + 1.88 * (1 - (1 - t) ** 3));
      }
      const pressing = scene === 'press' ? Math.min(at / 0.9, 1) : 0;
      const past = Math.max(pressing, extra * 0.08);
      state.over += (past - state.over) * Math.min(dt * 9, 1);
      if (scene === 'burst') state.over = 0;

      // The sides give on a spring, so a burst snaps them back past flat
      const goal = scene === 'burst' ? 0 : pressing * 0.17 + extra * 0.026;
      speed += ((goal - state.bulge) * 260 - speed * 13) * dt;
      state.bulge = Math.min(Math.max(state.bulge + speed * dt, -0.05), 0.24);
      state.shake = pressing ** 2 + (extra / STRAIN) ** 2 * 0.5;

      const gasp = scene === 'arrive' || scene === 'press' || scene === 'burst' ? 1 : 0;
      state.awe += (gasp - state.awe) * Math.min(dt * 12, 1);
      const narrow = waiting > 0 || (scene === 'last' && at < HOVER + 0.15) ? 1 : 0;
      state.spot += (narrow - state.spot) * Math.min(dt * 9, 1);
      state.kick *= Math.exp(-dt * 7);
      const blinking = scene === 'alone' ? (at * 1.5) % 1 : 1;
      state.open = Math.abs(Math.min(blinking / 0.07, 1) * 2 - 1);

      if (noted > 0) state.status = note;
      else if (scene === 'fill')
        state.status = at < 2.4 ? 'Adding 47 screenshots' : 'Making it fit';
      else if (scene === 'last') state.status = 'One gap left';
      else if (scene === 'full') state.status = share > 0.99 ? 'No space left' : 'Making it fit';
      else if (scene === 'burst') state.status = 'Storage almost empty';
      else if (scene !== 'alone') state.status = 'Storage full';
      else state.status = '1 item left';
    },

    /** The next order for the simulation, taken once a step. */
    take() {
      // A sweep ends its step before orders are read, so they wait
      if (state.sweep !== SWEEP.none) {
        state.order = ORDER.none;
        return;
      }
      const next = orders.shift();
      state.order = next?.order ?? ORDER.none;
      if (next?.hand) state.hand = next.hand;
    },

    add(point: d.v2f, share: number) {
      if (scene === 'burst') return;
      touch();
      // The first file beside Other starts the next load
      if (scene === 'alone') enter('fill');
      if (scene === 'full' && share > 0.99) extra += 1;
      if (extra >= STRAIN) {
        enter('burst');
        return;
      }
      orders.push({ order: ORDER.add, hand: point });
      if (extra === 0) return;
      say(['One more', 'It is fine', 'Still fits', 'Nearly', 'Oh no'][extra - 1] ?? '', 1.5);
    },

    grab(point: d.v2f) {
      touch();
      holding = true;
      lifted = true;
      grabbed = 0;
      orders.push({ order: ORDER.take, hand: point });
    },

    carry(point: d.v2f) {
      touched = 0;
      state.hand = point;
    },

    drop() {
      if (!holding) return;
      holding = false;
      if (lifted) sinceTaken = 0;
      lifted = false;
      orders.push({ order: ORDER.release });
    },

    /** Deletes a few tiny files, whose room is gone as fast. */
    tidy(share: number) {
      if (state.sweep === SWEEP.burst) return;
      touch();
      if (scene === 'burst' || scene === 'alone' || share < 0.5) {
        say('Nothing left to free but Other', 2);
        return;
      }
      state.sweep = SWEEP.tidy;
      extra = Math.max(extra - 1, 0);
      refill = 0.7;
      asked = share;
      lowest = share;
      say('Freeing up space', 2.4);
    },
  };
}

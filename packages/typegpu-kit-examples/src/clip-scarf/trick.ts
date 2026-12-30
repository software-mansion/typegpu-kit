// The trick a hand performs while nobody touches: silk after silk, a knot that sticks, what the
// clipboard should not have had in it, and a hurried undo

import * as coroutines from '@typegpu/kit/coroutines';
import { BOXERS, CARDS, COLOUR } from './designs.ts';
import type { Desk } from './desk.ts';
import { SPAN, STUB } from './silk.ts';

/** Height the hand carries silk at, over the desk, and where it takes hold at the slot. */
export const LIFT = 1.55;
const TAKE = 0.75;
/** How far along the silk from the slot it takes hold. */
const GRIP = 0.4;

/** The most silks it pulls out before the one that jams. */
const FARTHEST = 14;

export type Point = [number, number, number];

/** The performing hand and what it wants of the rope. */
export interface Performer {
  /** Where it is, in the world. */
  at: Point;
  closed: boolean;
  /** 1 to take hold in this frame. */
  start: boolean;
  /** The most rope it means to pull out, and how far from the slot it takes hold. */
  most: number;
  reach: number;
  /** Whether what lies about has to make way for what comes. */
  clearing: boolean;
  /** Held still by what it sees. */
  staring: boolean;
}

/** What a performance can do to the clipboard. */
export interface Stage {
  readonly desk: Desk;
  /** Rope paid out so far. */
  readonly feed: () => number;
  readonly history: () => readonly number[];
  readonly press: (button: 'paste' | 'undo') => void;
  readonly undo: () => void;
  readonly copy: (card: number) => void;
  /** Whether a copy is still on its way into the button. */
  readonly copying: () => boolean;
  /** Puts the history back as it was. */
  readonly restore: () => void;
}

export const ease = (t: number) => t * t * (3 - 2 * t);

export function createTrick({ desk, feed, history, press, undo, copy, copying, restore }: Stage) {
  const hand: Performer = {
    at: [0, LIFT, 0],
    closed: false,
    start: false,
    most: Infinity,
    reach: GRIP,
    clearing: false,
    staring: false,
  };
  let tossed = 0;

  function* move(to: Point, seconds: number, arc = 0, enough = () => false) {
    const from: Point = [...hand.at];
    for (let t = 0; t < seconds && !enough();) {
      t += yield* coroutines.nextFrame();
      const k = ease(Math.min(1, t / seconds));
      for (const i of [0, 1, 2] as const) hand.at[i] = from[i] + (to[i] - from[i]) * k;
      hand.at[1] += Math.sin(k * Math.PI) * arc;
    }
  }
  const wait = coroutines.seconds;
  const wide = () => desk.layout.half > 5;
  const slot = (): Point => {
    const [x, y, z] = desk.mouth;
    return [x + 0.35, y + TAKE, z + 0.05];
  };
  const spot = (at: number): Point => {
    const { pulls } = desk.layout;
    const { x, z } = pulls[at % pulls.length]!;
    return [x, LIFT, z];
  };
  const grab = (reach = GRIP) => {
    Object.assign(hand, { closed: true, start: true, reach });
  };
  const out = () => Math.floor(feed() / SPAN);
  const tidy = () => feed() <= STUB + 0.4;

  /** One long pull shows three silks. The rest come hand over hand, until a knot sticks. */
  function* pull(warm: boolean, stuck: () => boolean): coroutines.Routine {
    let holding = warm;
    if (!holding) {
      yield* move(slot(), 0.35, 0.3);
      yield* wait(0.05);
    }
    for (let k = 0; !stuck() && k < 16; k++) {
      if (!holding) {
        hand.at = slot();
        grab();
      }
      holding = false;
      const to = spot(k);
      yield* move(to, k === 0 ? 1.2 : Math.max(0.5, 0.82 - k * 0.07), k === 0 ? 0.9 : 0.35, stuck);
      if (k === 0) {
        // A little slack, so the silks open and can be read
        yield* move(wide() ? [to[0] - 0.95, LIFT - 0.2, to[2]] : [to[0], LIFT, to[2] - 1.2], 0.3);
        yield* wait(0.6);
      }
      hand.closed = false;
      if (!stuck()) yield* move(slot(), k === 0 ? 0.34 : 0.26, 0.5);
    }
  }

  /** A tug, and then with everything it has. */
  function* tug(jam: number): coroutines.Routine {
    const [x, , z] = desk.mouth;
    const far: Point = wide() ? [x + 7.9, 2.1, z - 0.1] : [x + 5.3, 2.5, z + 1.7];
    const reach = wide() ? 2.6 : 0.6;
    const along = (share: number, aside = 0, lift = 0): Point => [
      x + (far[0] - x) * share,
      LIFT + lift,
      z + (far[2] - z) * share + aside,
    ];
    const taut = reach / Math.hypot(far[0] - x, far[2] - z);
    const through = () => out() >= jam;
    hand.clearing = true;
    while (!through()) {
      hand.closed = false;
      yield* move(along(taut * 0.6), 0.32, 0.4);
      grab(reach);
      yield* move(along(taut), 0.22);
      yield* move(along(taut + 0.08, 0.9), 0.13);
      yield* wait(0.2);
      yield* move(along(taut - 0.06), 0.18);
      hand.most = (jam + 1) * SPAN + (wide() ? 1.9 : 1);
      for (let k = 0; k < 12 && !through(); k++) {
        yield* move(along(taut + 0.16 + k * 0.05), 0.2, 0, through);
      }
    }
    hand.reach = GRIP;
    hand.staring = true;
    yield* move(far, 0.45);
    hand.clearing = false;
    yield* wait(1.8);
  }

  /** Mortified, it bolts for Undo, and the last of the rope nearly takes it along. */
  function* repent(): coroutines.Routine {
    hand.closed = false;
    const { x, z } = desk.layout.undo;
    const button: Point = [x + 0.95, 0.5, z + 0.2];
    yield* move(button, 0.38, 0.2);
    press('undo');
    yield* wait(0.18);
    hand.staring = false;
    undo();
    hand.most = Infinity;
    while (!tidy()) yield* coroutines.nextFrame();
    const [sx, , sz] = desk.mouth;
    yield* move(
      [button[0] + (sx - button[0]) * 0.4, 0.8, button[2] + (sz - button[2]) * 0.4],
      0.09,
    );
    yield* move(button, 0.2);
  }

  return {
    hand,
    slot,
    *perform(warm: boolean): coroutines.Routine {
      // Whatever a visitor left out goes back in before the trick
      if (!warm) while (!tidy()) yield* coroutines.nextFrame();
      for (let first = warm; ; first = false) {
        // A visitor's copies may have pushed the point of it out of reach
        const at = history().indexOf(BOXERS);
        if (at < 3 || at > FARTHEST) restore();
        const jam = history().indexOf(BOXERS);
        hand.most = jam * SPAN - 0.015;
        yield* pull(first, () => out() >= jam - 1);
        yield* wait(0.15);
        yield* tug(jam);
        yield* repent();
        // And it copies something decent
        const { x, z } = desk.layout.cards[CARDS.indexOf(COLOUR)]!;
        yield* move([x + 0.3, 0.4, z + 0.2], 0.3, 0.2);
        copy(CARDS.indexOf(COLOUR));
        yield* wait(0.25);
        yield* move([desk.mouth[0] + 1.3, LIFT, desk.mouth[2] + 0.9], 0.45, 0.2);
        while (copying()) yield* coroutines.nextFrame();
        restore();
      }
    },
    /** Throws out the next silk, for a tap on Paste. */
    *toss(): coroutines.Routine {
      hand.at = slot();
      grab();
      const [x, y, z] = spot(tossed++);
      yield* move([x, y + 0.6, z], 0.3, 1.2);
      yield* coroutines.nextFrame();
      hand.closed = false;
    },
    /** Lets go of everything, for a hand that takes over. */
    drop() {
      Object.assign(hand, { closed: false, start: false, reach: GRIP });
      Object.assign(hand, { most: Infinity, clearing: false, staring: false });
    },
  };
}
export type Trick = ReturnType<typeof createTrick>;

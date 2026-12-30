// The meeting's hour: dragged by hand, or by the idle loop, which sweeps the day, comes back to the
// best hour there is, tries to wake the one who is missing, and gives up. Reads no GPU

import type { Act } from './cast.ts';

/** Seconds into the idle loop when each thing happens. */
const LOOP = {
  swept: 4.5,
  best: 5.5,
  reach: 5.85,
  tap: 6.4,
  leave: 7.1,
  press: 7.75,
  send: 7.95,
  back: 11.8,
  end: 12.6,
};
/** The hours the sweep runs between, and the one that works for eight. */
const DAY = { from: 0.4, to: 23.4, best: 12.1 };
/** The colleague asleep at that hour. */
export const MISSING = 0;
/** Seconds after a touch until the idle loop goes on, and how long a letter keeps by hand. */
const REST = 3.5;
const KEEP = 6;
/** Seconds the skies take to part, and to meet again. */
const PART = { away: 1.9, back: 0.75 };
/** Where between the shared hour and their own a colleague's letter lands. */
const LANDS = 0.53;

const between = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (t: number) => {
  const x = between(t);
  return x * x * x * (x * (x * 6 - 15) + 10);
};
const wrap = (hour: number) => ((hour % 24) + 24) % 24;

/** The sweep's hour at a share of its time: pushed along in three strokes, as a hand would. */
const sweepAt = (share: number) => {
  const x = between(share);
  return DAY.from + (DAY.to - DAY.from) * (x - Math.sin(x * Math.PI * 6) * 0.034);
};

/** The hour the idle loop wants at `clock` seconds. */
const plannedAt = (clock: number) => {
  if (clock < LOOP.swept) return sweepAt(clock / LOOP.swept);
  const back = smooth((clock - LOOP.swept) / (LOOP.best - LOOP.swept));
  return DAY.to + (DAY.best - DAY.to) * back;
};

/** What the loop's own pointer goes to. */
export type Aim = 'playhead' | 'missing' | 'button';

export type Show = ReturnType<typeof createShow>;

/** Runs the hour for `count` colleagues. */
export function createShow(count: number) {
  let hour = DAY.from;
  let wanted = hour;
  let clock = 0;
  let held = false;
  /** Seconds left before the idle loop takes over. */
  let rest = 0;
  /** Seconds since the letter was sent by hand, or -1. */
  let sent = -1;
  /** 0 with one hour for all, 1 with one each. */
  let apart = 0;
  let leaving = false;
  let pressed = 0;
  /** How far the loop's pointer shows. */
  let ghost = 1;
  /** Each colleague's own hour, and seconds left of being poked. */
  let own: readonly number[] = Array.from({ length: count }, () => 12);
  const pokes = new Float32Array(count);

  const touch = () => {
    rest = REST;
    sent = -1;
  };
  /** How far a colleague is on the way to their own hour. They leave one after another. */
  const wayOf = (i: number) => apart * 1.5 - (i / count) * 0.5;

  /** One frame of the idle loop. Returns whether the button is down and the letter is out. */
  const play = (dt: number) => {
    const before = clock;
    clock += dt;
    if (clock >= LOOP.end) clock -= LOOP.end;
    if (before < LOOP.tap && clock >= LOOP.tap) pokes[MISSING] = 1.15;
    const letter = clock > LOOP.send && clock < LOOP.back;
    // With everyone at their own hour, the shared one goes back to the start unseen
    if (clock > LOOP.back || (letter && apart === 1)) hour = DAY.from;
    else hour += (plannedAt(clock) - hour) * (1 - Math.exp(-dt * 18));
    wanted = hour;
    return { down: clock > LOOP.press && clock < LOOP.send, letter };
  };

  /** One frame under a hand, or resting after one. */
  const follow = (dt: number) => {
    hour += (wanted - hour) * (1 - Math.exp(-dt * 16));
    const turns = hour - wrap(hour);
    hour -= turns;
    wanted -= turns;
    if (sent < 0) return { down: false, letter: false };
    sent += dt;
    return { down: sent < 0.22, letter: sent > 0.15 && rest > PART.back };
  };

  return {
    hold() {
      held = true;
      wanted = hour;
      touch();
    },
    release() {
      held = false;
      rest = REST;
    },
    /** Slides the hour to `to`, on the same day. */
    seek(to: number) {
      touch();
      wanted = Math.min(23.98, Math.max(0, to));
    },
    /** Moves the hour, round the clock and past midnight. */
    nudge(by: number) {
      touch();
      wanted += by;
    },
    /** Makes it an email. */
    send() {
      sent = 0;
      rest = KEEP;
    },
    poke(i: number) {
      pokes[i] = 1.5;
      rest = Math.max(rest, REST);
    },
    /** Sets the hour each colleague would choose. */
    prefer(hours: readonly number[]) {
      own = hours;
    },

    get hour() {
      return wrap(hour);
    },
    get pressed() {
      return pressed;
    },
    get ghost() {
      return ghost;
    },
    get aim(): Aim {
      if (clock > LOOP.reach && clock < LOOP.leave) return 'missing';
      return clock >= LOOP.leave && clock < LOOP.back ? 'button' : 'playhead';
    },
    /** 1 as the loop's pointer taps, or holds the playhead. */
    get tapping() {
      return clock < LOOP.reach || Math.abs(clock - LOOP.tap) < 0.1 || pressed > 0.5 ? 1 : 0;
    },
    get done() {
      return smooth(apart * 1.4 - 0.4);
    },
    /** A colleague's hour, from 0 to 24. */
    hourOf: (i: number) => wrap(hour) + (own[i]! - wrap(hour)) * smooth(wayOf(i)),
    mailed: (i: number) => wayOf(i) > LANDS,
    poked: (i: number) => pokes[i]! > 0,
    /** How far a colleague's letter has flown, from 0 to 1, or -1 while none is on its way. */
    letterOf(i: number) {
      const way = wayOf(i) / LANDS;
      return leaving && way > 0 && way < 1.25 ? way : -1;
    },
    /** What someone is seen doing, given their plan and how they take the news. */
    actOf(i: number, planned: Act, relieved: Act): Act {
      if (wayOf(i) > LANDS) return relieved;
      if (pokes[i]! <= 0 || planned === 'dog') return planned;
      return planned === 'asleep' ? 'yawn' : 'party';
    },

    update(dt: number, pace: number) {
      for (let i = 0; i < count; i++) pokes[i] = Math.max(0, pokes[i]! - dt);
      const resting = rest > 0;
      if (!held) rest = Math.max(0, rest - dt);
      const idle = !held && rest === 0;
      if (idle && resting) {
        // The loop goes on from the hour the hand left
        sent = -1;
        clock = 0;
        while (clock < LOOP.swept && sweepAt(clock / LOOP.swept) < wrap(hour)) clock += 0.02;
      }
      const { down, letter } = idle ? play(dt * pace) : follow(dt);
      ghost += ((idle && pace > 0 ? 1 : 0) - ghost) * (1 - Math.exp(-dt * 9));
      pressed += ((down ? 1 : 0) - pressed) * (1 - Math.exp(-dt * 30));
      leaving = letter;
      apart = between(apart + (letter ? dt / PART.away : -dt / PART.back));
    },
  };
}

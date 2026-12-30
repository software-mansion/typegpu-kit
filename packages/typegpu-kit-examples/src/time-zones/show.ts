// The meeting's hour: dragged by hand, or by the idle loop, which starts at the best hour there is,
// tries the whole day, comes back, asks the one who is missing, and gives up. Reads no GPU

import type { Act } from './cast.ts';

/** Seconds into the idle loop when each thing happens. */
const LOOP = {
  start: 0.65,
  swept: 4.1,
  reach: 4.25,
  tap: 4.8,
  leave: 5.95,
  press: 6.5,
  send: 6.7,
  back: 10.9,
  end: 12.2,
};
/** Seconds after a touch until the idle loop goes on, and for which a letter sent by hand keeps. */
const REST = 3.5;
const KEEP = 6;
/** Seconds the skies take to part, and to meet again. */
const PART = { away: 2.35, back: 0.75 };
/** Seconds of joy at a meeting that is off. */
const GLAD = 1.5;
/** Seconds the next meeting is announced for. */
const AGAIN = 2.15;
/** Where between the shared hour and their own a colleague's letter lands. */
const LANDS = 0.53;

const between = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (t: number) => {
  const x = between(t);
  return x * x * x * (x * (x * 6 - 15) + 10);
};
const wrap = (hour: number) => ((hour % 24) + 24) % 24;

/** The share of a day the loop has swept, pushed along in three strokes, as a hand would. */
const sweptAt = (clock: number) => {
  const x = between((clock - LOOP.start) / (LOOP.swept - LOOP.start));
  return x - Math.sin(x * Math.PI * 6) * 0.034;
};

/** The hour most can join, and who can't. */
export interface Best {
  readonly hour: number;
  readonly missing: number;
}

/** What the loop's own pointer goes to. */
export type Aim = 'playhead' | 'missing' | 'button';

/** Runs the hour for `count` colleagues, given the best one and the hour each would choose. */
export function createShow(count: number, best: Best, own: readonly number[]) {
  let { hour } = best;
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
  /** Seconds left of the next meeting's announcement. */
  let again = 0;
  /** Seconds left of whoever was missing being glad. */
  let yes = 0;
  /** Who was asked last. */
  let asked = best.missing;
  /** Each colleague's seconds left of being asked. */
  const pokes = new Float32Array(count);

  const touch = () => {
    rest = REST;
    sent = -1;
    again = 0;
    yes = 0;
    // A hand that calls the letters back has not called a meeting
    leaving = false;
    // A sweep may be past midnight, but the calendar under a hand never is
    wanted += wrap(hour) - hour;
    hour = wrap(hour);
  };
  /**
   * How far a colleague is on the way to their own hour. They leave one after another, and whoever
   * was missing last.
   */
  const wayOf = (i: number) => {
    const turn = (i - best.missing - 1 + count) % count;
    // The last letter takes its time
    return apart * 1.85 - (turn / count) * 0.5 - (i === best.missing ? 0.32 : 0);
  };
  /** How often in a row the same colleague was asked by hand. */
  let times = 1;
  const poke = (i: number, long: number) => {
    times = 1;
    asked = i;
    pokes[i] = long;
  };

  /** One frame of the idle loop. Returns whether the button is down and the letter is out. */
  const play = (dt: number) => {
    const before = clock;
    clock += dt;
    if (clock >= LOOP.end) clock -= LOOP.end;
    if (before < LOOP.tap && clock >= LOOP.tap) poke(best.missing, 1.4);
    // A day later it is the same hour, so the loop has no seam
    const plan = best.hour + sweptAt(clock) * 24;
    if (clock > LOOP.swept) hour = best.hour;
    else {
      const behind = ((((plan - hour) % 24) + 36) % 24) - 12;
      hour += behind * (1 - Math.exp(-dt * 18));
    }
    wanted = hour;
    return {
      down: clock > LOOP.press && clock < LOOP.send,
      letter: clock > LOOP.send && clock < LOOP.back,
    };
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
      // A tap on the button ends here too, and its letters stay out
      rest = Math.max(rest, REST);
    },
    /** Slides the hour to `to`, on the same day. */
    seek(to: number) {
      touch();
      wanted = Math.min(23.999, Math.max(0, to));
    },
    /** Moves the hour, round the clock and past midnight. */
    nudge(by: number) {
      touch();
      wanted += by;
    },
    /** Makes it an email. */
    send() {
      touch();
      sent = 0;
      rest = KEEP;
    },
    poke(i: number) {
      const row = i === asked && rest > 0 ? times + 1 : 1;
      touch();
      // Those with a letter come back to their desk first
      poke(i, apart > 0 ? 2.2 : 1.5);
      times = row;
    },
    /** Plans another day. */
    plan(nextBest: Best, nextOwn: readonly number[]) {
      best = nextBest;
      own = nextOwn;
      asked = best.missing;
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
    /** A colleague's hour, from 0 to 24. */
    hourOf: (i: number) => wrap(hour) + (own[i]! - wrap(hour)) * smooth(wayOf(i)),
    mailed: (i: number) => wayOf(i) > LANDS,
    get missing() {
      return best.missing;
    },
    /** Who was asked last, and whether they still are. */
    get asked() {
      return asked;
    },
    get times() {
      return times;
    },
    get asking() {
      return yes > 0 || (pokes[asked]! > 0 && wayOf(asked) <= 0);
    },
    /** Whether the next meeting was just called. */
    get again() {
      return again > 0;
    },
    /** Whether a hand is on the page, or was until a moment ago. */
    get handled() {
      return held || rest > 0;
    },
    /** How far the letters are out, from 0 to 1. */
    get apart() {
      return apart;
    },
    /** How far a colleague's letter has flown, from 0 to 1, or -1 while none is on its way. */
    letterOf(i: number) {
      const way = wayOf(i) / LANDS;
      return leaving && way > 0 && way < 1.25 ? way : -1;
    },
    /** What someone is seen doing, given their plan and how they take the news. */
    actOf(i: number, planned: Act, relieved: Act): Act {
      if (wayOf(i) > LANDS) return relieved;
      // To the next meeting they say no without getting up
      if (pokes[i]! <= 0 || planned === 'dog' || again > 0) return planned;
      if (planned === 'asleep' || planned === 'yawn') return 'yawn';
      return planned === 'coffee' ? 'cheers' : planned === 'shades' ? 'shades' : 'party';
    },

    update(dt: number, pace: number) {
      const resting = rest > 0;
      if (!held) rest = Math.max(0, rest - dt);
      const idle = !held && rest === 0;
      if (idle && resting) {
        // The loop goes on from the hour the hand left
        sent = -1;
        clock = LOOP.start;
        const share = wrap(hour - best.hour) / 24;
        while (clock < LOOP.swept && sweptAt(clock) < share) clock += 0.02;
      }
      const { down, letter } = idle ? play(dt * pace) : follow(dt);
      // Nothing stays half done while the loop stands still
      const step = idle ? dt * (pace || 1) : dt;
      for (let i = 0; i < count; i++) pokes[i] = Math.max(0, pokes[i]! - step);
      const missed = wayOf(best.missing) <= LANDS;
      ghost += ((idle && pace > 0 ? 1 : 0) - ghost) * (1 - Math.exp(-dt * 9));
      pressed += ((down ? 1 : 0) - pressed) * (1 - Math.exp(-dt * 30));
      again = Math.max(0, again - step);
      yes = letter ? Math.max(0, yes - step) : 0;
      if (leaving && !letter) {
        again = AGAIN;
        poke(best.missing, AGAIN);
      }
      leaving = letter;
      apart = between(apart + (letter ? step / PART.away : -step / PART.back));
      if (letter && missed && wayOf(best.missing) > LANDS) {
        asked = best.missing;
        times = 1;
        yes = GLAD;
      }
    },
  };
}

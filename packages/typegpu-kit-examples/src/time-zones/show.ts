// The meeting's hour: dragged by hand, or swept through a day by itself, which ends with the only
// answer that works for everyone. Reads no GPU

import type { Act } from './cast.ts';

/** Seconds of the idle loop: the sweep, the press of the button, and when the skies come back. */
const LOOP = { sweep: 6.1, press: 6.45, send: 6.7, back: 10.3, end: 11 };
/** The hours the sweep runs between, inside one day so the playhead never jumps. */
const DAY = { from: 0.4, to: 23.6 };
/** Seconds after a touch until the idle loop goes on, and how long a letter keeps by hand. */
const REST = 3.5;
const KEEP = 5;

const smooth = (t: number) => {
  const x = Math.min(1, Math.max(0, t));
  return x * x * x * (x * (x * 6 - 15) + 10);
};

/** The sweep's hour at a share of its time: pushed along in three strokes, as a hand would. */
const sweepAt = (share: number) => {
  const x = Math.min(1, Math.max(0, share));
  return DAY.from + (DAY.to - DAY.from) * (x - Math.sin(x * Math.PI * 6) * 0.034);
};

export function createShow(golden: number[]) {
  let hour = sweepAt(0);
  let wanted = hour;
  let clock = 0;
  let held = false;
  /** Seconds left before the idle loop takes over. */
  let rest = 0;
  /** Seconds since the letter was sent by hand, or -1. */
  let sent = -1;
  /** 0 with one hour for all, 1 with one each. */
  let apart = 0;
  let pressed = 0;
  const pokes = new Float32Array(golden.length);

  /** How far the loop's pointer shows, and how far it has gone from the playhead to the button. */
  let ghost = 1;
  let travel = 0;

  const touch = () => {
    rest = REST;
    sent = -1;
  };

  /** How far one colleague has gone to their own hour. They leave one after another. */
  const shareOf = (i: number) => smooth(apart * 1.5 - (i / golden.length) * 0.5);

  return {
    golden,

    hold() {
      held = true;
      wanted = hour;
      touch();
    },
    release() {
      held = false;
      rest = REST;
    },
    /** Sets the hour, at once or by letting the playhead slide there. */
    seek(to: number, slide: boolean) {
      touch();
      wanted = Math.min(24, Math.max(0, to));
      if (!slide) hour += (wanted - hour) * 0.6;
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
      pokes[i] = 1.5;
      rest = Math.max(rest, REST);
    },

    get hour() {
      return ((hour % 24) + 24) % 24;
    },
    get pressed() {
      return pressed;
    },
    get ghost() {
      return ghost;
    },
    get travel() {
      return smooth(travel);
    },
    get done() {
      return smooth(apart * 1.4 - 0.4);
    },
    hourOf(this: { golden: number[] }, i: number) {
      const now = ((hour % 24) + 24) % 24;
      return now + (this.golden[i]! - now) * shareOf(i);
    },
    mailed: (i: number) => shareOf(i) > 0.55,
    /** What someone is seen doing, given their plan. */
    actOf(i: number, planned: Act): Act {
      if (pokes[i]! > 0) return planned === 'asleep' ? 'yawn' : planned === 'dog' ? 'dog' : 'party';
      if (shareOf(i) > 0.4) return i === 5 ? 'dog' : 'free';
      return planned;
    },

    update(dt: number, pace: number) {
      for (let i = 0; i < pokes.length; i++) pokes[i] = Math.max(0, pokes[i]! - dt);
      rest = Math.max(0, rest - (held ? 0 : dt));
      let down = false;
      let letter = false;
      if (held || rest > 0) {
        hour += (wanted - hour) * (1 - Math.exp(-dt * 16));
        if (sent >= 0) {
          sent += dt;
          down = sent < 0.22;
          letter = sent > 0.15 && rest > 0.5;
        }
        if (!held && rest === 0) sent = -1;
        // The loop goes on from the hour the hand left
        const now = ((hour % 24) + 24) % 24;
        clock = 0;
        while (clock < LOOP.sweep && sweepAt(clock / LOOP.sweep) < now) clock += 0.02;
      } else if (pace > 0) {
        clock += dt * pace;
        if (clock >= LOOP.end) clock -= LOOP.end;
        const goal = clock > LOOP.back ? DAY.from : sweepAt(clock / LOOP.sweep);
        hour = ((hour % 24) + 24) % 24;
        hour += (goal - hour) * (1 - Math.exp(-dt * (clock > LOOP.send ? 6 : 16)));
        wanted = hour;
        down = clock > LOOP.press && clock < LOOP.send;
        letter = clock > LOOP.send && clock < LOOP.back;
      }
      const idle = !held && rest === 0 && pace > 0;
      ghost += ((idle ? 1 : 0) - ghost) * (1 - Math.exp(-dt * 9));
      const away = clock > LOOP.sweep - 0.25 && clock < LOOP.back - 0.5;
      travel = Math.min(1, Math.max(0, travel + (idle && away ? dt : -dt) / 0.5));
      pressed += ((down ? 1 : 0) - pressed) * (1 - Math.exp(-dt * 30));
      apart = Math.min(1, Math.max(0, apart + (letter ? dt : -dt * 1.8) / 1.1));
    },
  };
}

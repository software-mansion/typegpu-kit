// What the call does by itself while nobody touches it

import type { Call } from './call.ts';
import { BACK, BO, CAST, GERDA, OLIVE, OPENING, SOL } from './cast.ts';

interface Cue {
  readonly at: number;
  readonly run: (call: Call) => void;
}

/** Every line the script has someone say. */
export const SCRIPTED = [
  OPENING,
  BACK,
  'BO, YOU ARE ON MUTE',
  'AS I WAS SAYING',
  'I HAVE EIGHT QUESTIONS',
  'CAN YOU ALL SEE MY SCREEN?',
  'THIS COULD HAVE BEEN AN EMAIL',
];

/** The first eight seconds end as they began, so a clip of them loops. */
const CUES: readonly Cue[] = [
  {
    at: 0,
    run(call) {
      call.shared = false;
      call.hero = GERDA;
      call.connect(OLIVE, 0);
      call.form(GERDA);
      call.mute(BO, true);
      call.say(GERDA, OPENING);
    },
  },
  { at: 2.9, run: (call) => call.say(GERDA, 'BO, YOU ARE ON MUTE') },
  {
    at: 4.7,
    run(call) {
      call.hero = BO;
      call.say(BO, '');
    },
  },
  {
    at: 6.15,
    run(call) {
      call.mute(BO, false);
      call.say(BO, 'ROAR!');
    },
  },
  {
    at: 7.1,
    run(call) {
      call.cue(GERDA, OPENING);
      CAST.forEach((_, who) => {
        if (who !== BO && who !== GERDA) call.form(who, 2.8);
      });
    },
  },
  {
    at: 8,
    run(call) {
      call.form(GERDA);
      call.say(GERDA, 'AS I WAS SAYING');
      call.mute(BO, true);
    },
  },
  {
    at: 11,
    run(call) {
      call.hero = OLIVE;
      call.say(OLIVE, 'I HAVE EIGHT QUESTIONS');
    },
  },
  { at: 13, run: (call) => call.connect(OLIVE, 0.8) },
  { at: 14.6, run: (call) => call.connect(OLIVE, 0) },
  {
    at: 16,
    run(call) {
      call.hero = SOL;
      call.say(SOL, 'CAN YOU ALL SEE MY SCREEN?');
    },
  },
  { at: 17.2, run: (call) => (call.shared = true) },
  {
    at: 21,
    run(call) {
      call.shared = false;
      call.hero = GERDA;
      call.say(GERDA, 'THIS COULD HAVE BEEN AN EMAIL');
    },
  },
];
export const ROUND = 24;

/** Runs the cues in turn while the call is left alone. */
export function createScript(call: Call) {
  let at = 0;
  let next = 0;
  return {
    /** Moves the script on, round and round. */
    update(dt: number) {
      while (next < CUES.length && CUES[next]!.at <= at) CUES[next++]!.run(call);
      at += dt;
      if (at >= ROUND) {
        at -= ROUND;
        next = 0;
      }
    },
    /** Starts it over, for when the viewer has let go. */
    restart() {
      at = 0;
      next = 0;
    },
  };
}

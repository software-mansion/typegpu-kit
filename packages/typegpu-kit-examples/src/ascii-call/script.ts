// What the call does by itself while nobody touches it

import type { Call } from './call.ts';
import { BACK, BO, CAST, GERDA, OLIVE, OPENING, SOL, YOU } from './cast.ts';

interface Cue {
  readonly at: number;
  readonly run: (call: Call) => unknown;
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
      call.connect(OLIVE, 0);
      // Whatever the viewer did to the mics, only Bo's is off
      CAST.forEach((_, who) => {
        if (who !== YOU && call.people[who]!.muted !== (who === BO)) call.mute(who, who === BO);
      });
      call.mic.who = -1;
      call.cue(GERDA, OPENING);
      call.form(GERDA);
      call.say(GERDA, OPENING);
    },
  },
  { at: 2.6, run: (call) => call.say(GERDA, 'BO, YOU ARE ON MUTE') },
  {
    at: 4.3,
    run(call) {
      call.hero = BO;
      call.say(BO, '');
    },
  },
  { at: 5.1, run: (call) => call.fumble(BO) },
  {
    at: 5.7,
    run(call) {
      call.mute(BO, false);
      call.say(BO, 'ROAR!');
    },
  },
  {
    at: 7.2,
    run(call) {
      call.cue(GERDA, OPENING);
      CAST.forEach((_, who) => {
        if (who !== BO && who !== GERDA) call.form(who, 3.2);
      });
    },
  },
  {
    at: 7.8,
    run(call) {
      call.mute(BO, true);
      call.mic.who = -1;
    },
  },
  {
    at: 8,
    run(call) {
      call.form(GERDA);
      call.say(GERDA, 'AS I WAS SAYING');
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
  { at: 13.7, run: (call) => call.connect(OLIVE, 0.4) },
  { at: 14.1, run: (call) => call.connect(OLIVE, 0.7) },
  { at: 14.7, run: (call) => call.connect(OLIVE, 0) },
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
  { at: 24.2, run: (call) => call.hero >= 0 && call.crumble(call.hero) },
];
export const ROUND = 25;
/** Where a round starts over from once the viewer has let go: whoever has the floor goes first. */
const AGAIN = 24.2;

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
      at = AGAIN;
      next = CUES.length - 1;
    },
  };
}

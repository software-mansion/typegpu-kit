// What the call does by itself while nobody touches it

import type { Call } from './call.ts';
import { BACK, BO, CAST, FERN, GERDA, mutedLine, OLIVE, OPENING, SOL, YOU } from './cast.ts';

interface Cue {
  readonly at: number;
  /** `loud` is whoever talks on mute this round. */
  readonly run: (call: Call, loud: number) => unknown;
}

/** Every line the script has someone say. */
export const SCRIPTED = [
  OPENING,
  BACK,
  mutedLine(BO),
  mutedLine(YOU),
  'AS I WAS SAYING',
  'I HAVE EIGHT QUESTIONS',
  'CAN YOU ALL SEE MY SCREEN?',
  'THIS COULD HAVE BEEN AN EMAIL',
];

/** Where a round starts over from once the viewer has let go: whoever has the floor goes first. */
const AGAIN = 24.2;

/** The first eight seconds end as they began, so a clip of them loops. */
const CUES: readonly Cue[] = [
  {
    at: 0,
    run(call, loud) {
      call.shared = false;
      call.connect(OLIVE, 0);
      call.people[OLIVE]!.raised = true;
      // Whatever the viewer did to the mics, only one is off
      CAST.forEach((_, who) => {
        if (call.people[who]!.muted !== (who === loud)) call.mute(who, who === loud);
      });
      call.mic.who = -1;
      call.cue(GERDA, OPENING);
      call.form(GERDA, 1.5);
      call.say(GERDA, OPENING);
    },
  },
  { at: 2, run: (call) => call.uncover(GERDA) },
  { at: 2.9, run: (call, loud) => call.say(GERDA, mutedLine(loud)) },
  {
    at: 4.6,
    run(call, loud) {
      call.hero = loud;
      call.say(loud, '');
    },
  },
  { at: 4.95, run: (call, loud) => call.fumble(loud) },
  {
    at: 5.5,
    run(call, loud) {
      call.mute(loud, false);
      call.say(loud, 'ROAR!');
    },
  },
  // All that is left of them stares at whoever did that
  {
    at: 6.6,
    run(call, loud) {
      CAST.forEach((_, who) => {
        if (who !== loud && who !== FERN) call.blink(who);
      });
    },
  },
  // Sol is late, so that he goes once everyone else is back
  {
    at: 6.95,
    run(call, loud) {
      CAST.forEach((_, who) => {
        if (who !== loud && who !== SOL && who !== FERN) call.form(who, 3);
      });
    },
  },
  {
    at: 7.35,
    run: (call) => call.cue(GERDA, OPENING),
  },
  { at: 7.6, run: (call) => call.form(SOL, 6) },
  {
    at: 7.8,
    run(call, loud) {
      call.mute(loud, true);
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
  { at: 9.4, run: (call) => call.uncover(GERDA) },
  {
    at: 11.4,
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
  { at: AGAIN, run: (call) => call.hero >= 0 && call.crumble(call.hero) },
];
const ROUND = 25;

/** Runs the cues in turn while the call is left alone. `loud` names who talks on mute. */
export function createScript(call: Call, loud: () => number) {
  let at = 0;
  let next = 0;
  /** The same one from a round's start to its end, whatever becomes of a camera. */
  let talker = BO;
  return {
    /** Moves the script on, round and round. */
    update(dt: number) {
      while (next < CUES.length && CUES[next]!.at <= at) {
        if (next === 0) talker = loud();
        CUES[next++]!.run(call, talker);
      }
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

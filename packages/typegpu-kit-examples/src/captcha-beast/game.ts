// The rules, without a GPU: nine squares with shutters, a button, and a cat that will not be
// selected

import { clock } from '@typegpu/kit';
import type { d } from 'typegpu';
import type { Layout } from './layout.ts';
import type { PostureName } from './postures.ts';
import { createRig } from './rig.ts';
import {
  beside,
  BUTTON,
  CENTRE,
  columnOf,
  placeAt,
  rowOf,
  SQUARES,
  wayBetween,
} from './squares.ts';
import { floorOf, walk } from './walk.ts';

/** Seconds in peace until the cat falls asleep. */
const DROWSY = 5;
/** Seconds a verdict on the button takes to be told, and until it thinks again. */
const TOLD = 0.25;
const DOUBT = 2;
const WINK = 2.75;
/** Seconds it lets a hand rest on its button, and seconds its paw hangs over it before the slap. */
const LENIENT = 0.6;
const REACH = 0.4;

/** What the headline says as the cat gets away again and again: a small line and a huge word. */
const DESPAIR = [
  ['That is a', 'tail.'],
  ['Just select the', 'cat.'],
  ['It was right', 'there.'],
  ['Pretty', 'please.'],
  ['Box it in with', 'ticks.'],
  ['Or let it fall', 'asleep.'],
  ['We can do this all', 'day.'],
] as const;
const CORNERED = ['No exit. Tap the', 'cat.'] as const;
export const OPENING = ['Select all squares with a', 'cat.'] as const;

export type Sound = 'tick' | 'flee' | 'land' | 'caught' | 'press' | 'slap' | 'purr';

export function createGame(layout: () => Layout, hear: (sound: Sound) => void) {
  let heading = -1;
  const rig = createRig(floorOf(layout(), CENTRE), heading);
  let cat = CENTRE;
  /** Whether each shutter is closed, and how far it is down. */
  const ticked = Array.from({ length: SQUARES }, () => false);
  const shutters = Array.from({ length: SQUARES }, () => 0);
  /** How green each one is, for a win. */
  const greens = Array.from({ length: SQUARES }, () => 0);
  let words: readonly [string, string] = OPENING;
  let escapes = 0;
  let peace = 0;
  let asleep = false;
  let caught = 0;
  let pushed = 0;
  /** Seconds since the cat passed as human, or 0. */
  let passed = 0;
  let verified = 0;
  /** Seconds it has sat on the button, seconds its paw still hangs there, and whether it falls. */
  let perched = 0;
  let reach = 0;
  let falling = false;
  /** How far the robot is up, 0 to 1. */
  let robot = 0;
  let resting = true;
  let pointer: { x: number; y: number } | undefined;

  const say = (...line: readonly [string, string]) => (words = line);
  const open = (square: number) => !ticked[square];

  /** The way through open squares from the cat's to `to`, if there is one. */
  const wayTo = (to: number) => wayBetween(layout(), cat, to, open);

  /** Ends its peace, and its sleep. */
  const wake = () => {
    peace = 0;
    if (asleep) rig.hold('sit');
    asleep = false;
  };

  /** Sends the cat through `squares`, one after another. */
  const send = (
    squares: readonly number[],
    {
      pace = 2.3,
      going = 'slink',
      rests = 'sit',
      faces,
    }: { pace?: number; going?: PostureName; rests?: PostureName; faces?: number } = {},
  ) => {
    const { knots, facing } = walk(layout(), {
      squares,
      start: rig.trail.last,
      cat,
      heading,
      faces,
    });
    heading = facing;
    cat = squares.at(-1) ?? cat;
    perched = 0;
    reach = 0;
    falling = false;
    resting = false;
    wake();
    rig.go(knots, { pace, going, rests });
  };

  const exits = (square: number) => (square === BUTTON ? [] : beside(square).filter(open));

  /** Slips into a square beside, away from the hand. Returns whether there was one. */
  const flee = () => {
    const free = exits(cat);
    if (free.length === 0) return false;
    const worth = (square: number) => {
      const { x, y } = floorOf(layout(), square);
      const away = pointer ? Math.hypot(x - pointer.x, y + 0.4 - pointer.y) : 0;
      return exits(square).length * 0.6 + away + Math.random() * 0.5;
    };
    const next = free.map((square) => ({ square, worth: worth(square) }));
    next.sort((a, b) => b.worth - a.worth);
    send([next[0]!.square], { rests: 'smug' });
    hear('flee');
    return true;
  };

  const complain = () => {
    const [small, big] = DESPAIR[escapes % DESPAIR.length]!;
    say(small, big);
    escapes++;
  };

  const reset = () => {
    ticked.fill(false);
    passed = 0;
    escapes = 0;
    caught = 0;
    wake();
    say(...OPENING);
  };
  /** Opens every square for a new round, and calls the cat off the button. */
  const again = () => {
    reset();
    if (cat === BUTTON) send(wayTo(CENTRE)!, { faces: -1 });
  };
  /** Lets the cat pass as human. */
  const verify = () => {
    passed = 1e-3;
    pushed = 1;
    hear('slap');
  };

  const win = () => {
    caught = 1e-3;
    ticked[cat] = false;
    say(asleep ? 'Smooth. You are' : 'Caught. You are', 'human.');
    rig.hold('sit');
    hear('caught');
  };

  const game = {
    rig,
    shutters,
    ticked,
    say,
    send,
    wayTo,
    reset,
    again,
    get words() {
      return words;
    },
    get cat() {
      return cat;
    },
    get asleep() {
      return asleep;
    },
    /** Seconds since the cat was caught, or 0. */
    get caught() {
      return caught;
    },
    /** How far the button is down, 0 to 1. */
    get pushed() {
      return pushed;
    },
    /** How far the button has turned green, 0 to 1. */
    get verified() {
      return verified;
    },
    /** Whether there is a verdict. */
    get decided() {
      return caught > 0 || passed > 0;
    },
    get greens() {
      return greens;
    },
    /** How far the robot is up behind the squares, 0 to 1. */
    get robot() {
      return robot;
    },
    /** Lets the cat press its button, before anyone else does. */
    slap() {
      if (cat === BUTTON && !passed && !reach && !falling) reach = REACH;
    },
    /** Where the hand is, until the cat has had peace for a while. */
    get hand() {
      return peace < 2.5 ? pointer : undefined;
    },
    tick(square: number, on: boolean) {
      ticked[square] = on;
      if (on) rig.shake();
      hear('tick');
    },

    /** Moves the hand over the board. */
    point(x: number, y: number) {
      // It sleeps only while the hand is still
      if (!pointer || Math.hypot(x - pointer.x, y - pointer.y) > 0.01) peace = 0;
      pointer = { x, y };
      if (caught || asleep || !rig.arrived) return;
      if (cat !== BUTTON && placeAt(layout(), x, y) === cat && flee()) complain();
    },
    leave() {
      pointer = undefined;
    },
    press(x: number, y: number) {
      if (caught || passed) {
        if (caught + passed > 0.8) again();
        return;
      }
      pointer = { x, y };
      const place = placeAt(layout(), x, y);
      if (place === undefined) return;
      if (place === cat && place !== BUTTON && (asleep || exits(cat).length === 0)) {
        if (rig.arrived) win();
        return;
      }
      if (place === BUTTON) {
        if (cat === BUTTON) {
          game.slap();
          return;
        }
        pushed = 1;
        hear('press');
        const way = wayTo(BUTTON);
        if (way) {
          send(way, { pace: 3.2, rests: 'perch', faces: -1 });
          say('The cat says', 'no.');
        } else {
          say('No way through for the', 'cat.');
        }
        return;
      }
      if (place === cat && flee()) complain();
      wake();
      game.tick(place, !ticked[place]);
      if (cat !== BUTTON && place !== cat && ticked[place] && exits(cat).length === 0)
        words = CORNERED;
      else if (words === CORNERED) say(...OPENING);
    },

    /**
     * Moves on by `dt`. The cat looks at `look`, or at us without one, and falls asleep in peace
     * unless it is `awake`.
     */
    update(dt: number, eye: d.v3f, look: { x: number; y: number } | undefined, awake: boolean) {
      if (caught) caught += dt;
      if (passed) {
        const before = passed;
        passed += dt;
        if (before < TOLD && passed >= TOLD) say('The cat is', 'human.');
        if (before < DOUBT && passed >= DOUBT) say('You are a', 'robot.');
      }
      if (cat === BUTTON && rig.gathered && !passed) {
        perched += dt;
        const near = pointer && placeAt(layout(), pointer.x, pointer.y) === BUTTON;
        if (!awake && near && perched > LENIENT) game.slap();
        if (reach > 0) {
          reach -= dt;
          falling = reach <= 0;
          if (falling) rig.slap();
          else rig.poise(true);
        } else if (falling && rig.planted) {
          falling = false;
          verify();
        }
      }
      if (rig.gathered && !resting) {
        resting = true;
        hear('land');
      }
      if (resting && !caught) peace += dt;
      if (!asleep && peace > DROWSY && !awake && cat !== BUTTON) {
        asleep = true;
        rig.hold('sleep');
        say('Shh. Tap the', 'cat.');
        hear('purr');
      }

      const cornered = resting && cat !== BUTTON && exits(cat).length === 0;
      const still = rig.speed < 0.15;
      const { mood, target } = rig;
      mood.lid = asleep || caught ? 1.1 : cornered ? 0 : still ? 0.42 : 0.12;
      mood.pupil = cornered ? 1 : still ? 0.25 : 0.4;
      mood.wink = 0;
      if (passed > DOUBT) {
        // Wide awake at us, then a wink
        mood.lid = 0;
        mood.pupil = 0.75;
        mood.wink = passed > WINK ? 1 : 0;
      }
      mood.ears = cornered ? 0.9 : asleep ? 0.25 : still ? 0 : 0.35;
      if (look) {
        target[0] = look.x;
        target[1] = look.y;
      } else {
        // At us
        target[0] = rig.head[0];
        target[1] = rig.head[1] + 0.05;
      }
      rig.update(dt, eye);

      const verdict = game.decided ? 1 : 0;
      verified += (verdict - verified) * clock.ease(dt, 14);
      const weight = passed > 0 && passed < TOLD ? 1 : cat === BUTTON && rig.arrived ? 0.3 : 0;
      pushed += (weight - pushed) * clock.ease(dt, 9);
      robot += ((passed > DOUBT ? 1 : 0) - robot) * clock.ease(dt, 5);
      if (robot < 1e-3) robot = 0;
      // A verdict closes every other square, in a wave from the cat
      const verdictAge = caught || passed;
      const from = cat === BUTTON ? 0 : cat;
      for (let i = 0; i < SQUARES; i++) {
        const steps = Math.abs(rowOf(i) - rowOf(from)) + Math.abs(columnOf(i) - columnOf(from));
        const won = verdictAge > 0.1 + steps * 0.12 && i !== cat;
        // They open once more, on the robot that you are
        const told = passed > DOUBT + steps * 0.06;
        const goal = !told && (won || ticked[i]) ? 1 : 0;
        const green = won ? 1 : shutters[i]! < 0.05 ? 0 : greens[i]!;
        greens[i]! += (green - greens[i]!) * clock.ease(dt, 20);
        shutters[i]! += (goal - shutters[i]!) * clock.ease(dt, goal === 1 ? 16 : 11);
      }
    },
  };
  return game;
}
export type Game = ReturnType<typeof createGame>;

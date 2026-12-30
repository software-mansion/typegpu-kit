// The rules, without a GPU: nine squares with shutters, a button, and a cat that will not be
// selected. Squares count from the bottom left, row by row upwards

import { clock } from '@typegpu/kit';
import type { d } from 'typegpu';
import type { Layout } from './layout.ts';
import { createRig, type PostureName } from './rig.ts';
import type { Knot } from './trail.ts';

export const SQUARES = 9;
/** The button, as a place beside the squares. */
export const BUTTON = 9;
export const CENTRE = 4;

/** How deep the cat rests behind the bars, and how it passes a gutter: before or behind it. */
const DEPTH = { rest: -0.2, front: 0.3, behind: -0.24 };
/** How far a turn on the spot takes it back. */
const TURN = 0.2;
/** Seconds in peace until the cat falls asleep. */
const DROWSY = 5;
/** Seconds a verdict on the button takes to be told, and until it thinks again. */
const TOLD = 0.25;
const DOUBT = 2;
const WINK = 2.75;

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

const columnOf = (square: number) => square % 3;
const rowOf = (square: number) => Math.floor(square / 3);
const beside = (square: number) =>
  [
    columnOf(square) > 0 ? square - 1 : -1,
    columnOf(square) < 2 ? square + 1 : -1,
    rowOf(square) > 0 ? square - 3 : -1,
    rowOf(square) < 2 ? square + 3 : -1,
  ].filter((next) => next >= 0);

/** The square at a point of the board, the button, or none. */
export function placeAt({ board }: Layout, x: number, y: number): number | undefined {
  const { button } = board;
  if (Math.abs(x - button.x) < button.z && Math.abs(y - button.y) < button.w) return BUTTON;
  if (Math.abs(x) >= 1.5 || Math.abs(y) >= 1.5) return undefined;
  return Math.floor(y + 1.5) * 3 + Math.floor(x + 1.5);
}

export type Sound = 'tick' | 'flee' | 'land' | 'caught' | 'press' | 'purr';

export function createGame(layout: () => Layout, hear: (sound: Sound) => void) {
  /** Where the cat stands in a place. */
  const floorOf = (place: number): Knot => {
    const { gutter, button } = layout().board;
    if (place === BUTTON)
      return {
        x: button.x + button.z - (button.x < -1.5 ? 0.45 : 0.42),
        y: button.y + button.w,
        z: 0.14,
        ground: 1,
      };
    return {
      x: columnOf(place) - 1,
      y: rowOf(place) - 1.5 + gutter.y / 2,
      z: DEPTH.rest,
      ground: 1,
    };
  };

  let heading = -1;
  const rig = createRig(floorOf(CENTRE), heading);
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
  let resting = true;
  let pointer: { x: number; y: number } | undefined;

  const say = (...line: readonly [string, string]) => (words = line);
  const open = (square: number) => !ticked[square];

  /** The way through open squares from the cat's to `to`, without the first one, if there is one. */
  const wayTo = (to: number) => {
    if (cat === BUTTON) return open(3) && open(to) ? (to === 3 ? [3] : [3, to]) : undefined;
    const before = new Map([[cat, cat]]);
    const queue = [cat];
    for (const square of queue) {
      if (square === to) break;
      for (const next of beside(square)) {
        if (before.has(next) || !open(next)) continue;
        before.set(next, square);
        queue.push(next);
      }
    }
    const way: number[] = [];
    if (!before.has(to)) return undefined;
    for (let at = to; at !== cat; at = before.get(at)!) way.unshift(at);
    return way;
  };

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
    const knots: Knot[] = [];
    let at = rig.trail.last;
    let front = true;
    let place = cat;
    squares.forEach((next, i) => {
      const last = i === squares.length - 1;
      const after = squares[i + 1] ?? BUTTON;
      const climbs = after !== BUTTON && next !== BUTTON && columnOf(after) === columnOf(next);
      const to = floorOf(next);
      const from = place === BUTTON ? rig.trail.last : floorOf(place);
      const across = Math.sign(to.x - at.x) || heading;
      const level = Math.abs(to.y - from.y) < 0.01;
      const turned = Math.abs(to.x - from.x) > 0.01 && across !== heading;
      if (turned) {
        // Doubles back past its own shoulder, nearer to us
        knots.push(
          { ...at, x: at.x + heading * 0.08, z: at.z + 0.12 },
          { ...at, x: at.x - heading * 0.02, z: at.z + 0.32 },
        );
        heading = across;
      }
      if (level) {
        const z = front ? DEPTH.front : DEPTH.behind;
        knots.push({ x: (from.x + to.x) / 2, y: to.y, z, ground: 1 });
        front = !front;
      } else if (next === BUTTON || place === BUTTON) {
        // A leap, and a step on from where it lands
        const x = to.x - heading * 0.34;
        const { button } = layout().board;
        // Over the grid's edge, in front of its bar, when the button stands beside the grid
        const over = button.x < -1.5 ? -1.54 : (at.x + x) / 2;
        knots.push({ x: over, y: Math.max(at.y, to.y) + 0.3, z: DEPTH.front, ground: 0 });
        // Down along the grid, clear of the headline
        if (over < -1.5 && at.y > 0.3) knots.push({ x: over, y: 0.1, z: DEPTH.front, ground: 0 });
        knots.push({ ...to, x });
      } else {
        // Up or down in front of the bar, and a step on, so that it sits on its own feet
        const x = to.x - heading * 0.3;
        knots.push({ x, y: (from.y + to.y) / 2 + 0.05, z: DEPTH.front, ground: 0 });
        front = false;
        if (climbs) {
          // Straight on up, without a stop in between
          at = { x, y: to.y + 0.2, z: DEPTH.front, ground: 0 };
          knots.push(at);
          place = next;
          return;
        }
        knots.push({ ...to, x: to.x - heading * 0.2 });
      }
      // Leaves room for the head at the grid's edge, and turns up a wall in a wide bend
      const edge = next !== BUTTON && columnOf(next) - 1 === heading;
      const turns = last && faces && faces !== heading;
      const ahead = climbs ? -0.36 : turns ? TURN : last && edge ? -0.06 : 0;
      at = { ...to, x: to.x + heading * ahead };
      knots.push(at);
      place = next;
    });
    if (faces && faces !== heading) {
      // Turns on the spot, nearer to us
      heading = faces;
      at = { ...at, x: at.x + heading * TURN };
      knots.push(
        { ...at, x: at.x - heading * 0.18, z: at.z + 0.2 },
        { ...at, x: at.x - heading * 0.11, z: at.z + 0.03 },
        at,
      );
    }
    cat = place;
    resting = false;
    wake();
    rig.go(knots, { pace, going, rests });
  };

  const exits = (square: number) => (square === BUTTON ? [] : beside(square).filter(open));

  /** Slips into a square beside, away from the hand. Returns whether there was one. */
  const flee = () => {
    if (cat === BUTTON) {
      const way = [0, 1, 2].filter(open);
      if (way.length === 0) return false;
      send([way[0]!]);
      return true;
    }
    const free = exits(cat);
    if (free.length === 0) return false;
    const worth = (square: number) => {
      const { x, y } = floorOf(square);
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
    if (cat === BUTTON) flee();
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
    /** Lets the cat pass as human. */
    verify() {
      passed = 1e-3;
      pushed = 1;
      hear('press');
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
          if (rig.arrived) game.verify();
          return;
        }
        pushed = 1;
        hear('press');
        const way = cat % 3 === 0 ? [] : wayTo(0);
        if (way) {
          send([...way, BUTTON], { pace: 3.2, rests: 'perch', faces: -1 });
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
      mood.lid = asleep ? 1.1 : caught ? 1.1 : cornered ? 0 : still ? 0.42 : 0.12;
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
      // A verdict closes every other square, in a wave from the cat
      const verdictAge = caught || passed;
      const from = cat === BUTTON ? 0 : cat;
      for (let i = 0; i < SQUARES; i++) {
        const steps = Math.abs(rowOf(i) - rowOf(from)) + Math.abs(columnOf(i) - columnOf(from));
        const won = verdictAge > 0.1 + steps * 0.12 && i !== cat;
        const goal = won || ticked[i] ? 1 : 0;
        const green = won ? 1 : shutters[i]! < 0.05 ? 0 : greens[i]!;
        greens[i]! += (green - greens[i]!) * clock.ease(dt, 20);
        shutters[i]! += (goal - shutters[i]!) * clock.ease(dt, goal === 1 ? 16 : 11);
      }
    },
  };
  return game;
}
export type Game = ReturnType<typeof createGame>;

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
/** Seconds in peace until the cat falls asleep. */
const DROWSY = 5;
/** How far a shutter comes down on a tail. */
const JAM = 0.84;

/** What the headline says as the cat gets away again and again: a small line and a huge word. */
const DESPAIR = [
  ['That is a', 'tail.'],
  ['Just select the', 'cat.'],
  ['It was right', 'there.'],
  ['Pretty', 'please.'],
  ['Ticks shut squares. Box it', 'in.'],
  ['Or let it fall', 'asleep.'],
  ['We can do this all', 'day.'],
] as const;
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
  if (Math.abs(x) > 1.5 || Math.abs(y) > 1.5) return undefined;
  return Math.floor(y + 1.5) * 3 + Math.floor(x + 1.5);
}

export type Sound = 'tick' | 'flee' | 'land' | 'caught' | 'press' | 'purr';

export function createGame(layout: () => Layout, hear: (sound: Sound) => void) {
  /** Where the cat stands in a place. */
  const floorOf = (place: number): Knot => {
    const { gutter, button } = layout().board;
    if (place === BUTTON)
      return { x: button.x + button.z * 0.5, y: button.y + button.w, z: 0.02, ground: 1 };
    return {
      x: columnOf(place) - 1,
      y: rowOf(place) - 1.5 + gutter.y / 2,
      z: DEPTH.rest,
      ground: 1,
    };
  };

  let heading = -1;
  const rig = createRig({ ...floorOf(CENTRE), x: -0.12 }, heading);
  let cat = CENTRE;
  /** Whether each shutter is closed, and how far it is down. */
  const ticked = Array.from({ length: SQUARES }, () => false);
  const shutters = Array.from({ length: SQUARES }, () => 0);
  let words: readonly [string, string] = OPENING;
  let escapes = 0;
  let peace = 0;
  let asleep = false;
  let caught = 0;
  let pushed = 0;
  let resting = true;
  let pointer: { x: number; y: number } | undefined;

  const say = (small: string, big: string) => (words = [small, big]);
  const open = (square: number) => !ticked[square];

  /** The way through open squares from the cat's to `to`, without the first one. */
  const wayTo = (to: number) => {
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
    if (!before.has(to)) return [to];
    for (let at = to; at !== cat; at = before.get(at)!) way.unshift(at);
    return way;
  };

  /** Sends the cat through `squares`, one after another. */
  const send = (
    squares: readonly number[],
    {
      pace = 2.3,
      going = 'slink',
      rests = 'sit',
    }: { pace?: number; going?: PostureName; rests?: PostureName } = {},
  ) => {
    const knots: Knot[] = [];
    let at = rig.trail.last;
    let front = true;
    let place = cat;
    squares.forEach((next, i) => {
      const last = i === squares.length - 1;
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
        knots.push({
          x: (at.x + to.x) / 2,
          y: Math.max(at.y, to.y) + 0.3,
          z: DEPTH.front,
          ground: 0,
        });
      } else {
        // Up or down in front of the bar, and a step on, so that it sits on its own feet
        const x = to.x - heading * 0.3;
        knots.push(
          { x, y: (from.y + to.y) / 2 + 0.05, z: DEPTH.front, ground: 0 },
          { ...to, x: to.x - heading * 0.2 },
        );
        front = false;
      }
      at = { ...to, x: to.x + heading * (last ? 0.08 : 0) };
      knots.push(at);
      place = next;
    });
    cat = place;
    resting = false;
    asleep = false;
    peace = 0;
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
    escapes = 0;
    caught = 0;
    say(...OPENING);
    if (cat === BUTTON) send([0], { rests: 'smug' });
  };

  const win = () => {
    caught = 1e-3;
    ticked.fill(false);
    say(asleep ? 'Gently does it. You are' : 'Well played. You are', 'human.');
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
    get pointer() {
      return pointer;
    },
    tick(square: number, on: boolean) {
      ticked[square] = on;
      hear('tick');
    },

    /** Moves the hand over the board. */
    point(x: number, y: number) {
      pointer = { x, y };
      if (caught || asleep || !rig.arrived) return;
      if (placeAt(layout(), x, y) === cat && flee()) complain();
    },
    leave() {
      pointer = undefined;
    },
    press(x: number, y: number) {
      if (caught) {
        if (caught > 0.6) reset();
        return;
      }
      pointer = { x, y };
      const place = placeAt(layout(), x, y);
      if (place === undefined) return;
      const its = place === cat && rig.arrived;
      if (its && place !== BUTTON && (asleep || exits(cat).length === 0)) {
        win();
        return;
      }
      if (place === BUTTON) {
        pushed = 1;
        hear('press');
        if (cat === BUTTON) say('Verified. The cat is', 'human.');
        else {
          const way = wayTo(0);
          if (way[way.length - 1] === 0 && open(0) && exits(cat).length > 0) {
            send([...way, BUTTON], { pace: 3.2, rests: 'perch' });
            say('The cat says', 'no.');
          }
        }
        return;
      }
      if (place === cat) {
        flee();
        complain();
      }
      peace = 0;
      asleep = false;
      game.tick(place, !ticked[place]);
      if (place !== cat && ticked[place] && exits(cat).length === 0)
        say('Nowhere left. Tap the', 'cat.');
    },

    update(dt: number, eye: d.v3f) {
      if (caught) caught += dt;
      if (rig.gathered && !resting) {
        resting = true;
        hear('land');
      }
      if (resting && !caught) peace += dt;
      if (!asleep && peace > DROWSY && pointer !== undefined && cat !== BUTTON) {
        asleep = true;
        rig.hold('sleep');
        say('Shh. Tap the', 'cat.');
        hear('purr');
      }

      const cornered = resting && cat !== BUTTON && exits(cat).length === 0;
      const still = rig.speed < 0.15;
      const { mood, target } = rig;
      mood.lid = asleep ? 1.1 : caught ? 0.95 : cornered ? 0 : still ? 0.42 : 0.12;
      mood.pupil = cornered ? 1 : still ? 0.25 : 0.7;
      mood.ears = cornered ? 0.9 : asleep ? 0.25 : still ? 0 : 0.35;
      if (pointer && peace < 2.5) {
        target[0] = pointer.x;
        target[1] = pointer.y;
      } else {
        // At us
        target[0] = rig.head[0];
        target[1] = rig.head[1] + 0.05;
      }
      rig.update(dt, eye);

      const weight = cat === BUTTON && rig.arrived ? 0.75 : 0;
      pushed += (weight - pushed) * clock.ease(dt, 9);
      const tip = placeAt(layout(), rig.tip[0], rig.tip[1]);
      for (let i = 0; i < SQUARES; i++) {
        const jammed = tip === i && (cat !== i || !resting);
        const goal = ticked[i] ? (jammed ? JAM : 1) : 0;
        shutters[i]! += (goal - shutters[i]!) * clock.ease(dt, goal === 1 ? 16 : 11);
      }
    },
  };
  return game;
}
export type Game = ReturnType<typeof createGame>;

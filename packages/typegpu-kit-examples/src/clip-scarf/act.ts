// Who pulls: the pointer when there is one, and otherwise a hand that performs the trick, gets to
// the part of the clipboard it should not have, and undoes everything

import * as coroutines from '@typegpu/kit/coroutines';
import type { cameras } from '@typegpu/kit';
import { BOXERS, CARDS, COLOUR, PAST } from './designs.ts';
import type { Desk } from './desk.ts';
import { HISTORY } from './rope.ts';
import { SPAN, STUB } from './silk.ts';

/** Height the hand carries silk at, over the desk, and where it takes hold at the slot. */
const LIFT = 1.55;
const TAKE = 0.75;
/** Seconds without a touch before the hand performs again. */
const REST = 5;
/** Seconds a copied silk flies before the button swallows. */
const FLIGHT = 0.95;
const GULP = 0.22;
/** How far the desk's cards take to empty and fill, per second. */
const EMPTY = 7;

type Point = [number, number, number];

export interface Told {
  readonly feed: number;
  readonly held: number;
  readonly strain: number;
}

/** The history in the order it comes out. */
const whole = () => Array.from({ length: HISTORY }, (_, i) => PAST[i % PAST.length]!);

const ease = (t: number) => t * t * (3 - 2 * t);

export function createAct(desk: Desk, view: cameras.OrbitCamera) {
  let history = whole();
  const ghosts = coroutines.create();
  let performing: coroutines.Coroutine | undefined;
  /** A tap on Paste, which throws out the next silk by itself. */
  let tossing: coroutines.Coroutine | undefined;
  let tossed = 0;
  let idle = Infinity;
  /** The last rope state read back. */
  let told: Told = { feed: STUB, held: -1, strain: 0 };

  const pointer = { x: 0.5, y: 0.5, held: false, start: false };
  /** Where the performing hand is, in the world. */
  const ghost = { at: [0, LIFT, 0] as Point, closed: false, shown: 0 };
  let undoing = 0;
  let copies = 0;
  let copied = COLOUR as number;
  let card: Point = [0, 0, 0];
  let home = STUB;
  let swallow = -1;
  let staring = false;
  /** The most rope the hand means to pull out. */
  let most = 1e6;
  let focus = 0;
  const pressed = [0, 0];

  const undo = () => {
    undoing = 0.4;
    pressed[1] = 1;
  };
  const copy = (at: number) => {
    copied = CARDS[at]!;
    const { x, z } = desk.layout.cards[at]!;
    card = [x, 0.14, z];
    copies++;
    swallow = FLIGHT;
  };
  /** Puts what was copied next in line: in front, or behind what already shows. */
  const remember = () => {
    const next = told.feed < STUB + 0.3 ? 0 : Math.floor(told.feed / SPAN) + 2;
    history = [...history.slice(0, next), copied, ...history.slice(next)].slice(0, HISTORY);
  };

  function* move(to: Point, seconds: number, arc = 0, enough = () => false) {
    const from: Point = [...ghost.at];
    for (let t = 0; t < seconds && !enough();) {
      t += yield* coroutines.nextFrame();
      const k = ease(Math.min(1, t / seconds));
      for (const i of [0, 1, 2] as const) ghost.at[i] = from[i] + (to[i] - from[i]) * k;
      ghost.at[1] += Math.sin(k * Math.PI) * arc;
    }
  }
  const slot = (): Point => {
    const [x, y, z] = desk.mouth;
    return [x + 0.35, y + TAKE, z + 0.05];
  };
  const spot = (at: number): Point => {
    const { pulls } = desk.layout;
    const { x, z } = pulls[at % pulls.length]!;
    return [x, LIFT, z];
  };
  const out = () => Math.floor(told.feed / SPAN);

  function* perform(warm: boolean): coroutines.Routine {
    const jam = history.indexOf(BOXERS);
    let first = warm;
    const stuck = () => out() >= jam - 1;
    for (;;) {
      if (!first) {
        yield* move(slot(), 0.55, 0.3);
        yield* coroutines.seconds(0.08);
      }
      // One long pull shows three of them, then hand over hand
      for (let k = 0; !stuck() && k < 12; k++) {
        if (!first) {
          ghost.at = slot();
          pointer.start = true;
        }
        ghost.closed = true;
        yield* move(spot(k), k === 0 ? 1.7 : Math.max(0.5, 0.82 - k * 0.07), 0.35, stuck);
        first = false;
        yield* coroutines.seconds(k === 0 ? 0.3 : 0.05);
        ghost.closed = false;
        if (stuck()) break;
        yield* move(slot(), k === 0 ? 0.36 : 0.26, 0.5);
      }

      // Something is stuck. A tug, a harder tug
      yield* coroutines.seconds(0.35);
      yield* move(slot(), 0.4, 0.4);
      ghost.closed = true;
      pointer.start = true;
      const wide = desk.layout.half > 5;
      const [mx, , mz] = desk.mouth;
      const near: Point = wide ? [mx + 3, LIFT, mz - 0.4] : [mx + 0.6, LIFT, mz + 3];
      const far: Point = wide ? [mx + 4.45, 1.75, mz - 0.35] : [mx + 2.4, 1.9, mz + 3.7];
      yield* move(near, 0.45);
      yield* move([near[0] - 0.5, LIFT, near[2] - 0.1], 0.2);
      const through = () => out() >= jam;
      for (let k = 0; k < 6 && !through(); k++) {
        yield* move([near[0] + 1.4 + k * 0.7, LIFT + 0.4, near[2]], 0.3, 0, through);
        if (!through()) yield* move([near[0] + 0.5, LIFT, near[2]], 0.18, 0, through);
      }
      staring = true;
      most = (jam + 1) * SPAN + 0.35;
      yield* move(far, 0.55);
      yield* coroutines.seconds(1.4);
      staring = false;

      // Mortified
      ghost.closed = false;
      const { undo: button } = desk.layout;
      yield* move([button.x + 0.5, 0.5, button.z + 0.15], 0.42, 0.2);
      yield* coroutines.seconds(0.1);
      undo();
      most = 1e6;
      while (told.feed > STUB + 0.4) yield* coroutines.nextFrame();
      yield* coroutines.seconds(0.5);

      // And copies something decent
      const at = CARDS.indexOf(COLOUR);
      const { x, z } = desk.layout.cards[at]!;
      yield* move([x + 0.3, 0.4, z + 0.2], 0.45, 0.2);
      copy(at);
      yield* coroutines.seconds(FLIGHT + GULP + 0.35);
      history = whole();
    }
  }

  function* toss(): coroutines.Routine {
    ghost.at = slot();
    pointer.start = true;
    const [x, y, z] = spot(tossed++);
    ghost.closed = true;
    yield* move([x, y + 0.6, z], 0.3, 1.2);
    yield* coroutines.nextFrame();
    ghost.closed = false;
    tossing = undefined;
  }

  const stop = () => {
    performing?.cancel();
    performing = undefined;
    tossing?.cancel();
    tossing = undefined;
    staring = false;
    most = 1e6;
    ghost.closed = false;
    idle = 0;
  };
  const ray = { origin: [0, 0, 0] as Point, direction: [0, -1, 0] as Point };
  /** The point `height` over the desk under the pointer. */
  const over = (height: number): Point => {
    const t = (height - ray.origin[1]) / Math.min(ray.direction[1], -0.05);
    return [ray.origin[0] + ray.direction[0] * t, height, ray.origin[2] + ray.direction[2] * t];
  };

  const press = (x: number, y: number) => {
    stop();
    Object.assign(pointer, { x, y });
    view.rayAt(x, y, ray);
    const at = desk.at(...(([px, , pz]) => [px, pz] as const)(over(0.2)));
    if (at === CARDS.length + 1) undo();
    else if (at >= 0 && at < CARDS.length) copy(at);
    else if (at === CARDS.length) {
      pressed[0] = 1;
      undoing = 0;
      tossing = ghosts.start(toss());
    }
  };

  return {
    press,
    undo,
    drag(x: number, y: number, start: boolean) {
      if (start) {
        stop();
        view.rayAt(x, y, ray);
        const [px, , pz] = over(0.2);
        // A press on undo, or on a card, counts even when the finger slips
        if (desk.at(px, pz) === CARDS.length + 1) return undo();
        pointer.start = true;
        undoing = 0;
      }
      idle = 0;
      Object.assign(pointer, { x, y });
      pointer.held = pointer.held || start;
    },
    end() {
      pointer.held = false;
      idle = 0;
    },
    /** Takes in what the rope last reported. */
    tell(next: Told) {
      told = next;
    },
    get told() {
      return told;
    },
    get out() {
      return out();
    },
    /** From 0 to 1 as the picture leans in. */
    get focus() {
      return ease(focus);
    },
    ghost,
    /** Moves the act on by `dt` and returns what the rope's kernel should do. */
    update(dt: number, warm: boolean) {
      idle += dt;
      if (!pointer.held && idle > REST && !performing) {
        if (warm) {
          ghost.at = [desk.mouth[0] + 2.6, LIFT, desk.mouth[2] - 0.35];
          if (desk.layout.half < 5) ghost.at = [desk.mouth[0] + 0.5, LIFT, desk.mouth[2] + 2.4];
          ghost.closed = true;
          pointer.start = true;
        } else {
          ghost.at = slot();
          if (told.feed > STUB + 0.4) undo();
        }
        performing = ghosts.start(perform(warm));
      }
      ghosts.run(dt);
      focus = Math.min(1, Math.max(0, focus + (staring ? dt * 1.7 : -dt * 2.6)));
      const shown = performing ? 1 : 0;
      ghost.shown += (shown - ghost.shown) * Math.min(1, dt * 9);
      if (warm) ghost.shown = 1;

      undoing -= dt;
      if (undoing <= 0 && undoing > -dt && told.feed > STUB + 0.3) undoing = 0.05;
      swallow -= dt;
      home = STUB;
      if (swallow <= GULP && swallow > 0) home = -1.2;
      else if (swallow <= 0 && swallow > -dt) remember();
      pressed[0]! *= Math.exp(-dt * 7);
      pressed[1]! *= Math.exp(-dt * 7);
      desk.show(CARDS.length, Math.max(pressed[0]!, Math.min(1, told.strain * 0.8)));
      desk.show(CARDS.length + 1, pressed[1]!);

      const played = performing ?? tossing;
      const held = played ? ghost.closed : pointer.held;
      let target: Point = [...ghost.at];
      if (!played) {
        view.rayAt(pointer.x, pointer.y, ray);
        target = over(LIFT);
      } else {
        const on: Point = [0, 0, 0];
        // The warm-up takes hold at the slot, then pulls to where the first frame finds the hand
        if (view.projectAt(warm ? slot() : ghost.at, on)) view.rayAt(on[0], on[1], ray);
      }
      const start = pointer.start;
      pointer.start = false;
      return {
        held,
        start,
        target,
        ray,
        undo: undoing > 0,
        close: !!played,
        most,
        home,
        copies,
        copied,
        card,
      };
    },
    /** Fills and empties the cards by what hangs on the rope. */
    cards(shown: number[], dt: number) {
      CARDS.forEach((design, i) => {
        let gone = 0;
        for (let n = 0; n * SPAN < told.feed - STUB; n++)
          if (history[n % HISTORY] === design) gone = 1;
        shown[i]! += (gone - shown[i]!) * Math.min(1, dt * EMPTY);
        desk.show(i, shown[i]!);
      });
    },
    get history() {
      return history;
    },
  };
}
export type Act = ReturnType<typeof createAct>;

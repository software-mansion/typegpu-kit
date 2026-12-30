// Who pulls: the pointer when there is one, and otherwise a hand that performs the trick, gets to
// the part of the clipboard it should not have, and undoes everything

import * as coroutines from '@typegpu/kit/coroutines';
import type { cameras, Scope } from '@typegpu/kit';
import { d } from 'typegpu';
import { BOXERS, CARDS, COLOUR, PAST } from './designs.ts';
import type { Desk } from './desk.ts';
import { HISTORY } from './rope.ts';
import { SPAN, STUB } from './silk.ts';

/** Height the hand carries silk at, over the desk, and where it takes hold at the slot. */
const LIFT = 1.55;
const TAKE = 0.75;
/** How far along the silk from the slot it takes hold, and when it means to tug. */
const GRIP = 0.4;
const FIRM = 2.6;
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
  /** Where the held silk is. */
  readonly hold: readonly [number, number, number];
  readonly strain: number;
}

/** The history in the order it comes out. */
const whole = () => Array.from({ length: HISTORY }, (_, i) => PAST[i % PAST.length]!);

const ease = (t: number) => t * t * (3 - 2 * t);

const pack = (designs: readonly number[]) =>
  Array.from({ length: HISTORY / 4 }, (_, i) =>
    d.vec4u(designs[i * 4]!, designs[i * 4 + 1]!, designs[i * 4 + 2]!, designs[i * 4 + 3]!),
  );

export function createAct(root: Scope, desk: Desk, view: cameras.OrbitCamera) {
  let history = whole();
  /** The same, four to a vector for the rope's kernel. */
  let packed = pack(history);
  const ghosts = root.add(coroutines.create());
  let performing: coroutines.Coroutine | undefined;
  /** A tap on Paste, which throws out the next silk by itself. */
  let tossing: coroutines.Coroutine | undefined;
  let tossed = 0;
  let idle = Infinity;
  /** The last rope state read back. */
  let told: Told = { feed: STUB + 1, held: -1, hold: [0, 0, 0], strain: 0 };

  const pointer = { x: 0.5, y: 0.5, held: false, start: false, inside: false };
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
  /** How far from the slot the hand takes hold. */
  let reach = GRIP;
  let focus = 0;
  const pressed = [0, 0];

  const setHistory = (designs: number[]) => {
    history = designs;
    packed = pack(history);
  };
  const wide = () => desk.layout.half > 5;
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
    const turned = [...history];
    // Past the end the rope repeats, and the copy takes the place that comes up next
    if (next < HISTORY) turned.splice(next, 0, copied);
    else turned[next % HISTORY] = copied;
    setHistory(turned.slice(0, HISTORY));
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
  /** Where the performing hand shows: on the silk it holds, however far ahead it pulls. */
  const seen: Point = [0, LIFT, 0];
  let attached = 0;
  const show = (dt: number) => {
    const holds = ghost.closed && told.held >= 0;
    attached += ((holds ? 0.85 : 0) - attached) * Math.min(1, dt * 14);
    for (const i of [0, 1, 2] as const) {
      seen[i] = ghost.at[i] + (told.hold[i] - ghost.at[i]) * attached;
    }
  };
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
  const tidy = () => told.feed <= STUB + 0.4;
  const flying = () => swallow > 0;

  function* perform(warm: boolean): coroutines.Routine {
    let first = warm;
    // Whatever a visitor left out goes back in before the trick
    if (!warm) while (!tidy()) yield* coroutines.nextFrame();
    for (;;) {
      const jam = history.indexOf(BOXERS);
      const stuck = () => out() >= jam - 1;
      most = jam * SPAN - 0.015;
      if (!first) {
        yield* move(slot(), 0.4, 0.3);
        yield* coroutines.seconds(0.06);
      }
      // One long pull shows three of them, then hand over hand
      for (let k = 0; !stuck() && k < 16; k++) {
        if (!first) {
          ghost.at = slot();
          pointer.start = true;
        }
        ghost.closed = true;
        const to = spot(k);
        yield* move(to, k === 0 ? 1.45 : Math.max(0.5, 0.82 - k * 0.07), 0.35, stuck);
        first = false;
        if (k === 0) {
          // A little slack, so the silks open and can be read
          const slack: Point = wide()
            ? [to[0] - 0.9, LIFT - 0.35, to[2]]
            : [to[0], LIFT, to[2] - 0.9];
          yield* move(slack, 0.3);
          yield* coroutines.seconds(0.4);
        }
        ghost.closed = false;
        if (stuck()) break;
        yield* move(slot(), k === 0 ? 0.36 : 0.26, 0.5);
      }

      // Something is stuck. A tug, a harder tug, and then with everything it has
      yield* coroutines.seconds(0.2);
      const [mx, , mz] = desk.mouth;
      const far: Point = wide() ? [mx + 7.35, 2.2, mz - 0.6] : [mx + 3.4, 2.1, mz + 6.5];
      /** A point `share` of the way there. */
      const tug = (share: number): Point => [
        mx + (far[0] - mx) * share,
        LIFT,
        mz + (far[2] - mz) * share,
      ];
      yield* move(tug(0.2), 0.35, 0.4);
      ghost.closed = true;
      pointer.start = true;
      reach = FIRM;
      yield* move(tug(0.34), 0.25);
      for (const share of [0.4, 0.46]) {
        yield* move(tug(share), 0.14);
        yield* coroutines.seconds(0.16);
        yield* move(tug(0.3), 0.18);
        yield* coroutines.seconds(0.08);
      }
      const through = () => out() >= jam;
      most = (jam + 1) * SPAN + 1.3;
      for (let k = 0; k < 12 && !through(); k++) {
        yield* move(tug(0.52 + k * 0.05), 0.2, 0, through);
      }
      reach = GRIP;
      staring = true;
      yield* move(far, 0.45);
      yield* coroutines.seconds(1.15);
      staring = false;

      // Mortified
      ghost.closed = false;
      const { undo: button } = desk.layout;
      yield* move([button.x + 0.95, 0.5, button.z + 0.2], 0.4, 0.2);
      pressed[1] = 1;
      yield* coroutines.seconds(0.2);
      undo();
      most = 1e6;
      while (!tidy()) yield* coroutines.nextFrame();
      yield* coroutines.seconds(0.3);

      // And copies something decent
      const { x, z } = desk.layout.cards[CARDS.indexOf(COLOUR)]!;
      yield* move([x + 0.3, 0.4, z + 0.2], 0.35, 0.2);
      copy(CARDS.indexOf(COLOUR));
      yield* coroutines.seconds(0.3);
      yield* move([desk.mouth[0] + 1.3, LIFT, desk.mouth[2] + 0.9], 0.5, 0.2);
      while (flying()) yield* coroutines.nextFrame();
      yield* coroutines.seconds(0.05);
      setHistory(whole());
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
    reach = GRIP;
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
        // A press on Undo counts even when the finger slips, and one on Paste takes what shows
        const at = desk.at(px, pz);
        if (at === CARDS.length + 1) return undo();
        pointer.inside = at === CARDS.length;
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
    /** Where to draw it. */
    seen,
    /** Moves the act on by `dt` and returns what the rope's kernel should do. */
    update(dt: number, warm: boolean) {
      idle += dt;
      if (!pointer.held && idle > REST && !performing) {
        if (warm) {
          ghost.at = [desk.mouth[0] + 2.6, LIFT, desk.mouth[2] - 0.35];
          if (!wide()) ghost.at = [desk.mouth[0] + 0.5, LIFT, desk.mouth[2] + 2.4];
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

      show(dt);

      undoing -= dt;
      if (undoing <= 0 && undoing > -dt) {
        // It winds until all is in, and the button gulps
        if (told.feed > STUB + 0.3) undoing = 0.05;
        else pressed[0] = 1;
      }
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
        close: played || pointer.inside ? reach : 0,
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
    get packed() {
      return packed;
    },
  };
}
export type Act = ReturnType<typeof createAct>;

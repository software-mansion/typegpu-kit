// Who pulls: the pointer when there is one, and otherwise the hand that performs the trick. It also
// keeps the clipboard's history, and what the buttons and cards show of it

import type { cameras, Scope } from '@typegpu/kit';
import * as coroutines from '@typegpu/kit/coroutines';
import { d } from 'typegpu';
import { BOXERS, CARDS, COLOUR, PAST } from './designs.ts';
import { LONGEST } from './cloth.ts';
import type { Desk } from './desk.ts';
import { HISTORY } from './pull.ts';
import { tuckTime } from './rope.ts';
import { SPAN, STUB, TAIL } from './silk.ts';
import { createTrick, ease, LIFT, type Point } from './trick.ts';

/** Seconds the rope's report may be old. */
const LATE = 0.05;
/** Seconds without a touch before the hand performs again. */
const REST = 7;
/** Seconds the button takes to swallow, and the copies that wait for it at most. */
const GULP = 0.22;
const QUEUE = 6;
/** How far the desk's cards take to empty and fill, per second. */
const EMPTY = 1 / 0.22;
/** How far the paste button gives way to a hard pull. */
const GIVE = 0.3;
/** More rope than anyone pulls. */
const ENDLESS = 1e6;

/** The rope as last read back. */
export interface Told {
  readonly feed: number;
  readonly speed: number;
  /** The number of the oldest silk on it. */
  readonly first: number;
  readonly held: number;
  /** Where the held silk is. */
  readonly hold: readonly [number, number, number];
  readonly strain: number;
}

/** The history in the order it comes out. */
const whole = () => Array.from({ length: HISTORY }, (_, i) => PAST[i % PAST.length]!);
const pack = (designs: readonly number[]) =>
  Array.from({ length: HISTORY / 4 }, (_, i) =>
    d.vec4u(designs[i * 4]!, designs[i * 4 + 1]!, designs[i * 4 + 2]!, designs[i * 4 + 3]!),
  );

export function createAct(root: Scope, desk: Desk, view: cameras.OrbitCamera) {
  let history = whole();
  /** The same, four to a vector for the rope's kernel. */
  let packed = pack(history);
  const setHistory = (designs: number[]) => {
    history = designs;
    packed = pack(history);
  };
  let told: Told = { feed: STUB + 1, speed: 0, first: 0, held: -1, hold: [0, 0, 0], strain: 0 };

  let undoing = 0;
  const pressed = { paste: 0, undo: 0 };
  const undo = () => {
    undoing = 0.4;
    pressed.undo = 1;
  };

  /** The copy on its way in, and the cards tapped since. */
  const copy = { count: 0, design: COLOUR as number, card: [0, 0, 0] as Point, left: -1 };
  const waiting: number[] = [];
  const send = (at: number) => {
    copy.design = CARDS[at]!;
    const { x, z } = desk.layout.cards[at]!;
    copy.card = [x, 0.14, z];
    copy.count++;
    const [mx, my, mz] = desk.mouth;
    copy.left = tuckTime(Math.hypot(x - mx, 0.14 - my, z - mz)) + GULP;
  };
  const copying = () => copy.left > 0;
  const tap = (at: number) => {
    if (!copying()) send(at);
    else if (waiting.length < QUEUE) waiting.push(at);
  };
  /** Puts what was copied next in line: in front, or behind what already shows. */
  const remember = () => {
    // As far as the rope has come since it last reported
    const feed = told.feed + Math.max(told.speed, 0) * LATE;
    const next = feed < STUB + 0.3 ? 0 : Math.ceil((feed + TAIL) / SPAN);
    const turned = [...history];
    // Past the end the rope repeats, and the copy takes the place that comes up next
    if (next < HISTORY) turned.splice(next, 0, copy.design);
    else turned[next % HISTORY] = copy.design;
    setHistory(turned.slice(0, HISTORY));
  };

  const { hand, ...trick } = createTrick({
    desk,
    feed: () => told.feed,
    history: () => history,
    press: (button) => (pressed[button] = 1),
    undo,
    copy: tap,
    copying,
    // What shows in the slot stays
    restore: () => setHistory([history[0]!, ...whole().slice(1)]),
  });
  const routines = root.add(coroutines.create());
  let performing: coroutines.Coroutine | undefined;
  /** A tap on Paste, which throws out the next silk by itself. */
  let tossing: coroutines.Coroutine | undefined;
  let idle = Infinity;
  let focus = 0;
  let gust = 0;
  let remark = 0;
  const lean: [number, number] = [0, 0];

  /** Where the performing hand shows: on the silk it holds, however far ahead it pulls. */
  const ghost = { at: [0, LIFT, 0] as Point, attached: 0, shown: 0 };
  const showGhost = (dt: number) => {
    const holds = hand.closed && told.held >= 0;
    ghost.attached += ((holds ? 0.85 : 0) - ghost.attached) * Math.min(1, dt * 14);
    for (const i of [0, 1, 2] as const) {
      ghost.at[i] = hand.at[i] + (told.hold[i] - hand.at[i]) * ghost.attached;
    }
    ghost.shown += ((performing ? 1 : 0) - ghost.shown) * Math.min(1, dt * 9);
  };

  const pointer = { x: 0.5, y: 0.5, held: false, start: false, onPaste: false };
  const ray = { origin: [0, 0, 0] as Point, direction: [0, -1, 0] as Point };
  /** The ray the pointer went down on, which picks the silk. */
  const down = { origin: [0, 0, 0] as Point, direction: [0, -1, 0] as Point };
  /** The point `height` over the desk under a ray. */
  const over = ({ origin, direction }: typeof ray, height: number): Point => {
    const t = (height - origin[1]) / Math.min(direction[1], -0.05);
    return [origin[0] + direction[0] * t, height, origin[2] + direction[2] * t];
  };
  /** Takes over from the performing hand. */
  const interrupt = () => {
    performing?.cancel();
    tossing?.cancel();
    performing = tossing = undefined;
    trick.drop();
    idle = 0;
  };
  /** Takes over with the pointer, and returns the block under it. */
  const touch = (x: number, y: number) => {
    interrupt();
    Object.assign(pointer, { x, y });
    view.rayAt(x, y, down);
    const [px, , pz] = over(down, 0.2);
    return desk.at(px, pz);
  };

  return {
    press(x: number, y: number) {
      const at = touch(x, y);
      if (at === desk.undo) undo();
      else if (at === desk.paste) {
        pressed.paste = 1;
        undoing = 0;
        tossing = routines.start(trick.toss());
      } else if (at >= 0) tap(at);
    },
    undo() {
      interrupt();
      undo();
    },
    drag(x: number, y: number, start: boolean) {
      if (start) {
        const at = touch(x, y);
        // One on Paste takes what shows, wherever it lies
        Object.assign(pointer, { start: true, held: true, onPaste: at === desk.paste });
        undoing = 0;
      }
      idle = 0;
      Object.assign(pointer, { x, y });
    },
    end() {
      pointer.held = false;
      idle = 0;
    },
    /** Takes in what the rope last reported. */
    tell(next: Told) {
      told = next;
    },
    /** Silks on the rope. */
    get out() {
      return Math.floor(told.feed / SPAN);
    },
    /** From 0 to 1 as the picture leans in. */
    get focus() {
      return ease(focus);
    },
    /** Whether knot `n` brings out what it should not. */
    embarrassing: (n: number) => history[n % HISTORY] === BOXERS,
    /** From 0 to 1 as the page says how old that was, until the hand lets go. */
    get remark() {
      return remark;
    },
    ghost,
    /** Moves the act on by `dt` and returns what the rope's kernel should do. */
    update(passed: number, warm: boolean) {
      // A frame too long for the silk to keep up with is as short for the hand
      const dt = Math.min(passed, LONGEST);
      idle += dt;
      if (!pointer.held && idle > REST && !performing) {
        hand.at = trick.slot();
        if (warm) {
          const [x, , z] = desk.mouth;
          hand.at = desk.layout.half > 5 ? [x + 2.6, LIFT, z - 0.35] : [x + 0.5, LIFT, z + 2.4];
          Object.assign(hand, { closed: true, start: true });
          ghost.shown = 1;
        } else if (told.feed > STUB + 0.4) undo();
        performing = routines.start(trick.perform(warm));
      }
      routines.run(dt);
      if (tossing && !hand.closed) tossing = undefined;
      focus = Math.min(1, Math.max(0, focus + (hand.staring ? dt * 1.7 : -dt * 2.6)));
      // A visitor who pulls it out is told as well
      const out = told.feed / SPAN - 0.6;
      const boxers = [out, out - 1].some(
        (n) => n >= 0 && history[Math.floor(n) % HISTORY] === BOXERS,
      );
      const speaks = performing
        ? hand.staring && hand.closed && focus > 0.6
        : boxers && undoing <= 0;
      remark = Math.min(1, Math.max(0, remark + (speaks ? dt : -dt) / 0.15));
      // The stage clears for it whoever pulls, from the jam until most of it is out
      const jam = Math.round(told.feed / SPAN - 0.3);
      const comes = pointer.held && jam > 0 && history[jam % HISTORY] === BOXERS;
      const clears = hand.clearing || (comes && told.feed > jam * SPAN - 0.05);
      gust += ((clears ? 1 : 0) - gust) * Math.min(1, dt * 8);
      showGhost(dt);

      undoing -= dt;
      if (undoing <= 0 && undoing > -dt) {
        // It winds until all is in, and the button gulps
        if (told.feed > STUB + 0.3) undoing = 0.05;
        else pressed.paste = 1;
      }
      const flew = copying();
      copy.left -= dt;
      if (flew && !copying()) {
        remember();
        pressed.paste = 0.6;
        const next = waiting.shift();
        if (next !== undefined) send(next);
      }
      pressed.paste *= Math.exp(-dt * 7);
      pressed.undo *= Math.exp(-dt * 7);
      desk.show(desk.paste, pressed.paste);
      desk.show(desk.undo, undoing > 0 ? 1 : pressed.undo);

      // A rope that will not come drags the button along instead
      const [mx, , mz] = desk.mouth;
      const [px, , pz] = told.hold;
      const pull = Math.min(told.strain, 1) / Math.max(Math.hypot(px - mx, pz - mz), 0.1);
      lean[0] += ((px - mx) * pull * GIVE - lean[0]) * Math.min(1, dt * 25);
      lean[1] += ((pz - mz) * pull * GIVE - lean[1]) * Math.min(1, dt * 25);
      desk.lean(lean[0], lean[1]);

      const played = performing ?? tossing;
      const start = played ? hand.start : pointer.start;
      hand.start = pointer.start = false;
      if (!played) view.rayAt(pointer.x, pointer.y, ray);
      return {
        held: played ? hand.closed : pointer.held,
        start,
        goal: played ? hand.at : over(ray, LIFT),
        ray: down,
        undo: undoing > 0,
        close: played || pointer.onPaste ? hand.reach : 0,
        most: Math.min(hand.most, ENDLESS),
        // The button swallows the corner that shows, and shows the copy's instead
        home: copying() && copy.left <= GULP ? -1.2 : STUB,
        gust,
        copies: copy.count,
        copied: copy.design,
        card: copy.card,
        history: packed,
      };
    },
    /** Fills and empties the cards by what hangs on the rope. */
    cards(shown: number[], dt: number) {
      CARDS.forEach((design, i) => {
        let gone = 0;
        for (let n = told.first; n * SPAN < told.feed - STUB; n++) {
          if (history[n % HISTORY] === design) gone = 1;
        }
        const step = dt * EMPTY;
        shown[i]! += Math.min(step, Math.max(-step, gone - shown[i]!));
        desk.show(i, Math.max(0, shown[i]!));
      });
    },
  };
}
export type Act = ReturnType<typeof createAct>;

// Who moves the controls: a short play while nobody touches the page, or the pointer

import { clock } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Controls } from './controls.ts';
import { FLOWS } from './flight.ts';
import {
  AIRPLANE,
  APPEARANCE,
  NOTIFICATIONS,
  REFRESH,
  ROWS,
  VOLUME,
  type Plan,
  type V2,
} from './layout.ts';

/**
 * The play: when a control is set, and to what. The gates open one after the other and the frog
 * flies. Every second round goes on: a shut gate dries the rows below it, and the next stream that
 * reaches them grows an orchard. Then the dam breaks.
 */
const OPENS: readonly Cue[] = [
  { at: 0.7, row: REFRESH, value: 1 },
  { at: 1.9, row: NOTIFICATIONS, value: 1 },
  { at: 4.3, row: AIRPLANE, value: 1 },
];
/** The volume turned up as the water reaches it, one notch after the other. */
const SWELL = { over: [2.8, 4] as const, from: 0.12, to: 0.88 };
const LONG: readonly Cue[] = [
  ...OPENS,
  { at: 11.4, row: NOTIFICATIONS, value: 0 },
  { at: 14.2, row: APPEARANCE, value: 0 },
  { at: 15.4, row: NOTIFICATIONS, value: 1 },
];
interface Cue {
  readonly at: number;
  readonly row: number;
  readonly value: number;
}
const BREAKS = { short: 11, long: 21.4, rests: 5 };
/** Seconds from the tap on the button until the dam breaks. */
const CREAKS = 0.32;
/** Where the play waits for the water to come down the page, and for how long at most. */
const HOLD = { at: 7.6, longest: 14 };
/** The camera's part: it comes to the first gate, follows the water down and draws back. */
const SHOT = { near: [0.1, 0.75], down: [1.2, 4.8], far: [3.6, 5.6] } as const;
/** Its turn around the garden, which it keeps until the frog has flown. */
const TURN = { near: [4.8, 7], far: [9.6, 11] } as const;
/** Its look at the frog, from when the water calls it. */
const CALL = { near: [0, 0.45], far: [2.1, 3.1] } as const;
/** Seconds without a touch before the play goes on. */
const PATIENCE = 16;
/** What the pointer pours: its radius on the page, and the depth it adds in a second. */
const POUR = { radius: 0.34, rate: 2.6 };
/** How far the pointer moves on a control before it slides it, in page units. */
const GRIP = 0.05;
/** A toggle dragged less far than this, and let go where it was, was meant to flip. */
const WOBBLE = 0.3;
/** What a press that something else cancels may move, in page units. */
const STILL = 0.02;

const ease = (time: number, [from, to]: readonly [number, number]) => {
  const x = Math.min(1, Math.max(0, (time - from) / (to - from)));
  return x * x * (3 - 2 * x);
};

/** The control under a place on the page: a row, `reset` or none. */
const under = (plan: Plan, [x, y]: V2): number | 'reset' | undefined => {
  const { plaque, header, row } = plan;
  if (Math.abs(x - plaque.x) < plaque.half[0] && Math.abs(y - plaque.y) < plaque.half[1] + 0.1) {
    return 'reset';
  }
  const k = Math.floor((y - header) / row);
  if (k < 0 || k >= ROWS) return undefined;
  const { from, to, radius } = plan.tracks[k]!;
  const slack = k === APPEARANCE ? plan.unit * 1.9 : radius * 1.5;
  const [low, high] = [Math.min(from[0], to[0]) - slack, Math.max(from[0], to[0]) + slack];
  return x > low && x < high && Math.abs(y - from[1]) < radius * 2 ? k : undefined;
};

/** Called when a control was tapped, at a place in row `k`, or in the header below 0. */
export type Tapped = (at: V2, k: number) => void;

export function createDirector(controls: Controls, tapped: Tapped) {
  const pour = d.vec4f(0, 0, POUR.radius, 0);
  let time = 0;
  let idle = Infinity;
  /** Seconds the play has waited for the water. */
  let late = 0;
  /** Seconds since the water came down the page in this round. */
  let arrived = 0;
  let playing = true;
  /** Whether this round goes on to the orchard. */
  let long = false;
  let held: number | undefined;
  let grabbed: V2 = [0, 0];
  let slid = false;
  /** How far the pointer went from there, and the control's value before. */
  let went = 0;
  /** Whether a tap worked the control already: some hosts press before a stroke ends, some after. */
  let worked = false;
  let was = 0;
  /** Seconds until a tapped dam breaks. */
  let breaking = Infinity;
  /** Whether the pointer went down on a control, which a tap works, and not on the stone. */
  let pressing = false;
  /** How near the camera is to the rows and to the frog, how far it is turned, and the row it looks at. */
  const shot = { close: 0, frog: 0, turn: 0, at: 0 };

  const touch = () => {
    idle = 0;
    playing = false;
  };
  /** Puts the control in row `k` where `at` is: a segment gets the stream, a puck comes along. */
  const slide = (plan: Plan, k: number, at: V2) => {
    const { from, to } = plan.tracks[k]!;
    if (k === APPEARANCE) controls.set(k, at[0] < plan.drops[k]! ? 1 : 0);
    else controls.set(k, (at[0] - from[0]) / (to[0] - from[0]));
  };
  const flood = (plan: Plan) => {
    breaking = CREAKS;
    tapped([plan.plaque.x, plan.plaque.y], -1);
  };

  /** Works the control under `at`, as a tap does. */
  const work = (plan: Plan, at: V2) => {
    const k = under(plan, at);
    if (k === undefined) return;
    if (k === 'reset') {
      flood(plan);
      return;
    }
    if (k === VOLUME || k === APPEARANCE) slide(plan, k, at);
    else controls.flip(k);
    tapped(k === APPEARANCE || k === VOLUME ? at : controls.puck(plan, k), k);
  };

  return {
    pour,
    shot,
    /** Takes the page from the play until nobody has touched it for a while. */
    touch,
    get playing() {
      return playing;
    },
    reset() {
      touch();
      controls.reset();
    },
    press(plan: Plan, at: V2) {
      touch();
      if (!worked && went < WOBBLE) work(plan, at);
      worked = true;
    },
    drag(plan: Plan, at: V2, start: boolean) {
      touch();
      if (start) {
        const k = under(plan, at);
        held = typeof k === 'number' ? k : undefined;
        pressing = k !== undefined;
        grabbed = at;
        slid = false;
        went = 0;
        worked = false;
        if (held !== undefined) was = controls.goals[held]!;
      }
      went = Math.max(went, Math.hypot(at[0] - grabbed[0], at[1] - grabbed[1]));
      if (held !== undefined) {
        slid ||= went > GRIP;
        if (slid) slide(plan, held, at);
      }
      if (pressing) return;
      pour.x = at[0];
      pour.y = at[1];
      pour.w = POUR.rate;
    },
    end(plan: Plan) {
      const value = held === undefined ? 0 : controls.goals[held]!;
      const nearer = value > 0.5 ? 1 : 0;
      const toggle = held !== VOLUME && held !== APPEARANCE;
      const wobbled = went > STILL && went < WOBBLE && (!slid || (toggle && nearer === was));
      if (pressing && !worked && wobbled) {
        // Too far for the host's tap, and not a drag either
        if (held !== undefined) controls.set(held, was);
        work(plan, grabbed);
        worked = true;
      } else if (held !== undefined && slid) {
        // A toggle let go halfway falls to its nearer side
        if (held !== VOLUME) controls.set(held, nearer);
        tapped(controls.puck(plan, held), held);
      }
      held = undefined;
      pressing = false;
      pour.w = 0;
    },
    /** Moves on. The play waits for the water, which runs `deep` over the last lip. */
    update(dt: number, plan: Plan, deep: number) {
      breaking -= dt;
      if (breaking <= 0) {
        breaking = Infinity;
        controls.reset();
      }
      if (!playing) {
        const eased = clock.ease(dt, 4);
        shot.close -= shot.close * eased;
        shot.frog -= shot.frog * eased;
        shot.turn -= shot.turn * eased;
        if (held === undefined && pour.w === 0) idle += dt;
        if (idle < PATIENCE) return;
        // A flood wipes what was left, unless one just did, and the play starts over
        playing = true;
        long = false;
        const fresh = controls.washed(PATIENCE + 1);
        // Just before the dam breaks
        time = fresh ? 0 : BREAKS.short - dt;
        arrived = fresh ? 0 : CALL.far[1];
        late = 0;
      }
      if (arrived > 0 || (time > OPENS[0]!.at && deep > FLOWS)) arrived += dt;
      const before = time;
      if (time + dt < HOLD.at || arrived > 0 || late >= HOLD.longest) time += dt;
      else late += dt;

      for (const cue of long ? LONG : OPENS) {
        if (before >= cue.at || time < cue.at) continue;
        controls.set(cue.row, cue.value);
        tapped(controls.puck(plan, cue.row), cue.row);
      }
      if (time > SWELL.over[0] && before < SWELL.over[1]) {
        controls.set(VOLUME, SWELL.from + (SWELL.to - SWELL.from) * ease(time, SWELL.over));
      }
      const breaks = long ? BREAKS.long : BREAKS.short;
      if (before < breaks && time >= breaks) flood(plan);
      if (time >= breaks + BREAKS.rests) {
        time = 0;
        arrived = 0;
        late = 0;
        long = !long;
      }

      shot.close = ease(time, SHOT.near) * (1 - ease(time, SHOT.far));
      shot.turn = ease(time, TURN.near) * (1 - ease(time, TURN.far));
      shot.frog = ease(arrived, CALL.near) * (1 - ease(arrived, CALL.far));
      const [top, bottom] = [plan.tracks[REFRESH]!.from[1], plan.tracks[AIRPLANE]!.from[1]];
      shot.at = top + (bottom - top) * ease(time, SHOT.down);
    },
  };
}

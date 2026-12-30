// Who moves the controls: a short play while nobody touches the page, or the pointer

import { clock } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Controls } from './controls.ts';
import { AIRPLANE, APPEARANCE, REFRESH, ROWS, VOLUME, type Plan, type V2 } from './layout.ts';

/**
 * The play, in seconds: the first gate opens, the garden grows and the dam breaks. Every second
 * round, the volume sinks and comes back and the stream turns to the orchard before that.
 */
const PLAY = { open: 0.7, quiet: [9, 10], loud: [11.6, 12.4], orchard: 13.4 } as const;
const FLOOD = { short: 10.2, long: 18.2, rests: 3.4 };
/** The camera's part: it comes to the first gate, follows the water down and draws back. */
const SHOT = { near: [0.1, 0.75], down: [1.2, 4.4], far: [2.2, 5.4] } as const;
/** Seconds without a touch before the play goes on. */
const PATIENCE = 16;
/** Longest it waits for the water to come down the page. */
const LATEST = 14;
/** What the pointer pours: its radius on the page, and the depth it adds in a second. */
const POUR = { radius: 0.34, rate: 1.7 };
const LOUD = 0.86;
const QUIET = 0.12;
/** How far the pointer moves on a control before it slides it, in page units. */
const GRIP = 0.12;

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
  let arrived = false;
  let playing = true;
  /** Whether this round shows the volume and the orchard too. */
  let long = false;
  let held: number | undefined;
  let grabbed: V2 = [0, 0];
  let slid = false;
  /** Whether the pointer went down on a control, which a tap works, and not on the stone. */
  let pressing = false;
  /** How near the camera is, and the place it looks at. */
  const shot = { close: 0, at: [0, 0] as V2 };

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
    controls.reset();
    tapped([plan.plaque.x, plan.plaque.y], -1);
  };

  return {
    pour,
    shot,
    reset() {
      touch();
      controls.reset();
    },
    press(plan: Plan, at: V2) {
      touch();
      const k = under(plan, at);
      if (k === undefined) return;
      if (k === 'reset') {
        flood(plan);
        return;
      }
      if (k === VOLUME || k === APPEARANCE) slide(plan, k, at);
      else controls.flip(k);
      tapped(k === APPEARANCE || k === VOLUME ? at : controls.puck(plan, k), k);
    },
    drag(plan: Plan, at: V2, start: boolean) {
      touch();
      if (start) {
        const k = under(plan, at);
        held = typeof k === 'number' ? k : undefined;
        pressing = k !== undefined;
        grabbed = at;
        slid = false;
      }
      if (held !== undefined) {
        slid ||= Math.hypot(at[0] - grabbed[0], at[1] - grabbed[1]) > GRIP;
        if (slid) slide(plan, held, at);
      }
      if (pressing) return;
      pour.x = at[0];
      pour.y = at[1];
      pour.w = POUR.rate;
    },
    end(plan: Plan) {
      // A toggle let go halfway falls to its nearer side
      if (held !== undefined && slid) {
        if (held !== VOLUME) controls.set(held, controls.goals[held]! > 0.5 ? 1 : 0);
        tapped(controls.puck(plan, held), held);
      }
      held = undefined;
      pour.w = 0;
    },
    /** Moves on. The play waits for the water, which stands `deep` in the last row. */
    update(dt: number, plan: Plan, deep: number) {
      if (!playing) {
        shot.close -= shot.close * clock.ease(dt, 4);
        if (held === undefined && pour.w === 0) idle += dt;
        if (idle < PATIENCE) return;
        // A flood wipes what was left, unless one just did, and the play starts over
        playing = true;
        long = false;
        time = controls.washed(PATIENCE + 1) ? 0 : FLOOD.short - 0.01;
      }
      arrived ||= deep > 0.05;
      const before = time;
      const waits = !arrived && controls.fed(AIRPLANE) && late < LATEST;
      if (time + dt < PLAY.quiet[0] || !waits) time += dt;
      else late += dt;

      const at = (moment: number) => before < moment && time >= moment;
      if (at(PLAY.open)) {
        controls.set(REFRESH, 1);
        tapped(plan.tracks[REFRESH]!.from, REFRESH);
        arrived = false;
        late = 0;
      }
      if (long) {
        if (time > PLAY.quiet[0] && time < PLAY.quiet[1]) {
          controls.set(VOLUME, LOUD + (QUIET - LOUD) * ease(time, PLAY.quiet));
        }
        if (time > PLAY.loud[0] && time < PLAY.loud[1]) {
          controls.set(VOLUME, QUIET + (LOUD - QUIET) * ease(time, PLAY.loud));
        }
        if (at(PLAY.orchard)) {
          controls.set(APPEARANCE, 0);
          tapped(plan.tracks[APPEARANCE]!.from, APPEARANCE);
        }
      }
      const breaks = long ? FLOOD.long : FLOOD.short;
      if (at(breaks)) flood(plan);
      if (time >= breaks + FLOOD.rests) {
        time = 0;
        long = !long;
      }

      shot.close = ease(time, SHOT.near) * (1 - ease(time, SHOT.far));
      const [top, bottom] = [plan.tracks[REFRESH]!.from, plan.tracks[AIRPLANE]!.from];
      const down = ease(time, SHOT.down);
      shot.at = [top[0] - plan.unit * 1.2 * down, top[1] + (bottom[1] - top[1]) * down];
    },
  };
}

// Who moves the controls: a short play while nobody touches the page, or the pointer

import { clock } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Controls } from './controls.ts';
import { AIRPLANE, APPEARANCE, REFRESH, ROWS, VOLUME, type Plan, type V2 } from './layout.ts';

/**
 * The play, in seconds: the first gate opens, the volume sinks and comes back, the stream turns to
 * the orchard, and the dam breaks.
 */
const PLAY = {
  open: 1.5,
  quiet: [10.2, 11.2],
  loud: [12.4, 13.2],
  orchard: 14,
  flood: 18.4,
  end: 22.4,
} as const;
/** The camera's part: it comes to the first gate, follows the water down and draws back. */
const SHOT = { near: [0.35, 1.4], down: [2.3, 6.2], far: [3.6, 8] } as const;
/** Seconds without a touch before the play goes on. */
const PATIENCE = 16;
/** Longest it waits for the water to come down the page. */
const LATEST = 14;
/** What the pointer pours: its radius on the page, and the depth it adds in a second. */
const POUR = { radius: 0.34, rate: 1.7 };
const LOUD = 0.86;
const QUIET = 0.12;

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
  let playing = true;
  let held: number | undefined;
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
        if (k === 'reset') flood(plan);
        held = typeof k === 'number' ? k : undefined;
      }
      if (held !== undefined) {
        slide(plan, held, at);
        return;
      }
      pour.x = at[0];
      pour.y = at[1];
      pour.w = POUR.rate;
    },
    end(plan: Plan) {
      // A toggle let go halfway falls to its nearer side
      if (held !== undefined) {
        if (held !== VOLUME) controls.set(held, controls.goals[held]! > 0.5 ? 1 : 0);
        tapped(controls.puck(plan, held), held);
      }
      held = undefined;
      pour.w = 0;
    },
    /** Moves on. The play waits for the water, which `arrived` in the last row. */
    update(dt: number, plan: Plan, arrived: boolean) {
      if (!playing) {
        shot.close -= shot.close * clock.ease(dt, 4);
        if (held === undefined && pour.w === 0) idle += dt;
        if (idle < PATIENCE) return;
        // A flood wipes what was left, unless one just did, and the play starts over
        playing = true;
        late = 0;
        time = controls.washed(PATIENCE + 1) ? 0 : PLAY.flood - 0.01;
      }
      const before = time;
      const waits = !arrived && controls.fed(AIRPLANE) && late < LATEST;
      if (time + dt < PLAY.quiet[0] || !waits) time += dt;
      else late += dt;

      const at = (moment: number) => before < moment && time >= moment;
      if (at(PLAY.open)) {
        controls.set(REFRESH, 1);
        tapped(plan.tracks[REFRESH]!.from, REFRESH);
        late = 0;
      }
      if (time > PLAY.quiet[0] && time < PLAY.quiet[1]) {
        controls.set(VOLUME, LOUD + (QUIET - LOUD) * ease(time, PLAY.quiet));
      }
      if (time > PLAY.loud[0] && time < PLAY.loud[1]) {
        controls.set(VOLUME, QUIET + (LOUD - QUIET) * ease(time, PLAY.loud));
      }
      if (at(PLAY.orchard)) {
        controls.set(APPEARANCE, 0);
        tapped(
          [plan.controls[APPEARANCE]!.y - plan.unit, plan.tracks[APPEARANCE]!.to[1]],
          APPEARANCE,
        );
      }
      if (at(PLAY.flood)) flood(plan);
      if (time >= PLAY.end) time = 0;

      shot.close = ease(time, SHOT.near) * (1 - ease(time, SHOT.far));
      const [top, bottom] = [plan.tracks[REFRESH]!.from, plan.tracks[AIRPLANE]!.from];
      const down = ease(time, SHOT.down);
      shot.at = [top[0] - plan.unit * 1.2 * down, top[1] + (bottom[1] - top[1]) * down];
    },
  };
}

// Who moves the controls: a short play while nobody touches the page, or the pointer

import { d } from 'typegpu';
import { APPEARANCE, AIRPLANE, NOTIFICATIONS, REFRESH, ROWS, VOLUME, type Plan, type V2 } from './layout.ts';
import type { Controls } from './controls.ts';

/** The play: the first gate opens, the volume sinks and comes back, and the dam breaks. */
const PLAY = { open: 0.55, quiet: [9.4, 10.6], loud: [12.2, 13.2], flood: 15.2, end: 19.4 } as const;
/** Seconds without a touch before the play goes on. */
const PATIENCE = 12;
/** What the pointer pours: its radius on the page, and the depth it adds in a second. */
const POUR = { radius: 0.3, rate: 1.1 };
/** Longest it waits for the water to come down the page. */
const LATEST = 14;
const LOUD = 0.86;
const QUIET = 0.12;

const ease = (t: number) => {
  const x = Math.min(1, Math.max(0, t));
  return x * x * (3 - 2 * x);
};

export interface Heard {
  /** A finger or a mouse button came down. */
  readonly touched: () => void;
  /** A control was set. */
  readonly clicked: () => void;
}

export function createDirector(controls: Controls, heard: Heard) {
  const pour = d.vec4f(0, 0, POUR.radius, 0);
  let time = 0;
  let idle = Infinity;
  /** Seconds the play has waited for the water. */
  let late = 0;
  let playing = true;
  let held: number | undefined;

  const touch = () => {
    idle = 0;
    playing = false;
    heard.touched();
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

  const slide = (plan: Plan, k: number, x: number) => {
    const { from, to } = plan.tracks[k]!;
    controls.set(k, (x - from[0]) / (to[0] - from[0]));
  };

  return {
    pour,
    reset() {
      touch();
      controls.reset();
    },
    press(plan: Plan, at: V2) {
      touch();
      const k = under(plan, at);
      if (k === 'reset') controls.reset();
      else if (k === VOLUME) slide(plan, k, at[0]);
      else if (k === APPEARANCE) controls.set(k, at[0] < plan.drops[k]! ? 1 : 0);
      else if (k !== undefined) controls.flip(k);
      if (k !== undefined) heard.clicked();
    },
    drag(plan: Plan, at: V2, start: boolean) {
      touch();
      if (start) {
        const k = under(plan, at);
        if (k === 'reset') controls.reset();
        held = typeof k === 'number' ? k : undefined;
      }
      if (held !== undefined) {
        slide(plan, held, at[0]);
        return;
      }
      pour.x = at[0];
      pour.y = at[1];
      pour.w = POUR.rate;
    },
    end() {
      // A toggle let go halfway falls to its nearer side
      if (held === REFRESH || held === NOTIFICATIONS || held === AIRPLANE || held === APPEARANCE) {
        controls.set(held, controls.goals[held]! > 0.5 ? 1 : 0);
        heard.clicked();
      }
      held = undefined;
      pour.w = 0;
    },
    /** Moves on. The play waits for the water, which `arrived` in the last row. */
    update(dt: number, arrived: boolean) {
      if (!playing) {
        if (held === undefined && pour.w === 0) idle += dt;
        if (idle < PATIENCE) return;
        // The flood wipes what was left, and the play starts over
        playing = true;
        time = PLAY.flood - 0.01;
      }
      const before = time;
      const waits = !arrived && controls.fed(AIRPLANE) && late < LATEST;
      if (time + dt < PLAY.quiet[0] || !waits) time += dt;
      else late += dt;
      if (time < PLAY.open) late = 0;
      const at = (moment: number) => before < moment && time >= moment;
      if (at(PLAY.open)) controls.set(REFRESH, 1);
      if (time > PLAY.quiet[0] && time < PLAY.quiet[1]) {
        const t = (time - PLAY.quiet[0]) / (PLAY.quiet[1] - PLAY.quiet[0]);
        controls.set(VOLUME, LOUD + (QUIET - LOUD) * ease(t));
      }
      if (time > PLAY.loud[0] && time < PLAY.loud[1]) {
        const t = (time - PLAY.loud[0]) / (PLAY.loud[1] - PLAY.loud[0]);
        controls.set(VOLUME, QUIET + (LOUD - QUIET) * ease(t));
      }
      if (at(PLAY.flood)) controls.reset();
      if (time >= PLAY.end) time = 0;
    },
  };
}

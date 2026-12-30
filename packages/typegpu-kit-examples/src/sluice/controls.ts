// The settings themselves: what is on, where each puck stands, and which rows the water reaches

import { clock } from '@typegpu/kit';
import { APPEARANCE, REFRESH, ROWS, VOLUME, type Plan, type V2 } from './layout.ts';

/** Each control from 0, off or at its start, to 1. */
type Values = [number, number, number, number, number];

/** What the page opens with: every gate is shut, and the volume is low. */
export const OPENING: Readonly<Values> = [0, 0, 0.12, 1, 0];
/** How fast pucks slide, per second. */
const SLIDE = 11;
/** Slider value under which every notch is behind the puck. */
const SHUT = 0.08;
/** Thirst of the stone in rows the water reaches, in rows it doesn't, and after a flood. */
const THIRST = { fed: 0.35, cut: 9, after: 26 };
/** Seconds the dam stays open, and the page takes to dry behind the flood. */
const FLOOD = { open: 1.6, over: 2.4, dry: 4.8 };
/** How many times faster than usual the garden withers in a flood, and behind it. */
const WITHERS = { under: 2.5, behind: 14 };
/**
 * Level of the reservoir over the stone, in page units: behind a shut gate, which builds up a head,
 * while it runs, and in a flood. `settles` is how fast it comes down once the gate opens.
 */
const LEVEL = { held: -0.035, runs: -0.05, flood: 0.17, settles: 0.3 };

export function createControls() {
  const goals: Values = [...OPENING];
  const shown: Values = [...OPENING];
  let flooded = Infinity;
  let level = LEVEL.held;

  /** Whether row `k` lets water through to its own channels. */
  const open = (k: number) =>
    k === APPEARANCE || (k === VOLUME ? goals[k]! > SHUT : goals[k]! > 0.5);
  /** Whether water reaches row `k`. */
  const fed = (k: number): boolean => open(k) && (k === 0 || fed(k - 1));

  return {
    goals,
    shown,
    fed,
    get flooding() {
      return flooded < FLOOD.open;
    },
    /** How many times faster than usual the garden withers. */
    get withers() {
      if (flooded < FLOOD.open) return WITHERS.under;
      return flooded < FLOOD.dry ? WITHERS.behind : 1;
    },
    set(k: number, value: number) {
      goals[k] = Math.min(1, Math.max(0, value));
    },
    flip(k: number) {
      goals[k] = goals[k]! > 0.5 ? 0 : 1;
    },
    /** Opens the dam. The flood carries every control back to where the page opened. */
    reset() {
      flooded = 0;
    },
    update(dt: number) {
      const before = flooded;
      flooded += dt;
      // The wave reaches the rows one after the other
      for (let k = 0; k < ROWS; k++) {
        const passes = k === REFRESH ? FLOOD.open : 0.45 + k * 0.28;
        if (before < passes && flooded >= passes) goals[k] = OPENING[k]!;
      }
      const rest = goals[REFRESH] > 0.5 ? LEVEL.runs : LEVEL.held;
      level += (rest - level) * clock.ease(dt, LEVEL.settles);
      const pull = clock.ease(dt, SLIDE);
      for (let k = 0; k < ROWS; k++) shown[k] = shown[k]! + (goals[k]! - shown[k]!) * pull;
    },
    /** How far the page has turned from a meadow, 0, to an orchard, 1. */
    get orchard() {
      return 1 - shown[APPEARANCE];
    },
    /** Whether the last flood was this many seconds ago. */
    washed: (seconds: number) => flooded < seconds,
    /** How far the paddle of row `k` is shut, from 0 to 1. */
    shut: (k: number) => 1 - shown[k]!,
    /** Middle of the puck in row `k` on the page. */
    puck(plan: Plan, k: number): V2 {
      const { from, to } = plan.tracks[k]!;
      const t = shown[k]!;
      return [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t];
    },
    /** Thirst of the header, then of each row. */
    thirst(k: number) {
      if (k < 0) return THIRST.fed;
      if (flooded < FLOOD.over) return THIRST.fed;
      if (flooded < FLOOD.dry) return THIRST.after;
      return fed(k) ? THIRST.fed : THIRST.cut;
    },
    get level() {
      return flooded < FLOOD.open ? LEVEL.flood : level;
    },
  };
}

export type Controls = ReturnType<typeof createControls>;

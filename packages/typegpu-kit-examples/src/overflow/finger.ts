// The finger on the page: what it took hold of, and what it does there as it rests or moves

import { MODES, within, type Layout, type Mode, type Point } from './layout.ts';

/** Seconds a finger rests before it dams, and how far it may drift till then. */
const REST = 0.28;
const DRIFT = 0.015;
/** Seconds between letters while a finger holds the field. */
const PACE = 0.17;

/** Most the page tips by a finger. */
const STEEPEST = 0.34;

/** A tilt within what the page can take. */
export const most = (value: number) => Math.min(Math.max(value, -STEEPEST), 0.6);

type Does = 'pour' | 'gate' | 'tip' | 'dam' | 'press';

/** What a finger that lands at `at` begins to do, or the control it presses. */
export function touched(layout: Layout, at: Point, mode: Mode, gateAt: number) {
  const { field, segments, check, send } = layout;
  const foot = field.at[1] + field.half[1];
  const onGate = Math.abs(at[1] - foot) < 0.045 && Math.abs(at[0] - gateAt) < 0.12;
  if (mode === 'scroll' && onGate) return 'gate';
  if (within(field, at)) return 'pour';
  if (within(check, at, 0.02)) return 'check';
  if (within(send, at, 0.01)) return 'send';
  return MODES.find((each) => within(segments[each], at, 0.008)) ?? 'tip';
}

export function createFinger() {
  let does: Does | undefined;
  let at: Point = [0, 0];
  let from: Point = at;
  let last: Point = at;
  let start: Point = at;
  let base: Point = at;
  let lean: Point = at;
  let since = 0;

  return {
    get does() {
      return does;
    },
    get at() {
      return at;
    },
    /** How far it tips the page. */
    get lean() {
      return lean;
    },
    /** Lands at page point `to`, which is `screen` on the surface, on a page that leans by `now`. */
    land(what: Does, to: Point, screen: Point, now: Point) {
      does = what;
      at = to;
      from = to;
      last = to;
      start = screen;
      base = now;
      lean = now;
      since = 0;
    },
    move(to: Point, screen: Point) {
      at = to;
      if (does === 'tip')
        lean = [base[0] + (screen[0] - start[0]) * 1.1, base[1] + (screen[1] - start[1]) * 1.1];
    },
    lift() {
      does = undefined;
    },
    /**
     * Holds on for `dt` seconds. Gives the stretch of ridge it raises, whether it has just begun
     * to dam, and whether it is time for another letter.
     */
    hold(dt: number) {
      const before = since;
      since += dt;
      const rested = before < REST && since >= REST;
      const begins =
        does === 'tip' && rested && Math.hypot(at[0] - from[0], at[1] - from[1]) < DRIFT;
      if (begins) does = 'dam';
      const stroke = does === 'dam' ? ([last, at] as const) : undefined;
      const beat = does === 'pour' && Math.floor(since / PACE) > Math.floor(before / PACE);
      if (dt > 0) last = at;
      return { stroke, begins, beat };
    },
  };
}

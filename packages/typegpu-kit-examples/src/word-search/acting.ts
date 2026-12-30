// What acts are made of: a figure as the CPU moves it, what it may do to the page, and where the
// page has room for it

import type { Sound } from './audio.ts';
import type { Pose } from './figures.ts';
import type { Page, Word } from './layout.ts';

/** Seconds a found word has to itself, its letters up off the page, before its figure comes. */
export const HOLD = 0.65;

/** A figure as the CPU moves it. */
export interface Body extends Pose {
  origin: [number, number, number];
  roll: number;
  scale: number;
  time: number;
  reach: number;
  heart: [number, number];
  /** What acts keep from frame to frame: where it looks, where it means to, and how far it went. */
  look: [number, number];
  aim: [number, number];
  walked: number;
  /** Where its pupils are, which follow what it watches all the while. */
  gaze: number;
}

export interface Push {
  at: [number, number];
  radius: number;
  height: number;
  kick: number;
  /** Steps of the sheet it still kicks for. */
  left: number;
}

/** What an act does to everything but its figure. */
export interface Stagehands {
  /** Swells the paper this frame. */
  swell(x: number, y: number, radius: number, height: number): void;
  /** Kicks the paper this frame, up or down. */
  kick(x: number, y: number, radius: number, strength: number): void;
  /** Runs once, the first frame past `at` seconds: one thing to each second. */
  once(at: number, does: () => void): void;
  /** Runs `count` times, `gap` seconds apart from `from` on. */
  each(from: number, gap: number, count: number, does: (i: number) => void): void;
  /** Knocks the pen away, if the hand is the page's own. */
  toss(velocity: [number, number, number], turns: number): void;
  knock(by: number): void;
  sound(name: Sound): void;
  /** Where the pen is. */
  readonly pen: readonly [number, number, number];
  readonly dt: number;
}

export interface Act {
  /** Seconds it lasts. */
  readonly long: number;
  /** When its word is crossed off. */
  readonly done: number;
  play(body: Body, t: number, page: Page, hands: Stagehands): void;
  /** Where the pen waits meanwhile, in the hand of nobody. */
  pen(t: number, body: Body, page: Page): [number, number, number];
  /** How near the view comes to a detail, and how far up the figure that is, in its units. */
  film?(t: number): { near: number; up: number };
  /** Who turns up as well, if its word has been found before, and what it does. */
  readonly friend?: Word;
  readonly join?: Join;
}

/** What a friend does there, `lead` being the figure it joins. */
export type Join = (body: Body, t: number, page: Page, hands: Stagehands, lead: Body) => void;

export const clamp = (value: number, low: number, high: number) =>
  Math.min(Math.max(value, low), high);
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const smooth = (from: number, to: number, value: number) => {
  const t = clamp((value - from) / (to - from), 0, 1);
  return t * t * (3 - 2 * t);
};

/** Where the puzzle lies, for figures to keep off the headline and the small print. */
export const roomOf = ({ grid, half, upright }: Page) => ({
  left: grid.left,
  right: half[0],
  top: upright ? grid.top : half[1],
  bottom: upright ? grid.top - grid.rows * grid.pitch : -half[1],
});

/** Puts a figure's middle over a point of the page, `high` above it. */
export const over = (body: Body, x: number, y: number, high: number) => {
  body.origin = [x, y, high];
};

/** Up out of the page by `to` seconds, and back under it from `from`. */
export const above = (t: number, to: number, from: number, long: number) =>
  smooth(0, to, t) * (1 - smooth(from, long, t));

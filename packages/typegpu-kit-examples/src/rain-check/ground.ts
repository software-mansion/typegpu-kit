// The page as terrain: its fall towards the front, engraved grid, hollows, lip and spout

import * as sdf from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import { DAYS, GRID, HOLLOWS, LIP, PAGE, SPOUT } from './week.ts';

/** How far the page falls from its back edge to its front. */
const FALL = 0.16;
/** Depth and half width of the lines between days and between hours. */
const DAY_LINE = { depth: 0.075, half: 0.036 };
const HOUR_LINE = { depth: 0.022, half: 0.02 };
const HOLLOW = { depth: 0.075, corner: 0.1, bevel: 0.07 };
/** How far the lip's edges are eased. */
const EASE = 0.06;

const GRID_RIGHT = GRID.left + DAYS.length;
const GRID_BOTTOM = GRID.top + GRID.hours * GRID.hour;

const Slot = d.struct({ middle: d.vec2f, half: d.vec2f });
const hollows = tgpu.const(
  d.arrayOf(Slot, HOLLOWS.length),
  HOLLOWS.map(({ x, z, halfX, halfZ }) => ({
    middle: d.vec2f(x, z),
    half: d.vec2f(halfX, halfZ),
  })),
);

/** A rounded groove across `away`, the distance from its middle. */
const groove = (away: number, half: number) => {
  'use gpu';
  const across = std.saturate(1 - std.abs(away) / half);
  return across * across * (3 - 2 * across);
};

/** How much of the engraved lines is at `at`: between days in x and between hours in y. */
export const linesAt = (at: d.v2f) => {
  'use gpu';
  const day = at.x - GRID.left;
  const hour = (at.y - GRID.top) / GRID.hour;
  const inside =
    std.step(GRID.left - 0.04, at.x) *
    std.step(at.x, GRID_RIGHT + 0.04) *
    std.step(GRID.top - 0.03, at.y) *
    std.step(at.y, GRID_BOTTOM + 0.03);
  return (
    d.vec2f(
      groove(day - std.round(day), DAY_LINE.half),
      groove((hour - std.round(hour)) * GRID.hour, HOUR_LINE.half),
    ) * inside
  );
};

/** How far into a sunk free slot `at` is, from 0 at its edge to 1 on its floor. */
export const hollowAt = (at: d.v2f) => {
  'use gpu';
  let sunk = d.f32(0);
  for (let i = 0; i < HOLLOWS.length; i++) {
    const slot = hollows.$[i];
    const edge = sdf.sdRoundedBox2d(at - slot.middle, slot.half, HOLLOW.corner);
    sunk = std.max(sunk, std.smoothstep(0, -HOLLOW.bevel, edge));
  }
  return sunk;
};

/** The page without its lip. */
export const floorAt = (at: d.v2f) => {
  'use gpu';
  const lines = linesAt(at);
  const engraved = std.max(lines.x * DAY_LINE.depth, lines.y * HOUR_LINE.depth);
  return (at.y / PAGE.depth) * -FALL - std.max(engraved, hollowAt(at) * HOLLOW.depth);
};

/** The height of the front lip at `x`. Opened, from 0 to 1, all of it sinks into the tray like a gate. */
export const lipAt = (x: number, open: number) => {
  'use gpu';
  const beside = std.smoothstep(0, EASE * 2, std.abs(x - SPOUT.x) - SPOUT.half);
  return std.mix(std.mix(SPOUT.height, LIP.height, beside), -FALL, open);
};

/** The terrain water runs over. */
export const groundAt = (at: d.v2f, open: number) => {
  'use gpu';
  const floor = floorAt(at);
  const rise = std.smoothstep(LIP.from - EASE, LIP.from + EASE, at.y);
  return std.mix(floor, std.max(lipAt(at.x, open), floor), rise);
};

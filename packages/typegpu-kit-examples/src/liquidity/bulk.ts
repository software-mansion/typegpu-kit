import { d, std } from 'typegpu';
import { AWAY } from './stage.ts';

/** Half its length, half its width and half its height, in world units. */
const HULL_LONG = 2.2;
const HULL_WIDE = 0.9;
const HULL_TALL = 1;
/** How far back from the glass it lies. */
export const BACK = 1.95;

/** How full its body is along its length, from its head at -1. */
const girth = (s: number) => {
  'use gpu';
  const head = std.sqrt(std.saturate(1 - std.max(-(s + 0.42) / 0.58, 0) ** 4));
  return head * (1 - 0.86 * std.smoothstep(-0.15, 0.95, s));
};

/**
 * Height of the whale's back over a point of the land, or far below where it is not. `whale` holds
 * where it lies along the chart and the height of its middle, `AWAY` while there is none.
 */
export const backAt = (at: d.v2f, whale: d.v2f) => {
  'use gpu';
  const s = (at.x - whale.x) / HULL_LONG;
  if (whale.y <= AWAY || std.abs(s) >= 1) {
    return d.f32(-9);
  }
  const full = girth(s);
  const side = (at.y - BACK) / (HULL_WIDE * full + 0.001);
  if (std.abs(side) >= 1) {
    return d.f32(-9);
  }
  return whale.y + HULL_TALL * full * std.sqrt(1 - side * side);
};

/**
 * The part of it that the water makes way for, which lies in the land as a rise: its bulk below
 * the surface. Stranded, it lies on the bed and the water runs around and under it.
 */
export const bulkAt = (at: d.v2f, whale: d.v4f) => {
  'use gpu';
  return std.min(backAt(at, whale.xy), whale.y - 0.4 - whale.z * 1.6);
};

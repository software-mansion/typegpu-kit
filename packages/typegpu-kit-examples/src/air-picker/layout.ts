import { d, std, tgpu } from 'typegpu';

// The sheet in its own units, 1280 by 800 on a desk or 390 across on a phone, with y down

const DEGREE = Math.PI / 180;

/** Where the sea starts, as a share of the field's height. */
export const HORIZON = 0.8;
/** Radians of sky over the horizon, of sun path under it, and of compass across. */
const HIGHEST = 62 * DEGREE;
const DEEPEST = 14 * DEGREE;
const ACROSS = 84 * DEGREE;

/** The angle over the horizon at `v` down the field, finest near the horizon. */
export const riseOf = (v: number) => {
  'use gpu';
  const up = (HORIZON - v) / HORIZON;
  const under = (v - HORIZON) / (1 - HORIZON);
  return std.select(
    HIGHEST * up * (0.4 + 0.6 * up),
    -DEEPEST * under * (0.45 + 0.55 * under),
    v > HORIZON,
  );
};

/** The compass angle at `u` across the field. */
export const turnOf = (u: number) => {
  'use gpu';
  return (u - 0.5) * ACROSS;
};

/** How much flatter refraction makes the disc of a low sun, in its upper half. */
export const flatOf = (rise: number) => {
  'use gpu';
  return 1 + ramp(0.22, 0, rise) * 0.16;
};

/** How far the loupe enlarges, and where its horizon lies under its middle, in its radii. */
export const CLOSER = 13;
export const LOW = 0.14;

export const SWATCHES = 5;
export const STRIPS = 3;
/** The panel's padding, and the rows under its field, from the field's bottom. */
export const PAD = 20;
export const ROWS = { chip: 48, strips: 106, apart: 29, swatches: 196, high: 36, end: 256 };
/** The strips' tracks, from the panel's left and right. */
export const TRACK = { from: 92, to: 88 };
/** Between swatches. */
export const GAP = 8;

export type Box = readonly [x: number, y: number, width: number, height: number];

export interface Layout {
  /** Pixels per unit, and the sheet's corner in units. */
  readonly unit: number;
  readonly origin: readonly [number, number];
  readonly size: readonly [number, number];
  readonly panel: Box;
  readonly field: number;
  readonly poster: Box;
  /** The title's size, and whether the poster stands upright beside the panel, as on a desk. */
  readonly title: number;
  readonly upright: boolean;
}

/** Places the panel and the poster side by side, or one over the other on a narrow surface. */
export function layoutOf(width: number, height: number): Layout {
  if (width > height * 1.08) {
    const unit = Math.min(width / 1280, height / 800);
    const size = [width / unit, height / unit] as const;
    const origin = [(1280 - size[0]) / 2, (800 - size[1]) / 2] as const;
    const panel = [96, 64, 416, 416 + ROWS.end] as const;
    const poster = [708, 64, 476, 416 + ROWS.end] as const;
    return { unit, origin, size, panel, field: 416, poster, title: 124, upright: true };
  }
  const unit = Math.min(width / 390, height / 780);
  const size = [width / unit, height / unit] as const;
  const origin = [(390 - size[0]) / 2, 0] as const;
  const free = size[1] - ROWS.end - 48;
  const field = Math.min(358, Math.max(230, free * 0.47));
  const panel = [16, 16, 358, field + ROWS.end] as const;
  const top = panel[3] + 32;
  const poster = [16, top, 358, Math.min(size[1] - top - 16, 480)] as const;
  return { unit, origin, size, panel, field, poster, title: 64, upright: false };
}

/** Goes smoothly from 0 at `from` to 1 at `to`, whichever is larger. */
export const ramp = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((from, to, x) => {
  'use gpu';
  const t = std.saturate((x - from) / (to - from));
  return t * t * (3 - 2 * t);
});

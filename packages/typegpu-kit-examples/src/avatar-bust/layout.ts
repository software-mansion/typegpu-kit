// Where the rings, names and header go, for any shape of screen

import { EYE, OUT, RING } from './bust.ts';

const clamp = (x: number, low: number, high: number) => Math.min(Math.max(x, low), high);

export interface Spot {
  /** The ring's centre, in pixels from the top left. */
  x: number;
  y: number;
}

export interface Layout {
  readonly width: number;
  readonly height: number;
  readonly columns: number;
  readonly spots: Spot[];
  /** Pixels per head unit. */
  unit: number;
  /** How far busts come out, less where a screen has no room for them. */
  readonly out: number;
  /** Points per em of the names, 0 where the rings are too small for any. */
  type: number;
  /** The header's left edge and top, in pixels, and its points per em. */
  readonly header: { x: number; y: number; em: number };
}

/** Rings smaller than this many points across have no names. */
const NAMED = 110;
/** How far heads stand over their rings, and names hang under them, in ring diameters. */
const OVER = 0.16;
const UNDER = 0.3;

/** Lays `count` rings out in the grid that makes them largest. */
export function layOut(count: number, width: number, height: number, pixelRatio: number): Layout {
  const w = width / pixelRatio;
  const h = height / pixelRatio;
  const fit = (columns: number, named: boolean) => {
    const rows = Math.ceil(count / columns);
    const top = named ? Math.min(h * 0.12, 96) : h * 0.03;
    const across = (w * (named ? 0.94 : 0.97)) / columns;
    const down = (h * (named ? 0.985 : 0.99) - top) / rows;
    const diameter = Math.min(across / 1.14, down / (1 + OVER + (named ? UNDER : 0.02)));
    return { columns, rows, top, diameter, across: Math.min(across, diameter * 1.42), down };
  };
  const best = (named: boolean) =>
    [1, 2, 4, 8].map((n) => fit(n, named)).reduce((a, b) => (b.diameter > a.diameter ? b : a));
  let grid = best(true);
  const named = grid.diameter >= NAMED;
  if (!named) grid = best(false);

  const { columns, rows, top, diameter, across, down } = grid;
  const pitch = Math.min(down, diameter * (1 + OVER + (named ? UNDER : 0.02)) * 1.12);
  const above = top + (h * (named ? 0.985 : 0.99) - top - pitch * rows) / 2;
  const left = w / 2 - (across * columns) / 2;
  const spots = Array.from({ length: count }, (_, i) => ({
    x: (left + ((i % columns) + 0.5) * across) * pixelRatio,
    y:
      (above +
        (Math.floor(i / columns) + 0.5) * pitch +
        (named ? OVER - UNDER : OVER) * diameter * 0.5) *
      pixelRatio,
  }));
  return {
    width,
    height,
    columns,
    spots,
    unit: (diameter / 2 / RING) * pixelRatio,
    out: OUT * clamp((w * 2 * RING) / diameter / 9, 0.55, 1),
    type: named ? Math.max(11, Math.min(diameter * 0.064, 22)) : 0,
    header: {
      x: spots[0]!.x - (diameter / 2) * pixelRatio,
      y: Math.max(top * 0.3, above * 0.42) * pixelRatio,
      em: Math.max(17, Math.min(diameter * 0.105, 34)),
    },
  };
}

/**
 * Where a bust is that has come `lean` of the way out of its ring: toward the middle of the wall as
 * well, so that all of it stays in the picture. `shift` is in head units, `middle` in pixels.
 */
export function leaned({ spots, unit, out, width, height }: Layout, index: number, lean: number) {
  const spot = spots[index]!;
  const z = Math.max(lean, 0) * out;
  const swell = EYE / (EYE - z);
  const room = 1.15 * unit * (EYE / (EYE - z - 0.4));
  const inside = (at: number, size: number) =>
    clamp(at, Math.min(room, size / 2), Math.max(size - room, size / 2)) - at;
  const share = Math.min(Math.max(lean, 0) * 1.4, 1);
  const x = (inside(spot.x, width) / unit / swell) * share;
  const y = (-inside(spot.y, height) / unit / swell - 0.1) * share;
  return {
    shift: [x, y, z] as const,
    middle: { x: spot.x + x * swell * unit, y: spot.y - (y + 0.24) * swell * unit },
    swell,
  };
}

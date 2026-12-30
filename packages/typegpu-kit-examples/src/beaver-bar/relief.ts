// The landscape in the progress bar: its size, the course of its river, and the ground before any
// water. World units, with x along the bar, y up and z towards the viewer

import { d, std } from 'typegpu';

/** Cells along x and z, and the world units across the bar. */
export const GRID = { x: 1024, z: 288 } as const;
export const LENGTH = 10;
export const CELL = LENGTH / GRID.x;
export const DEPTH = GRID.z * CELL;
/** Corner radius of the bar, seen from above. */
export const CORNER = 0.62;

/** Where the river starts, turns towards the viewer and leaves the bar. */
export const SOURCE = { x: -4.35, z: -0.35 } as const;
export const DAM = { x: 3.55, z: 0.55 } as const;
/** Where the river's front stands at 0 and at 100 %. */
export const FRONT = { from: SOURCE.x + 0.5, to: DAM.x } as const;
/** The red farmhouse in the way of the lake. */
export const FARM = { x: 1.72, z: 0.62 } as const;
/** Radius of the last bend. */
const BEND = 0.55;
/** The walled basin below the dam: its left wall. */
export const BASIN = 2.82;
/** Half the river's width, and how far its bed lies below the banks. */
const RIVER = { half: 0.25, deep: 0.17 } as const;

/** The river's middle at `x`, before its last bend. */
export const courseAt = (x: number) => {
  'use gpu';
  const settled = std.smoothstep(DAM.x - 0.4, DAM.x - 2, x);
  const wild = std.sin(x * 1.55 + 0.5) * 0.42 + std.sin(x * 2.9 + 1.7) * 0.1;
  return DAM.z - BEND + wild * settled;
};

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const ramp = (from: number, to: number, x: number) => {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
};

/** World units from the middle of the river. */
function fromRiver(x: number, z: number) {
  const turn = DAM.x - BEND;
  if (x > turn) {
    if (z > DAM.z) return Math.abs(x - DAM.x);
    return Math.abs(Math.hypot(x - turn, z - DAM.z) - BEND);
  }
  const slope = (courseAt(x + 0.01) - courseAt(x - 0.01)) / 0.02;
  return Math.abs(z - courseAt(x)) / Math.hypot(1, slope);
}

/** The dry bed's height along the river. */
function bedAt(x: number, z: number) {
  const falls = mix(1.12, 0.5, ramp(-4.6, -0.6, x));
  const plain = mix(0, 0.22, ramp(-1.2, 3.2, x));
  const spill = 0.13 * ramp(DAM.z - 0.02, DEPTH / 2, z) * ramp(BASIN - 0.2, BASIN, x);
  return falls - plain - spill;
}

/** Hills with no period in sight. */
const hills = (x: number, z: number) =>
  Math.sin(x * 1.9 + z * 1.3 + 0.4) * 0.5 +
  Math.sin(x * 3.7 - z * 2.9 + 2.1) * 0.27 +
  Math.sin(x * 6.1 + z * 5.3 + 4.2) * 0.13 +
  Math.sin(x * 11.3 - z * 9.7 + 1.1) * 0.06;

/** The ground's height before the water touched it. */
export function groundAt(x: number, z: number): number {
  const out = fromRiver(x, z);
  const bed = bedAt(x, z);
  const wander = 0.03 * Math.sin(x * 7 + z * 4);
  const bank = RIVER.deep * ramp(RIVER.half * 0.45, RIVER.half * 1.35 + wander, out);
  const away = Math.max(out - RIVER.half * 1.3, 0);
  const lift = hills(x, z);

  // Mountains round the source, hills at the back, and gentle fields in front of the dam
  const high = ramp(-0.8, -4, x);
  const back = ramp(-0.35, -1.35, z);
  let ground = bed + bank + away * mix(0.045, 0.5, high) + away * lift * mix(0.03, 0.42, high);
  ground += back * (0.2 + 0.15 * lift) * mix(0.75, 1.5, high) * ramp(0.05, 0.6, away);
  ground += 0.012 * lift * ramp(0, 0.2, away);

  // Higher ground keeps the source from standing against the cut
  ground += 0.4 * ramp(-4.35, -4.95, x);

  // The rock walls of the basin, with a gap where the river goes through
  const wall = Math.min(x - BASIN, z - DAM.z);
  const beyond = Math.hypot(Math.min(x - BASIN, 0), Math.min(z - DAM.z, 0));
  const apart = wall > 0 ? wall : beyond;
  const crest = ramp(0.27, 0.09, apart + 0.03 * lift);
  const gap = z > DAM.z - 0.4 && Math.abs(x - DAM.x) < 1.2 ? ramp(0.23, 0.38, out) : 1;
  const top = 0.93 + 0.045 * lift;
  return Math.min(mix(ground, Math.max(ground, top), crest * gap), 2.4);
}

/** World units outside the bar's outline, negative inside. */
export const outside = (x: number, z: number) => {
  'use gpu';
  const over = d.vec2f(std.abs(x) - (LENGTH / 2 - CORNER), std.abs(z) - (DEPTH / 2 - CORNER));
  return (
    std.length(d.vec2f(std.max(over.x, 0), std.max(over.y, 0))) +
    std.min(std.max(over.x, over.y), 0) -
    CORNER
  );
};

/** A cell's place in the world, from its column and row. */
export const cellAt = (column: number, row: number) => {
  'use gpu';
  return d.vec2f((column + 0.5) * CELL - LENGTH / 2, (row + 0.5) * CELL - DEPTH / 2);
};

/** Every cell's height, and a map of what grows there: distance from the river, and bare rock. */
export function carve() {
  const count = GRID.x * GRID.z;
  const heights = new Float32Array(count);
  const map = new Uint8Array(count * 4);
  for (let row = 0; row < GRID.z; row++) {
    for (let column = 0; column < GRID.x; column++) {
      const i = row * GRID.x + column;
      const x = (column + 0.5) * CELL - LENGTH / 2;
      const z = (row + 0.5) * CELL - DEPTH / 2;
      heights[i] = groundAt(x, z);
      const high = ramp(1, 1.5, heights[i]!);
      const inBasin = ramp(BASIN - 0.3, BASIN - 0.05, x) * ramp(DAM.z - 0.3, DAM.z - 0.05, z);
      map[i * 4] = Math.min(fromRiver(x, z), 1) * 255;
      map[i * 4 + 1] = Math.max(high, inBasin) * 255;
    }
  }
  return { heights, map };
}

/** The carved ground on the CPU, for what stands on it and what points at it. */
export function sampler(heights: Float32Array) {
  return (x: number, z: number) => {
    const column = Math.min(Math.max((x + LENGTH / 2) / CELL - 0.5, 0), GRID.x - 1.001);
    const row = Math.min(Math.max((z + DEPTH / 2) / CELL - 0.5, 0), GRID.z - 1.001);
    const c = Math.floor(column);
    const r = Math.floor(row);
    const at = (dc: number, dr: number) => heights[(r + dr) * GRID.x + c + dc]!;
    return mix(mix(at(0, 0), at(1, 0), column - c), mix(at(0, 1), at(1, 1), column - c), row - r);
  };
}

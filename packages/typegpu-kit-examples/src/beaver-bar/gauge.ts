// Reads the river: how far along the bar it still flows, and what gets past the dam

import { readback, type Frame } from '@typegpu/kit';
import type { TgpuRoot } from 'typegpu';
import { DAM, DEPTH, FRONT, LENGTH } from './relief.ts';
import { BINS, type Water } from './water.ts';

/** The share of the water coming down from the hills that a place must still pass on to count. */
const FLOWING = 0.16;
/** A river ends where its water stands deeper than its banks, unless the lake passes it on. */
const LAKE = 0.27;
const PASSED = 0.3;
/** Where the river has gathered all its water. */
const GATHERED = -1.6;
/** Percentages at the last bend and at the dam. */
const BEND = 97;
const STUCK = 99.4;
const TURN = { x: DAM.x - 0.35, z: DAM.z - 0.35 } as const;

const share = (from: number, to: number, value: number) => (value - from) / (to - from);
const columnAt = (x: number) => Math.floor(((x + LENGTH / 2) / LENGTH) * BINS.x);
const rowAt = (z: number) => BINS.x + Math.floor(((z + DEPTH / 2) / DEPTH) * BINS.z);

/** How far the current gets without a gap wider than the bends make. */
const reach = (from: number, to: number, least: number, deepest: number, slots: Float32Array) => {
  let front = from;
  for (let i = from, gap = 0; i < to; i++) {
    if (slots[i * 4]! > least && slots[i * 4 + 1]! < deepest) {
      front = i + 1;
      gap = 0;
    } else if (++gap > 9) break;
  }
  return front;
};

export function createGauge(root: TgpuRoot, water: Water) {
  const reading = readback.create(root, water.gauge.buffer, { as: Float32Array, hz: 60 });
  const first = columnAt(FRONT.from);
  const last = columnAt(TURN.x);

  return {
    /** The percentage the river has reached, from 0 to 100. */
    percent: 0,
    /** Water through the dam and off the bar, over the usual rain. */
    through: 0,
    out: 0,
    /** The water's surface behind the dam. */
    lake: 0,

    capture: (frame: Frame) => reading.capture(frame),
    reset() {
      reading.reset();
      this.percent = 0;
      this.through = 0;
      this.out = 0;
    },

    /** Takes the newest reading, where `rain` is the water the usual cloud gives a second. */
    update(rain: number) {
      const slots = reading.latest;
      if (!slots) return;
      const at = (i: number, k = 0) => slots[i * 4 + k] ?? 0;
      const mean = (from: number, to: number, k = 0) => {
        let sum = 0;
        for (let i = from; i < to; i++) sum += at(i, k);
        return sum / (to - from);
      };
      const spring = columnAt(GATHERED);
      const least = Math.max(mean(spring - 6, spring + 6), rain * 0.5) * FLOWING;
      const dam = rowAt(DAM.z);
      const mouth = rowAt(DEPTH / 2 - 0.12);
      this.through = mean(dam + 5, dam + 9) / rain;
      const deepest = this.through > PASSED ? 9 : LAKE;
      const column = reach(first, last, least, deepest, slots);
      this.out = mean(mouth - 3, mouth) / rain;
      this.lake = Math.max(at(dam - 8, 2), at(dam - 7, 2));

      if (column < last) {
        this.percent = Math.max(share(first, last, column), 0) * BEND;
        return;
      }
      const turn = rowAt(TURN.z);
      const row = reach(turn, mouth, least, 9, slots);
      this.percent =
        row < dam
          ? BEND + share(turn, dam, row) * (STUCK - BEND)
          : STUCK + share(dam, mouth, row) * (100 - STUCK);
    },
    /** The water's level at a row of the last stretch, from the newest reading. */
    levelAt(z: number) {
      const row = Math.min(Math.max(rowAt(z), BINS.x), BINS.x + BINS.z - 2);
      return reading.latest?.[row * 4 + 2] ?? 0;
    },
    /** The river's level next to a place, which is a lake's over the fields round it. */
    besideAt(x: number, z: number) {
      if (Math.abs(x - DAM.x) < 0.6) return this.levelAt(z);
      const column = Math.min(Math.max(columnAt(x), 0), last);
      return x < DAM.x ? (reading.latest?.[column * 4 + 2] ?? 0) : 0;
    },
  };
}

export type Gauge = ReturnType<typeof createGauge>;

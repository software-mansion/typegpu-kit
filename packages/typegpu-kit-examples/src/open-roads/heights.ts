// The ground's height on the CPU, read back while it changes, for the camera to keep above and to
// zoom towards

import { readback, type cameras, type Frame } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import type { Relief } from './relief.ts';

/** How often the heights are read while the ground moves, in times a second. */
const RATE = 8;
/** Floats a corner has, its height and its water level among them. */
const STRIDE = 4;
const LEVEL = 3;
/** Steps a ray takes, and the share of the height left under it that each goes. */
const STEPS = 200;
const STRIDES = 0.5;

export function createHeights(root: TgpuRoot, relief: Relief) {
  const held = new Float32Array(d.sizeOf(relief.buffer.dataType) / 4);
  const reader = readback.create(root, relief.buffer, {
    bytes: true,
    hz: RATE,
    // Into the same array each time, as it is a megabyte
    decode(bytes) {
      held.set(new Float32Array(bytes));
      return held;
    },
  });

  /** The ground or the water at a point of a map `size` cells across. */
  const at = (size: number, x: number, z: number) => {
    const corners = reader.latest;
    if (!corners) return 0;
    const column = Math.min(Math.max(Math.round(x + size / 2), 0), size);
    const row = Math.min(Math.max(Math.round(z + size / 2), 0), size);
    const i = (row * (size + 1) + column) * STRIDE;
    return Math.max(corners[i], corners[i + LEVEL]);
  };

  return {
    at,

    /** Where a ray meets the map, or undefined beside it. */
    meet(size: number, { origin, direction }: cameras.CpuRay) {
      let t = 0;
      for (let k = 0; k < STEPS; k++) {
        const [x, y, z] = [0, 1, 2].map((axis) => origin[axis] + direction[axis] * t);
        const gap = y - at(size, x, z);
        if (gap < 0.05) {
          const over = Math.max(Math.abs(x), Math.abs(z)) <= size / 2;
          return over ? ([x, y, z] as const) : undefined;
        }
        t += Math.max(gap * STRIDES, 0.05);
      }
      return undefined;
    },

    capture: (frame: Frame) => reader.capture(frame),
    destroy: () => reader.destroy(),
  };
}

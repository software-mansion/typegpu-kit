import { COLS, FULLNESS, HALVES, HANG, PLEATS, type Layout } from './layout.ts';

const TAU = Math.PI * 2;
/** Points along a half where the length of its pleated heading is summed. */
const SAMPLES = 512;
/** How far pleats wander from an even width, in turns of the wave. */
const UNEVEN = 0.3;

/** Phase of the pleats at `t` from 0, the wall, to 1, the edge that leads. */
const phase = (t: number, half: number) =>
  TAU * (PLEATS * t + UNEVEN * Math.sin(TAU * (1.7 * t + 0.31 * half)) * Math.sin(Math.PI * t));

/**
 * The curtain's heading: sewn pleats on runners that slide along the rail. `lay` places every pin
 * of a half between its wall and its leading edge, deepening the pleats as they close up so the
 * velvet's length along the wave stays the same.
 */
export function createPleats() {
  const pins = new Float32Array(COLS * HALVES * 4);
  const lengths = new Float32Array(SAMPLES + 1);
  let laid: Layout | undefined;
  let led = Number.NaN;

  /** Length of a half's wave at `depth`, `width` wide, summed into `lengths`. */
  const measure = (half: number, width: number, depth: number) => {
    let x = 0;
    let z = 0;
    for (let i = 1; i <= SAMPLES; i++) {
      const t = i / SAMPLES;
      const nextX = t * width;
      const nextZ = Math.sin(phase(t, half)) * depth;
      lengths[i] = lengths[i - 1]! + Math.hypot(nextX - x, nextZ - z);
      x = nextX;
      z = nextZ;
    }
    return lengths[SAMPLES]!;
  };

  /** Lays the pins of `half`, whose leading edge stands `lead` past the middle of the window. */
  const layHalf = (layout: Layout, half: number, lead: number) => {
    const wall = layout.half - 0.06;
    const width = Math.max(wall + lead, 0.2);
    const cloth = layout.half * FULLNESS;
    let low = 0;
    let high = 1;
    for (let k = 0; k < 14; k++) {
      const middle = (low + high) / 2;
      if (measure(half, width, middle) < cloth) low = middle;
      else high = middle;
    }
    const total = measure(half, width, high);

    const side = half === 0 ? 1 : -1;
    let at = 0;
    for (let c = 0; c < COLS; c++) {
      const length = (c / (COLS - 1)) * total;
      while (at < SAMPLES - 1 && lengths[at + 1]! < length) at++;
      const span = lengths[at + 1]! - lengths[at]!;
      const t = (at + Math.min(1, (length - lengths[at]!) / Math.max(span, 1e-6))) / SAMPLES;
      const o = (half * COLS + c) * 4;
      pins[o] = side * (t * width - wall);
      pins[o + 1] = layout.top;
      // Pleats stand forward of the rail as deep as they stand behind it
      pins[o + 2] = HANG[half]! + Math.sin(phase(t, half)) * Math.min(high, 0.13);
    }
  };

  return {
    pins,

    /** Lays both halves' pins, `lead` past the middle. Returns whether that moved them. */
    lay(layout: Layout, lead: number) {
      if (layout === laid && Math.abs(lead - led) < 1e-5) return false;
      laid = layout;
      led = lead;
      for (let half = 0; half < HALVES; half++) layHalf(layout, half, lead);
      return true;
    },
  };
}

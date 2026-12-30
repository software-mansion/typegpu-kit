import { POST, type Layout } from './layout.ts';

/** A place the finger passes: seconds into its stroke, and world units from where it landed. */
type Stop = readonly [seconds: number, x: number, y: number];

interface Stroke {
  /** Seconds into the round that the finger lands. */
  readonly at: number;
  /** Where it lands, from the middle portrait's eyes, in post widths. */
  readonly land: readonly [number, number];
  readonly stops: readonly Stop[];
}

/** One round: a pull, a yank, a pull too far, and one the wrong way. */
const STROKES: readonly Stroke[] = [
  {
    at: 0.45,
    land: [0.0, 0.02],
    stops: [
      [0.75, -0.04, -0.72],
      [1.15, -0.02, -0.8],
      [1.45, -0.02, -0.82],
    ],
  },
  {
    at: 3.25,
    land: [0.05, 0.05],
    stops: [
      [0.12, 0.05, -0.12],
      [0.36, 0.08, -1.0],
      [0.4, 0.08, -1.12],
    ],
  },
  {
    at: 6.1,
    land: [-0.02, 0.05],
    stops: [
      [0.7, 0, -0.95],
      [1.3, 0.02, -1.25],
      [2.05, 0, -1.3],
    ],
  },
  {
    at: 11.6,
    land: [-0.85, -0.1],
    stops: [
      [1.0, 1.5, -0.2],
      [1.6, 1.7, -0.3],
      [1.75, 1.7, -0.32],
    ],
  },
];
const ROUND = 16.4;
/** Seconds the dot takes to come in before it lands, and to leave. */
const APPEAR = 0.35;

const smooth = (t: number) => t * t * (3 - 2 * t);

/** Pulls the page about by itself, until someone else does. */
export function createShow() {
  let time = 0;
  let down = false;

  return {
    restart(from = 0) {
      time = from;
      down = false;
    },
    /** Moves on by `dt` seconds, and says where the finger is and whether it holds the page. */
    update(dt: number, layout: Layout) {
      time += dt;
      if (time >= ROUND) time -= ROUND;
      const eyes = layout.slot - layout.gap - (POST.portrait / 2 - 0.05) * layout.post;
      const middle = layout.columns % 2 === 0 ? (layout.post + layout.gap) / 2 : 0;
      for (const { at, land, stops } of STROKES) {
        const since = time - at;
        const last = stops[stops.length - 1]!;
        if (since < -APPEAR || since > last[0] + APPEAR) continue;
        let [x, y] = [0, 0];
        let before: Stop = [0, 0, 0];
        for (const stop of stops) {
          const t = smooth(Math.min(Math.max((since - before[0]) / (stop[0] - before[0]), 0), 1));
          if (since >= before[0]) {
            x = before[1] + (stop[1] - before[1]) * t;
            y = before[2] + (stop[2] - before[2]) * t;
          }
          before = stop;
        }
        const scale = Math.min(1, layout.half / 1.6);
        const holds = since >= 0 && since < last[0];
        const landed = holds && !down;
        const left = down && !holds;
        down = holds;
        const shown = since < 0 ? 1 + since / APPEAR : 1 - Math.max(0, since - last[0]) / APPEAR;
        return {
          x: middle + (land[0] * layout.post + x) * scale,
          y: Math.max(eyes + land[1] * layout.post + y, -0.985),
          holds,
          landed,
          left,
          shown,
        };
      }
      const left = down;
      down = false;
      return { x: 0, y: 0, holds: false, landed: false, shown: 0, left };
    },
  };
}

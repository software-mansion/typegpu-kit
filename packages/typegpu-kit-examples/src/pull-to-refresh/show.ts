import { POST, type Layout } from './layout.ts';

/** A place the finger passes: seconds into its stroke, and world units from where it landed. */
type Stop = readonly [seconds: number, x: number, y: number];

interface Stroke {
  /** Seconds into the round that the finger lands. */
  readonly at: number;
  /** Height it lands at above the middle portrait's eyes, in post widths. */
  readonly land: number;
  /** Whether it lands on the portrait to the left, or if there is none, left of the eyes. */
  readonly beside?: boolean;
  readonly stops: readonly Stop[];
  /** Height it goes down to, on every shape of view, if that matters more than how far. */
  readonly to?: number;
  /** Whether the finger still moves as it lets go. */
  readonly flung?: boolean;
}

/** One round: a pull, one the wrong way, a yank, and a pull too far, which ends as it began. */
const STROKES: readonly Stroke[] = [
  {
    at: 1,
    land: -0.13,
    stops: [
      [0.5, -0.04, -0.62],
      [0.68, -0.03, -0.64],
      [1.25, -0.02, -0.86],
    ],
    to: -0.6,
  },
  {
    at: 3.7,
    land: -0.13,
    beside: true,
    stops: [
      [0.7, 1.15, -0.1],
      [0.95, 1.2, -0.12],
      [1.2, 0.6, -0.2],
    ],
    flung: true,
  },
  {
    at: 6.6,
    land: -0.1,
    stops: [
      [0.1, 0, -0.05],
      [0.32, 0.03, -0.96],
    ],
    to: -0.66,
    flung: true,
  },
  {
    at: 9.7,
    land: -0.13,
    stops: [
      [0.6, 0, -0.85],
      [1, 0.02, -0.97],
      [1.3, 0, -0.98],
    ],
    to: -0.74,
  },
];
const ROUND = 14.8;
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
      const aside = layout.columns > 1 ? layout.post + layout.gap : layout.post * 0.25;
      for (const { at, land, beside, stops, to, flung } of STROKES) {
        const since = time - at;
        const last = stops[stops.length - 1]!;
        if (since < -APPEAR || since > last[0] + APPEAR) continue;
        let [x, y] = [0, 0];
        let before: Stop = [0, 0, 0];
        for (const stop of stops) {
          const part = Math.min(Math.max((since - before[0]) / (stop[0] - before[0]), 0), 1);
          const t = flung && stop === last ? part : smooth(part);
          if (since >= before[0]) {
            x = before[1] + (stop[1] - before[1]) * t;
            y = before[2] + (stop[2] - before[2]) * t;
          }
          before = stop;
        }
        const scale = layout.half / 1.6;
        const top = eyes + land * layout.post;
        const deep = to === undefined ? 1 : (to - top) / last[2];
        const holds = since >= 0 && since < last[0];
        const landed = holds && !down;
        const left = down && !holds;
        down = holds;
        const shown = since < 0 ? 1 + since / APPEAR : 1 - Math.max(0, since - last[0]) / APPEAR;
        return {
          x: middle - (beside ? aside : 0) + x * scale,
          y: Math.max(top + y * deep, -0.985),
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

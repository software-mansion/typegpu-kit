// The birds that spell the warning, on the CPU: where each flies and how its wings beat

import { clamp } from './day.ts';

/** `20` as the birds hold it, a bird per mark. */
const ROWS = [
  ' xxxxx     xxxxx ',
  'xxxxxxx   xxxxxxx',
  'xx   xx   xx   xx',
  '     xx   xx   xx',
  '   xxx    xx   xx',
  ' xxx      xx   xx',
  'xxxxxxx   xxxxxxx',
  'xxxxxxx    xxxxx ',
];
const STEP = [0.049, 0.047] as const;
/** No flock keeps its rows exactly. */
const LOOSE = 0.0085;
/** The word's middle, in the panorama's radians and tangents. */
export const SIGN = [0.66, 0.57] as const;

const PLACES = ROWS.flatMap((row, y) =>
  [...row].flatMap((mark, x) =>
    mark === 'x'
      ? [
          [
            (x - 8) * STEP[0] + Math.sin(x * 5.1 + y * 9.7) * LOOSE,
            (3.5 - y) * STEP[1] + Math.cos(x * 7.3 + y * 4.9) * LOOSE,
          ] as const,
        ]
      : [],
  ),
);
export const BIRDS = PLACES.length;

/** Seconds they take to gather, spell the word and burst apart. */
export const GATHER = 1.3;
export const HELD = 1.6;
export const BURST = 1.5;
/** Half a bird's wingspan, which their box leaves room for. */
const REACH = 0.03;

export function createFlock() {
  /** Each bird's place in the panorama, its wings' slope and its bank. */
  const birds = new Float32Array(BIRDS * 4);
  /** The least and the most of all their places. */
  const box: [number, number, number, number] = [0, 0, 0, 0];

  return {
    birds,
    box: box as readonly [number, number, number, number],
    /** How well they spell the word, from 0 to 1, and -1 with no bird about. */
    formed: -1,

    /** Moves them to `flight` seconds after they set out, or below 0 for no flight. */
    update(now: number, flight: number) {
      if (flight < 0) {
        this.formed = -1;
        return;
      }
      const t = clamp(1 - flight / GATHER, 0, 1);
      const away = Math.max(flight - GATHER - HELD, 0);
      this.formed = away > 0 ? Math.max(0, 1 - away * 3) : 1 - t * t;
      const loose = t * t;
      const scatter = away * (0.5 + away * 1.6);
      const beat = now * (away > 0 ? 26 : 12);
      box.splice(0, 4, 9, 9, -9, -9);
      PLACES.forEach(([ox, oy], k) => {
        // Each comes in on a curve of its own, and leaves away from the middle
        const wild = Math.sin(k * 12.9);
        const sway = Math.sin(now * 2 + k) * 0.003;
        const x =
          SIGN[0] + ox * (1 + scatter * 3) + loose * (1.5 + wild * 0.45) + scatter * wild * 0.5;
        const y =
          SIGN[1] +
          oy * (1 + scatter * 3) +
          loose * Math.cos(k * 7.7) * 0.35 +
          scatter * (0.25 + 0.3 * Math.cos(k * 5.1));
        birds[k * 4] = x + sway;
        birds[k * 4 + 1] = y + sway;
        birds[k * 4 + 2] = Math.sin(beat + k * 2.4) * 0.5 + 0.35;
        birds[k * 4 + 3] = Math.sin(now * 1.3 + k * 1.9) * 0.17;
        box[0] = Math.min(box[0], x - REACH);
        box[1] = Math.min(box[1], y - REACH);
        box[2] = Math.max(box[2], x + REACH);
        box[3] = Math.max(box[3], y + REACH);
      });
    },
  };
}

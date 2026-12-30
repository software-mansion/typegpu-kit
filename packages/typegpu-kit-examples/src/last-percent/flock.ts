// The birds that spell the warning, on the CPU: where each flies and how its wings beat

/** `20%` as the birds hold it, a bird per mark. */
const ROWS = [
  ' xxx   xxx   xx   x',
  'x   x x   x  xx  x ',
  '   x  x   x     x  ',
  '  x   x   x    x   ',
  ' x    x   x   x  xx',
  'xxxxx  xxx   x   xx',
];
const STEP = [0.058, 0.07] as const;
/** The word's middle, in the panorama's radians and tangents. */
export const SIGN = [0.64, 0.56] as const;

const PLACES = ROWS.flatMap((row, y) =>
  [...row].flatMap((mark, x) =>
    mark === 'x' ? [[(x - 9) * STEP[0], (2.5 - y) * STEP[1]] as const] : [],
  ),
);
export const BIRDS = PLACES.length;

/** Seconds they take to gather, spell the word and burst apart. */
export const GATHER = 1.3;
export const HELD = 1.6;
const BURST = 1.5;

export function createFlock() {
  /** Each bird's place in the panorama, and its wings' slope. */
  const birds = new Float32Array(BIRDS * 4);
  let seconds = -1;

  return {
    birds,
    /** How well they spell the word, from 0 to 1, and -1 with no bird about. */
    formed: -1,
    /** Sends them in, unless they fly already. */
    fly() {
      if (seconds < 0) seconds = 0;
    },

    update(now: number, dt: number) {
      if (seconds < 0) return;
      seconds += dt;
      if (seconds > GATHER + HELD + BURST) {
        seconds = -1;
        this.formed = -1;
        return;
      }
      const t = Math.max(1 - seconds / GATHER, 0);
      const away = Math.max(seconds - GATHER - HELD, 0);
      this.formed = away > 0 ? Math.max(0, 1 - away * 3) : 1 - t * t;
      PLACES.forEach(([x, y], k) => {
        // Each comes in on a curve of its own, and leaves away from the middle
        const loose = t * t;
        const scatter = away * (0.5 + away * 1.6);
        const wild = Math.sin(k * 12.9);
        birds[k * 4] =
          SIGN[0] +
          x * (1 + scatter * 3) +
          loose * (1.5 + wild * 0.45) +
          scatter * wild * 0.5 +
          Math.sin(now * 2 + k) * 0.003;
        birds[k * 4 + 1] =
          SIGN[1] +
          y * (1 + scatter * 3) +
          loose * Math.cos(k * 7.7) * 0.35 +
          scatter * (0.25 + 0.3 * Math.cos(k * 5.1)) +
          Math.cos(now * 1.7 + k * 2) * 0.003;
        birds[k * 4 + 2] = Math.sin(now * (away > 0 ? 26 : 12) + k * 2.4) * 0.4 + 0.2;
      });
    },
  };
}

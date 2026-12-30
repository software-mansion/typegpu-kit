// Cuts pieces into particles, sews their layers and sorts what joins them into batches that never
// share a particle, so a kernel solves each batch at once

import { isOpen, outlineOf, type Piece } from './pieces.ts';

/** No neighbour, no peg. */
export const NONE = 0xffffffff;
/** A peg holds the cloth this far around it, in metres. */
const JAW = 0.026;

/** Seconds²·metres per kilogram, times the mass of a particle: how much each kind gives. */
const GIVE = { thread: 0, shear: 3e-6, bend: 1.2e-5 };

export interface Range {
  readonly first: number;
  readonly count: number;
}

export interface Joint {
  readonly a: number;
  readonly b: number;
  readonly rest: number;
  readonly give: number;
}

export interface Particle {
  readonly uv: readonly [number, number];
  readonly piece: number;
  readonly peg: number;
  /** The particles left, right, above and below, itself where the cloth ends. */
  readonly beside: readonly [number, number, number, number];
  /** 1 on the front of a sewn piece, -1 on its back, 0 on a single cloth. */
  readonly side: number;
}

export interface Pattern {
  readonly particles: readonly Particle[];
  readonly joints: readonly Joint[];
  /** Threads, then shear, then bends, each a batch without a shared particle. */
  readonly threads: readonly Range[];
  readonly shears: readonly Range[];
  readonly bends: readonly Range[];
  /** The two layers of sewn pieces: joints whose rest is 0 are seams, others keep them apart. */
  readonly pairs: readonly Joint[];
  readonly indices: Uint32Array;
  /** The first peg of each piece in the list of all pegs. */
  readonly firstPeg: readonly number[];
  readonly pegs: number;
  /** The particle nearest the middle of each piece. */
  readonly middles: readonly number[];
}

/** Joins a particle to the one `dx`, `dy` further, in batches chosen by its column and row. */
interface Weave {
  readonly dx: number;
  readonly dy: number;
  readonly give: number;
  readonly batch: (x: number, y: number) => number;
}

const THREADS: readonly Weave[] = [
  { dx: 1, dy: 0, give: GIVE.thread, batch: (x) => x % 2 },
  { dx: 0, dy: 1, give: GIVE.thread, batch: (_, y) => y % 2 },
];
const SHEARS: readonly Weave[] = [
  { dx: 1, dy: 1, give: GIVE.shear, batch: (x) => x % 2 },
  { dx: -1, dy: 1, give: GIVE.shear, batch: (x) => x % 2 },
];
const BENDS: readonly Weave[] = [
  { dx: 2, dy: 0, give: GIVE.bend, batch: (x) => (x >> 1) % 2 },
  { dx: 0, dy: 2, give: GIVE.bend, batch: (_, y) => (y >> 1) % 2 },
];

/** Cuts every piece out of a grid of its own and joins its particles. */
export function tailor(pieces: readonly Piece[]): Pattern {
  const particles: Particle[] = [];
  const pairs: Joint[] = [];
  const indices: number[] = [];
  const firstPeg: number[] = [];
  const woven = [THREADS, SHEARS, BENDS].map((weaves) =>
    weaves.map((): [Joint[], Joint[]] => [[], []]),
  );
  let pegs = 0;
  const middles: number[] = [];

  for (const [index, piece] of pieces.entries()) {
    firstPeg.push(pegs);
    const { spacing, width, height, cut, layers } = piece;
    const columns = Math.round(width / spacing) + 1;
    const rows = Math.round(height / spacing) + 1;
    const across = width / (columns - 1);
    const down = height / (rows - 1);
    const place = (x: number, y: number) => [x * across - width / 2, -y * down] as const;
    // Coarse cloth has no particle within a jaw's width
    const hold = Math.max(JAW, spacing * 0.8);
    const grids: Int32Array[] = [];
    const start = particles.length;

    for (let layer = 0; layer < layers; layer++) {
      const grid = new Int32Array(columns * rows).fill(-1);
      grids.push(grid);
      let next = particles.length;
      for (let y = 0; y < rows; y++) {
        for (let x = 0; x < columns; x++) {
          const [u, v] = place(x, y);
          if (outlineOf(cut, u, v, width, height, layer) < spacing * 1.45) {
            grid[y * columns + x] = next++;
          }
        }
      }
      const at = (x: number, y: number) =>
        x < 0 || y < 0 || x >= columns || y >= rows ? -1 : grid[y * columns + x]!;

      for (let y = 0; y < rows; y++) {
        for (let x = 0; x < columns; x++) {
          const self = at(x, y);
          if (self < 0) continue;
          const [u, v] = place(x, y);
          const held = piece.pegs.findIndex(([pu, pv]) => Math.hypot(u - pu, v - pv) < hold);
          const or = (i: number) => (i < 0 ? self : i);
          particles.push({
            uv: [u, v],
            piece: index,
            peg: held < 0 ? NONE : pegs + held,
            beside: [or(at(x - 1, y)), or(at(x + 1, y)), or(at(x, y - 1)), or(at(x, y + 1))],
            side: layers === 1 ? 0 : layer === 0 ? 1 : -1,
          });

          for (const [kind, weaves] of [THREADS, SHEARS, BENDS].entries()) {
            for (const [w, weave] of weaves.entries()) {
              const other = at(x + weave.dx, y + weave.dy);
              if (other < 0) continue;
              woven[kind]![w]![weave.batch(x, y)]!.push({
                a: self,
                b: other,
                rest: Math.hypot(weave.dx * across, weave.dy * down),
                // Seams and two layers keep a garment in shape
                give: kind === 2 && layers === 2 ? weave.give * 0.2 : weave.give,
              });
            }
          }

          const [b, c, e] = [at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)];
          if (b >= 0 && c >= 0 && e >= 0) indices.push(self, c, b, b, c, e);
        }
      }
    }

    const offCentre = (i: number) => {
      const [u, v] = particles[i]!.uv;
      return Math.hypot(u, v + height / 2);
    };
    let middle = start;
    for (let i = start; i < particles.length; i++) if (offCentre(i) < offCentre(middle)) middle = i;
    middles.push(middle);

    const [front, back] = grids;
    if (front && back) {
      for (let y = 0; y < rows; y++) {
        for (let x = 0; x < columns; x++) {
          const a = front[y * columns + x]!;
          const b = back[y * columns + x]!;
          if (a < 0 || b < 0) continue;
          const [u, v] = place(x, y);
          const seam = outlineOf(cut, u, v, width, height, 0) > -spacing && !isOpen(cut, u, v);
          pairs.push({ a, b, rest: seam ? 0 : 0.006, give: 0 });
        }
      }
    }
    pegs += piece.pegs.length;
  }

  const joints: Joint[] = [];
  const [threads, shears, bends] = woven.map((weaves) =>
    weaves.flat().map((batch): Range => {
      const first = joints.length;
      for (const joint of batch) joints.push(joint);
      return { first, count: batch.length };
    }),
  );
  return {
    particles,
    joints,
    threads: threads!,
    shears: shears!,
    bends: bends!,
    pairs,
    indices: new Uint32Array(indices),
    firstPeg,
    pegs,
    middles,
  };
}

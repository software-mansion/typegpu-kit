// Sews a garment on the CPU: panels of points into one mesh of quads, with the lengths its threads
// hold, coloured so that each batch of them can be solved at once

import { vec3, type Vec3 } from 'math';
import { BONES, CONES, type BoneName } from './body.ts';

/** What a thread does: hold its length, resist shear, resist a fold, or only stop a long stretch. */
export const THREAD = { weft: 0, warp: 1, shear: 2, fold: 3, long: 4 } as const;
type Kind = (typeof THREAD)[keyof typeof THREAD];

/**
 * Which cloth a quad is cut from: the garment's own, its ribbed bands, a trim, the second piece and
 * its bands, a collar that shows both its faces, the maker's label inside, a buttoned edge, or the
 * front of a hoodie with its pocket.
 */
export const PART = {
  main: 0,
  rib: 1,
  trim: 2,
  second: 3,
  band: 4,
  collar: 5,
  label: 6,
  placket: 7,
  pouch: 8,
} as const;
export type Part = (typeof PART)[keyof typeof PART];
/** Added to a part that is a sleeve or a leg, whose lining shows only at its end. */
export const TUBE = 16;

export interface Panel {
  /** Points in rows down the panel, each row the same points across, in the way of the weft. */
  readonly rows: readonly (readonly number[])[];
  /** Whether each row closes on itself. */
  readonly closed: boolean;
  /** The cut's length along row `r`, in metres. Default as worn. */
  readonly girth?: (r: number) => number;
  /** The cut's length from row `r` to the next. Default as worn. */
  readonly drop?: (r: number) => number;
  /** Multiplies the lengths taken from the garment as worn. */
  readonly ease?: number;
  readonly part?: Part | ((r: number, c: number) => Part);
  /** Whether row `r` is of a sleeve or a leg. */
  readonly tube?: boolean | ((r: number) => boolean);
}

export interface Batch {
  readonly first: number;
  readonly count: number;
}

export interface Pattern {
  readonly count: number;
  readonly quads: number;
  /** x, y, z as worn in the fitting pose, and how far the point keeps from the body. */
  readonly worn: Float32Array;
  /** Metres to the nearest opening, how hard the point is held, 1 if worn under another, 1 if clear of the arms. */
  readonly edge: Float32Array;
  /** Up to four bones and their weights. */
  readonly bones: Uint32Array;
  readonly weights: Float32Array;
  /** Neighbours left, right, up and down. */
  readonly around: Uint32Array;
  /** Two points, a length and a `THREAD` kind each, the weft's share of it from bit 8. */
  readonly threads: ArrayBuffer;
  readonly batches: readonly Batch[];
  /** Four corners each. */
  readonly corners: Uint32Array;
  /** The cloth's u and v at a quad's first and last corner, in metres. */
  readonly cloth: Float32Array;
  readonly parts: Uint32Array;
  /** Open edges: two points, and the point behind each, with the edge's `PART` over 16 bits. */
  readonly hems: Uint32Array;
}

const key = (a: number, b: number) => Math.min(a, b) * 65536 + Math.max(a, b);

export function createTailor() {
  const worn: Vec3[] = [];
  const lifts: number[] = [];
  const held: number[] = [];
  const clear: number[] = [];
  const limbs: (readonly BoneName[])[] = [];
  const corners: number[] = [];
  const cloth: number[] = [];
  const parts: number[] = [];
  const lengths = new Map<number, number>();
  const threads: { a: number; b: number; length: number; kind: number }[][] = [[], [], [], []];
  const around: number[] = [];
  let under = 0;

  const apart = (a: number, b: number) => vec3.distance(worn[a]!, worn[b]!);
  const lengthOf = (a: number, b: number) => lengths.get(key(a, b)) ?? apart(a, b);

  /**
   * Adds a thread once, in the group solved `turn`th in a step. `weft` is how much of its length
   * squared runs along the weft, and so grows with the garment's girth.
   */
  const seen = new Set<number>();
  const thread = (turn: number, a: number, b: number, length: number, kind: Kind, weft: number) => {
    if (a === b || seen.has(key(a, b))) return;
    seen.add(key(a, b));
    threads[turn]!.push({ a, b, length, kind: kind | (Math.round(weft * 255) << 8) });
  };

  /** Threads along a chain of points, that resist folding over two and stretching over more. */
  const along = (
    chain: readonly number[],
    closed: boolean,
    strides: readonly number[],
    weft: number,
  ) => {
    const n = chain.length;
    for (const stride of strides) {
      for (let i = 0; i < n; i++) {
        if (!closed && i + stride >= n) break;
        let length = 0;
        for (let k = 0; k < stride; k++) {
          length += lengthOf(chain[(i + k) % n]!, chain[(i + k + 1) % n]!);
        }
        const kind = stride === 2 ? THREAD.fold : THREAD.long;
        thread(stride === 2 ? 1 : 0, chain[i]!, chain[(i + stride) % n]!, length, kind, weft);
      }
    }
  };

  return {
    worn,
    held,
    clear,

    /** What was sewn so far is worn under what comes next. */
    layer() {
      under = worn.length;
    },

    /** A new point as worn, kept `lift` from the body, moving with the bones named. */
    point(at: Vec3, lift: number, limb: readonly BoneName[]) {
      worn.push(vec3.clone(at));
      lifts.push(lift);
      held.push(0);
      clear.push(0);
      limbs.push(limb);
      const i = worn.length - 1;
      around.push(i, i, i, i);
      return i;
    },

    panel({ rows, closed, girth, drop, ease = 1, part = PART.main, tube }: Panel) {
      const across = rows[0]!.length;
      const spans = closed ? across : across - 1;
      // One width of cloth for the whole panel, so its weave runs unbroken
      const width = girth ? girth(Math.floor(rows.length / 2)) : spans * 0.01;
      let v = 0;
      rows.forEach((row, r) => {
        const weft = girth && girth(r) / spans;
        for (let c = 0; c < spans; c++) {
          const a = row[c]!;
          const b = row[(c + 1) % across]!;
          const length = weft ?? apart(a, b) * ease;
          lengths.set(key(a, b), length);
          thread(3, a, b, length, THREAD.weft, 1);
          around[a * 4 + 1] = b;
          around[b * 4] = a;
        }
        const below = rows[r + 1];
        if (!below) return;
        const down = drop?.(r);
        for (let c = 0; c < across; c++) {
          const a = row[c]!;
          const b = below[c]!;
          const length = down ?? apart(a, b) * ease;
          lengths.set(key(a, b), length);
          thread(3, a, b, length, THREAD.warp, 0);
          around[a * 4 + 3] = b;
          around[b * 4 + 2] = a;
        }
      });
      for (let r = 0; r < rows.length - 1; r++) {
        const row = rows[r]!;
        const below = rows[r + 1]!;
        const tall = drop?.(r) ?? 0.01;
        for (let c = 0; c < spans; c++) {
          const next = (c + 1) % across;
          const [a, b, e, f] = [row[c]!, row[next]!, below[c]!, below[next]!];
          corners.push(a, b, e, f);
          cloth.push((c / spans) * width, v, ((c + 1) / spans) * width, v + tall);
          parts.push(
            (typeof part === 'function' ? part(r, c) : part) +
              ((typeof tube === 'function' ? tube(r) : tube) ? TUBE : 0),
          );
          const cut = girth && drop;
          const wide = (lengthOf(a, b) + lengthOf(e, f)) / 2;
          const high = (lengthOf(a, e) + lengthOf(b, f)) / 2;
          const slant = Math.hypot(wide, high);
          const weft = (wide / slant) ** 2;
          thread(2, a, f, cut ? slant : apart(a, f) * ease, THREAD.shear, weft);
          thread(2, b, e, cut ? slant : apart(b, e) * ease, THREAD.shear, weft);
        }
        v += tall;
      }
      for (const row of rows) along(row, closed, [2, 6], 1);
    },

    along,

    /** Closes the gap where one row has more points than the one it is sewn to. */
    gusset(a: number, b: number, middle: number, part: Part = PART.main) {
      corners.push(a, b, middle, middle);
      // Its cloth goes on up beside `a`, for its normal to match its neighbours'
      around[middle * 4 + 2] = around[a * 4 + 2]!;
      cloth.push(0, 0, 0.01, 0.01);
      parts.push(part);
    },

    finish(): Pattern {
      const count = worn.length;
      if (count > 32768) throw new Error(`A garment of ${count} points is too large.`);

      // An edge of the mesh with a quad on one side only is open
      const sides = new Map<
        number,
        { a: number; b: number; inA: number; inB: number; part: number; n: number }
      >();
      const side = (a: number, b: number, inA: number, inB: number, piece: number) => {
        if (a === b) return;
        const found = sides.get(key(a, b));
        if (found) found.n++;
        else sides.set(key(a, b), { a, b, inA, inB, part: piece, n: 1 });
      };
      for (let q = 0; q < corners.length; q += 4) {
        const [a, b, c, e] = corners.slice(q, q + 4) as [number, number, number, number];
        const piece = parts[q / 4]! % TUBE;
        side(a, b, c, e, piece);
        side(e, c, b, a, piece);
        side(c, a, e, b, piece);
        side(b, e, a, c, piece);
      }
      const hems: number[] = [];
      const reach = new Float32Array(count).fill(1e3);
      let front: number[] = [];
      for (const { a, b, inA, inB, part, n } of sides.values()) {
        if (n > 1) continue;
        hems.push(a, b, inA, inB | (part << 16));
        reach[a] = reach[b] = 0;
        front.push(a, b);
      }
      const near: number[][] = worn.map(() => []);
      for (const { a, b, kind } of threads[3]!) {
        if ((kind & 255) > THREAD.warp) continue;
        near[a]!.push(b);
        near[b]!.push(a);
      }
      while (front.length) {
        const next: number[] = [];
        for (const a of front) {
          for (const b of near[a]!) {
            const further = reach[a]! + lengthOf(a, b);
            if (further >= reach[b]! - 1e-5) continue;
            reach[b] = further;
            next.push(b);
          }
        }
        front = next;
      }

      // Colours each group so that no two threads of a batch share a point
      const batches: Batch[] = [];
      const ordered: (typeof threads)[number] = [];
      for (const group of threads) {
        const taken = new Uint32Array(count);
        const colours: (typeof threads)[number][] = [];
        for (const each of group) {
          const free = ~(taken[each.a]! | taken[each.b]!);
          if (free === 0) throw new Error('A point of the garment has too many threads.');
          const colour = 31 - Math.clz32(free & -free);
          taken[each.a]! |= 1 << colour;
          taken[each.b]! |= 1 << colour;
          (colours[colour] ??= []).push(each);
        }
        for (const colour of colours) {
          batches.push({ first: ordered.length, count: colour.length });
          for (const each of colour) ordered.push(each);
        }
      }
      const packed = new ArrayBuffer(ordered.length * 16);
      const ints = new Uint32Array(packed);
      const floats = new Float32Array(packed);
      ordered.forEach(({ a, b, length, kind }, i) => {
        ints.set([a, b], i * 4);
        floats[i * 4 + 2] = length;
        ints[i * 4 + 3] = kind;
      });

      const skin = skinned(worn, limbs);
      return {
        count,
        quads: corners.length / 4,
        worn: Float32Array.from(worn.flatMap((at, i) => [at[0], at[1], at[2], lifts[i]!])),
        edge: Float32Array.from(
          worn.flatMap((_, i) => [reach[i]!, held[i]!, i < under ? 1 : 0, clear[i]!]),
        ),
        ...skin,
        around: Uint32Array.from(around),
        threads: packed,
        batches,
        corners: Uint32Array.from(corners),
        cloth: Float32Array.from(cloth),
        parts: Uint32Array.from(parts),
        hems: Uint32Array.from(hems),
      };
    },
  };
}
export type Tailor = ReturnType<typeof createTailor>;

/** The bones each point moves with: the nearest of those its limb names, blended by distance. */
function skinned(worn: readonly Vec3[], limbs: readonly (readonly BoneName[])[]) {
  const bones = new Uint32Array(worn.length * 4);
  const weights = new Float32Array(worn.length * 4);
  worn.forEach((at, i) => {
    const best = new Map<BoneName, number>();
    for (const { bone, a, b, ra } of CONES) {
      if (!limbs[i]!.includes(bone)) continue;
      const way = vec3.sub(vec3.create(), b, a);
      const from = vec3.sub(vec3.create(), at, a);
      const t = Math.min(1, Math.max(0, vec3.dot(from, way) / vec3.dot(way, way)));
      const gap = Math.max(0.01, vec3.distance(from, vec3.scale(way, way, t)) - ra);
      best.set(bone, Math.min(best.get(bone) ?? 1e3, gap));
    }
    const four = [...best];
    // Sort in place because Hermes has no `toSorted`
    four.sort((a, b) => a[1] - b[1]);
    four.splice(4);
    const total = four.reduce((sum, [, gap]) => sum + gap ** -3, 0);
    four.forEach(([bone, gap], k) => {
      bones[i * 4 + k] = BONES.indexOf(bone);
      weights[i * 4 + k] = gap ** -3 / total;
    });
  });
  return { bones, weights };
}

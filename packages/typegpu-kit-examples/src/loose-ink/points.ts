import { BOUNDS, type Vec } from './form.ts';
import { areasOf, mesh } from './mesh.ts';

/** Candidate points for each one kept. */
const SPARE = 2.6;
/** The first spacing between points, and how much closer each round lets them come. */
const FIRST = 0.4;
const CLOSER = 0.86;
/** The smallest cell that candidates are sorted into. */
const FINEST = 0.02;
/** Marks an accepted candidate, nearer than any distance. */
const TAKEN = -1;

export interface Points {
  /** Triangles of the form, three corners each, for hiding what is behind it. */
  readonly triangles: Float32Array;
  /**
   * Places on the form and on the paper around it, x, y, z and 1 for paper. Any first part of them
   * is spread evenly, so a surface keeps its spacing on screen by showing a longer part up close.
   */
  readonly places: Float32Array;
  /** Places per square world unit. */
  readonly density: number;
}

/** The ellipse of paper that takes the form's shadow. */
export interface Patch {
  readonly x: number;
  readonly z: number;
  readonly across: number;
  readonly deep: number;
}

/** A small seeded generator, so that every visit prints the same dots. */
function seeded(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The box and cell edge that points are sorted into. */
interface Box {
  readonly low: Vec;
  readonly high: Vec;
  readonly cell: number;
}

/** Sorts the points `of` into cells, to visit those near a place. */
function binned(points: Float32Array, of: Uint32Array, { low, high, cell }: Box) {
  const across = low.map((from, n) => Math.floor((high[n]! - from) / cell) + 1);
  const [nx, ny, nz] = across as unknown as Vec;
  const along = (value: number, n: number) =>
    Math.min(across[n]! - 1, Math.max(0, Math.floor((value - low[n]!) / cell)));
  const binOf = (i: number) =>
    along(points[i * 3]!, 0) +
    nx * (along(points[i * 3 + 1]!, 1) + ny * along(points[i * 3 + 2]!, 2));

  const starts = new Uint32Array(nx * ny * nz + 1);
  for (const i of of) starts[binOf(i) + 1]!++;
  for (let bin = 1; bin < starts.length; bin++) starts[bin]! += starts[bin - 1]!;
  const next = starts.slice();
  const sorted = new Uint32Array(of.length);
  for (const i of of) sorted[next[binOf(i)]!++] = i;

  return {
    cell,
    /** Visits every point within `reach` of a place, and others in the same cells. */
    near([x, y, z]: Vec, reach: number, visit: (i: number) => void) {
      const [left, right] = [along(x - reach, 0), along(x + reach, 0)];
      for (let c = along(z - reach, 2); c <= along(z + reach, 2); c++) {
        for (let b = along(y - reach, 1); b <= along(y + reach, 1); b++) {
          const row = nx * (b + ny * c);
          const end = starts[row + right + 1]!;
          for (let at = starts[row + left]!; at < end; at++) visit(sorted[at]!);
        }
      }
    },
  };
}

/**
 * Spreads `count` points over the form and the paper. Each round accepts, in random order, every
 * candidate farther than the round's spacing from those accepted before, and the next round lets
 * them closer: the 3D counterpart of an ordered dither's threshold matrix, without its lattice.
 */
export function spread(count: number, patch: Patch): Points {
  const triangles = mesh();
  const sums = areasOf(triangles);
  const skin = sums[sums.length - 1]!;
  const paper = Math.PI * patch.across * patch.deep;
  const random = seeded(7);
  const total = Math.ceil(count * SPARE);
  const tries = new Float32Array(total * 3);
  const onSkin = Math.round((total * skin) / (skin + paper));

  // Steps along the triangles at an even pace, which spreads candidates better than drawing at random
  let t = 0;
  for (let i = 0; i < onSkin; i++) {
    const at = ((i + random()) / onSkin) * skin;
    while (t < sums.length - 1 && sums[t]! < at) t++;
    let u = random();
    let v = random();
    if (u + v > 1) [u, v] = [1 - u, 1 - v];
    for (let n = 0; n < 3; n++) {
      const a = triangles[t * 9 + n]!;
      tries[i * 3 + n] =
        a + (triangles[t * 9 + 3 + n]! - a) * u + (triangles[t * 9 + 6 + n]! - a) * v;
    }
  }
  for (let i = onSkin; i < total; i++) {
    const out = Math.sqrt(random());
    const angle = random() * Math.PI * 2;
    tries[i * 3] = patch.x + Math.cos(angle) * out * patch.across;
    tries[i * 3 + 2] = patch.z + Math.sin(angle) * out * patch.deep;
  }

  const order = new Uint32Array(total).map((_, i) => i);
  for (let i = total - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [order[i], order[j]] = [order[j]!, order[i]!];
  }

  /** Squared distance from each candidate to the nearest accepted one, once within a spacing. */
  const nearest = new Float32Array(total).fill(Infinity);
  const places = new Float32Array(count * 4);
  const low = [
    Math.min(BOUNDS.low[0], patch.x - patch.across),
    BOUNDS.low[1],
    Math.min(BOUNDS.low[2], patch.z - patch.deep),
  ] as const;
  const high = [
    Math.max(BOUNDS.high[0], patch.x + patch.across),
    BOUNDS.high[1],
    Math.max(BOUNDS.high[2], patch.z + patch.deep),
  ] as const;

  let kept = 0;
  let waiting = order;
  let bins = binned(tries, waiting, { low, high, cell: FIRST });
  for (let spacing = FIRST; kept < count && waiting.length > 0; spacing *= CLOSER) {
    const limit = spacing * spacing;
    if (spacing < bins.cell * 0.6 && bins.cell > FINEST) {
      bins = binned(tries, waiting, { low, high, cell: Math.max(spacing, FINEST) });
    }
    for (const i of waiting) {
      if (kept === count) break;
      if (nearest[i]! < limit) continue;
      const [x, y, z] = [tries[i * 3]!, tries[i * 3 + 1]!, tries[i * 3 + 2]!];
      places.set([x, y, z, i < onSkin ? 0 : 1], kept * 4);
      kept++;
      bins.near([x, y, z], spacing, (other) => {
        const dx = tries[other * 3]! - x;
        const dy = tries[other * 3 + 1]! - y;
        const dz = tries[other * 3 + 2]! - z;
        nearest[other] = Math.min(nearest[other]!, dx * dx + dy * dy + dz * dz);
      });
      nearest[i] = TAKEN;
    }
    waiting = waiting.filter((i) => nearest[i] !== TAKEN);
  }
  return { triangles, places, density: count / (skin + paper) };
}

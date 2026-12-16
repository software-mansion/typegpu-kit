// Which tiles fit beside which, read from the meshes. Two tiles fit where the edges they share
// have the same outline in the same materials, so no table lists the pairs by hand

import type { meshPool } from '@typegpu/kit';
import { TILES, type TileName, type Traits } from './tiles.ts';

/** How far a hill rises, in tiles, which every model of the kit keeps to. */
export const STEP = 0.37;
/** The top of the lowest ground. */
export const GROUND = 0.18;
/** Variants and sockets a cell's bits hold. */
export const MAX_VARIANTS = 256;
export const MAX_SOCKETS = 32;

/** Sides in the order a quarter turn moves them: towards −z, +x, +z and −x. */
export const SIDES = 4;
const HALF = 0.5;
/** Points an edge is compared at, clear of the corners. */
const SAMPLES = 16;
const CLOSE = 0.02;

/** Each material the kit's texture holds, a sixteenth of its width across. */
export const swatchOf = (u: number) => Math.floor(u * 16);
export const WATER_SWATCH = 6;

type Mesh = Pick<meshPool.MeshData, 'positions' | 'uvs' | 'indices'>;

/** The top of one side of a tile: its height and material at each sample, clockwise. */
interface Edge {
  readonly heights: readonly number[];
  readonly swatches: readonly number[];
}

/** A tile turned and raised, as a cell holds it. */
export interface Variant {
  readonly tile: TileName;
  /** Quarter turns clockwise, seen from above. */
  readonly turn: number;
  readonly level: number;
  /** The mean height of its edges, in steps, such as 0.5 for a slope from the lowest ground. */
  readonly height: number;
  /** The socket on each side. Two sides fit when one's socket is the other's. */
  readonly sockets: readonly number[];
  /** The socket each side accepts from the neighbour there. */
  readonly accepts: readonly number[];
}

export interface Rules {
  readonly variants: readonly Variant[];
  /** How many distinct sockets the sides have. */
  readonly sockets: number;
}

/** How far along a side a point lies, clockwise, and how far in from it. */
const SIDE_OF: readonly ((x: number, z: number) => readonly [along: number, inward: number])[] = [
  (x, z) => [x, z + HALF],
  (x, z) => [z, HALF - x],
  (x, z) => [-x, HALF - z],
  (x, z) => [-z, x + HALF],
];

/** The highest upward surface of `mesh` along one side. */
function edgeOf({ positions, uvs, indices }: Mesh, side: number): Edge {
  const heights = Array<number>(SAMPLES).fill(-1);
  const swatches = Array<number>(SAMPLES).fill(-1);
  const place = SIDE_OF[side];
  const at = (i: number) => positions.subarray(i * 3, i * 3 + 3);

  for (let t = 0; t < indices.length; t += 3) {
    const corners = [indices[t], indices[t + 1], indices[t + 2]];
    const [a, b, c] = corners.map(at);
    // The y of the face's normal, over its length
    const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const normal = [
      u[1] * v[2] - u[2] * v[1],
      u[2] * v[0] - u[0] * v[2],
      u[0] * v[1] - u[1] * v[0],
    ];
    if (normal[1] < 0.3 * Math.hypot(...normal)) continue;

    const touching = corners
      .map((i) => ({ i, y: at(i)[1], place: place(at(i)[0], at(i)[2]) }))
      .filter((corner) => corner.place[1] < 0.002);
    touching.sort((first, second) => first.place[0] - second.place[0]);
    if (touching.length < 2) continue;
    const [from, to] = [touching[0], touching.at(-1)!];
    const length = to.place[0] - from.place[0];
    if (length < 1e-4) continue;

    for (let s = 0; s < SAMPLES; s++) {
      const share = ((s + 0.5) / SAMPLES - HALF - from.place[0]) / length;
      if (share < 0 || share > 1) continue;
      const height = from.y + (to.y - from.y) * share;
      if (height <= heights[s]) continue;
      heights[s] = height;
      swatches[s] = swatchOf(uvs[from.i * 2]);
    }
  }
  return { heights, swatches };
}

const raised = (edge: Edge, by: number): Edge => ({
  ...edge,
  heights: edge.heights.map((height) => height + by),
});

/** The edge as the neighbour across it sees it. */
const facing = ({ heights, swatches }: Edge): Edge => ({
  heights: heights.toReversed(),
  swatches: swatches.toReversed(),
});

const same = (a: Edge, b: Edge) =>
  a.heights.every((height, s) => Math.abs(height - b.heights[s]) < CLOSE) &&
  a.swatches.every((swatch, s) => swatch === b.swatches[s]);

/**
 * The variants among `all` with neighbours for every side, which also fit each other round every
 * corner. Sides alone don't show a tile that never fits, such as one with open water on one side
 * and grass on the next: both have neighbours, but no tile joins those two.
 */
function placeable(all: readonly Variant[]) {
  const partner = new Map(
    all.flatMap(({ sockets, accepts }) => sockets.map((socket, side) => [socket, accepts[side]])),
  );
  // What tiles show on each side and the next one clockwise
  const corners = Array.from({ length: SIDES }, (_, side) => [
    ...new Map(
      all.map(({ sockets }) => {
        const pair = [sockets[side], sockets[(side + 1) % SIDES]] as const;
        return [pair.join(), pair];
      }),
    ).values(),
  ]);

  return all.filter(({ accepts }) =>
    accepts.every((onSide, side) => {
      const onNext = accepts[(side + 1) % SIDES];
      const past = corners[(side + 1) % SIDES].filter(([, back]) => back === onSide);
      const before = corners[(side + 3) % SIDES].filter(([back]) => back === onNext);
      return corners[(side + 2) % SIDES].some(
        ([first, second]) =>
          before.some(([, socket]) => partner.get(socket) === first) &&
          past.some(([socket]) => partner.get(socket) === second),
      );
    }),
  );
}

/**
 * Lists every turn and height of every tile that others fit all around, with equal edges numbered
 * alike. A tile that looks the same turned is listed once.
 */
export function rulesOf(meshOf: (tile: TileName) => Mesh): Rules {
  const edges: Edge[] = [];
  const socketOf = (edge: Edge) => {
    const found = edges.findIndex((other) => same(edge, other));
    return found < 0 ? edges.push(edge) - 1 : found;
  };

  let variants: Variant[] = [];
  const tiles = Object.entries(TILES) as [TileName, { levels?: readonly number[] }][];
  for (const [tile, { levels = [0] }] of tiles) {
    const mesh = meshOf(tile);
    const sides = Array.from({ length: SIDES }, (_, side) => edgeOf(mesh, side));
    for (const level of levels) {
      const at = sides.map((edge) => raised(edge, level * STEP));
      const sockets = at.map(socketOf);
      const accepts = at.map((edge) => socketOf(facing(edge)));
      const tops = at.flatMap((edge) => edge.heights);
      const mean = tops.reduce((sum, height) => sum + height, 0) / tops.length;
      const height = Math.max(0, (mean - GROUND) / STEP);
      const seen = new Set<string>();
      for (let turn = 0; turn < SIDES; turn++) {
        const turned = (each: readonly number[]) =>
          each.map((_, side) => each[(side - turn + SIDES) % SIDES]);
        const key = turned(sockets).join();
        if (seen.has(key)) continue;
        seen.add(key);
        variants.push({
          tile,
          turn,
          level,
          height,
          sockets: turned(sockets),
          accepts: turned(accepts),
        });
      }
    }
  }

  // Leaving one out can leave another without a neighbour
  for (let before = Infinity; variants.length < before;) {
    before = variants.length;
    variants = placeable(variants);
  }

  const used = [...new Set(variants.flatMap(({ sockets }) => sockets))];
  if (variants.length > MAX_VARIANTS || used.length > MAX_SOCKETS) {
    throw new RangeError(
      `${variants.length} variants with ${used.length} sockets are over ${MAX_VARIANTS} and ${MAX_SOCKETS}.`,
    );
  }
  const renumbered = (each: readonly number[]) => each.map((socket) => used.indexOf(socket));
  return {
    variants: variants.map((variant) => ({
      ...variant,
      sockets: renumbered(variant.sockets),
      accepts: renumbered(variant.accepts),
    })),
    sockets: used.length,
  };
}

/** A variant's traits, its tile's. */
export const traitsOf = ({ tile }: Variant): Traits => TILES[tile];

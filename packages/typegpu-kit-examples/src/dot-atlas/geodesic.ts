// The dots' places: an icosahedron whose faces split into finer triangular lattices, each holding
// every point of the one before it. The CPU half finds the dot a dive ends in, in double precision

import { d, std, tgpu } from 'typegpu';
import { vec3d } from 'wgpu-matrix';

/** A direction or point in double precision, as `vec3d` makes. */
export type Vec = Float64Array;

/** Lattice the splitting ends at: each edge of the icosahedron holds 2^9 dots. */
export const FINEST = 9;
/** Different worlds a dot of the finest lattice may hold. */
export const WORLDS = 64;
/** How the world in a dot follows from its face and place, alike on the CPU and the GPU. */
const NAMING = { face: 11, i: 7, j: 13 };

const FACES = 20;
const PHI = (1 + Math.sqrt(5)) / 2;

const corners: Vec[] = [];
for (const a of [-1, 1]) {
  for (const b of [-PHI, PHI]) {
    corners.push(vec3d.create(0, a, b), vec3d.create(a, b, 0), vec3d.create(b, 0, a));
  }
}
for (const corner of corners) vec3d.normalize(corner, corner);

/** An edge of the icosahedron in a unit sphere, and the distance of its faces from the middle. */
export const EDGE = 4 / Math.hypot(2, 2 * PHI);
export const INRADIUS = (PHI * PHI) / (Math.sqrt(3) * Math.hypot(1, PHI));

const adjacent = (a: number, b: number) =>
  Math.abs(vec3d.distance(corners[a], corners[b]) - EDGE) < 1e-6;

const triples: [number, number, number][] = [];
for (let a = 0; a < corners.length; a++) {
  for (let b = a + 1; b < corners.length; b++) {
    for (let c = b + 1; c < corners.length; c++) {
      if (adjacent(a, b) && adjacent(b, c) && adjacent(a, c)) triples.push([a, b, c]);
    }
  }
}

const edgeOf = (a: number, b: number) => Math.min(a, b) * corners.length + Math.max(a, b);

/**
 * Colours the edges so that each face has one of each of three colours. New dots appear on one
 * colour's direction at a time, and faces that share an edge agree on when its dots appear.
 */
function colourEdges() {
  const colours = new Map<number, number>();
  const orders = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
  ];
  const paint = (face: number): boolean => {
    if (face === FACES) return true;
    const [a, b, c] = triples[face];
    const edges = [edgeOf(a, b), edgeOf(a, c), edgeOf(b, c)];
    for (const order of orders) {
      if (edges.some((edge, k) => (colours.get(edge) ?? order[k]) !== order[k])) continue;
      const added = edges.filter((edge) => !colours.has(edge));
      edges.forEach((edge, k) => colours.set(edge, order[k]));
      if (paint(face + 1)) return true;
      for (const edge of added) colours.delete(edge);
    }
    return false;
  };
  paint(0);
  return colours;
}
const colours = colourEdges();

interface Face {
  /** Unit normal. */
  readonly normal: Vec;
  /** The corner that i and j count from, and the edges they count along. */
  readonly origin: Vec;
  readonly alongI: Vec;
  readonly alongJ: Vec;
  /** `dot(q - origin, …)` gives a point's i and j from 0 to 1. */
  readonly toI: Vec;
  readonly toJ: Vec;
}

const coloured = (p: number, q: number, colour: number) => colours.get(edgeOf(p, q)) === colour;

const faces = triples.map((triple): Face => {
  // The origin's edges have colours 0 and 1, so the edge across from it has colour 2
  const [o, i, j] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
  ]
    .map((order) => order.map((k) => triple[k]))
    .find(([p, q, r]) => coloured(p, q, 0) && coloured(p, r, 1))!;
  const origin = corners[o];
  const alongI = vec3d.sub(corners[i], origin);
  const alongJ = vec3d.sub(corners[j], origin);
  const normal = vec3d.normalize(vec3d.add(vec3d.add(corners[o], corners[i]), corners[j]));
  const cross = vec3d.cross(alongI, alongJ);
  const area = vec3d.dot(cross, cross);
  return {
    normal,
    origin,
    alongI,
    alongJ,
    toI: vec3d.scale(vec3d.cross(alongJ, cross), 1 / area),
    toJ: vec3d.scale(vec3d.cross(cross, alongI), 1 / area),
  };
});

/** A dot of the finest lattice, and which world it holds. */
export interface Dot {
  readonly direction: Vec;
  readonly world: number;
}

const COUNT = 2 ** FINEST;
/** Lattice steps from a face's edge within which no world is searched for by its number. */
const INSET = 12;

/**
 * The world in a dot. The ones on an edge are in two faces, or five at a corner, so their number
 * is the same counted from either end.
 */
const worldAt = (face: number, i: number, j: number) => {
  'use gpu';
  let along = i;
  if (i === 0) {
    along = j;
  }
  if (i === 0 || j === 0 || i + j === COUNT) {
    return (std.min(along, COUNT - along) * NAMING.i) % WORLDS;
  }
  return (face * NAMING.face + i * NAMING.i + j * NAMING.j) % WORLDS;
};

const dotAt = (face: number, i: number, j: number): Dot => {
  const { origin, alongI, alongJ } = faces[face];
  const point = vec3d.addScaled(vec3d.addScaled(origin, alongI, i / COUNT), alongJ, j / COUNT);
  return {
    direction: vec3d.normalize(point, point),
    world: worldAt(face, i, j),
  };
};

/** The lattice steps along a face to the place nearest `direction`, on the face or past its edges. */
const stepsOf = (direction: Vec, face: number): [i: number, j: number] => {
  const { normal, origin, toI, toJ } = faces[face];
  const point = vec3d.scale(direction, INRADIUS / vec3d.dot(normal, direction));
  vec3d.sub(point, origin, point);
  return [Math.round(vec3d.dot(point, toI) * COUNT), Math.round(vec3d.dot(point, toJ) * COUNT)];
};

/** The face `direction` is on, and its nearest lattice place at least `inset` from the edges. */
const placeOf = (direction: Vec, inset: number) => {
  let face = 0;
  for (let k = 1; k < FACES; k++) {
    if (vec3d.dot(faces[k].normal, direction) > vec3d.dot(faces[face].normal, direction)) face = k;
  }
  let [i, j] = stepsOf(direction, face);
  i = Math.min(Math.max(i, inset), COUNT - 2 * inset);
  j = Math.min(Math.max(j, inset), COUNT - inset - i);
  return { face, i, j };
};

/** The dot nearest `direction` that a ray meets, as a ball of `radius`. */
export function dotOnRay(direction: Vec, eye: Vec, ray: Vec, radius: number): Dot | undefined {
  let best: Dot | undefined;
  let least = Infinity;
  for (let face = 0; face < FACES; face++) {
    if (vec3d.dot(faces[face].normal, direction) < 0.7) continue;
    const [i, j] = stepsOf(direction, face);
    for (let k = 0; k < 81; k++) {
      const [ni, nj] = [i + (k % 9) - 4, j + Math.floor(k / 9) - 4];
      if (ni < 0 || nj < 0 || ni + nj > COUNT) continue;
      const each = dotAt(face, ni, nj);
      const away = vec3d.sub(each.direction, eye);
      const distance = vec3d.dot(away, ray);
      const miss = vec3d.distance(away, vec3d.scale(ray, distance));
      if (miss < radius && distance < least) [best, least] = [each, distance];
    }
  }
  return best;
}

/** The dot of the finest lattice nearest `direction`, or the nearest holding `world` when given. */
export function dotNear(direction: Vec, world?: number): Dot {
  const { face, i, j } = placeOf(direction, world === undefined ? 0 : INSET);
  let best = dotAt(face, i, j);
  if (world === undefined || best.world === world) return best;
  let least = Infinity;
  for (let di = -8; di <= 8; di++) {
    for (let dj = -8; dj <= 8; dj++) {
      const far = di * di + dj * dj + di * dj;
      if (far >= least || i + di + j + dj > COUNT - 4) continue;
      const each = dotAt(face, i + di, j + dj);
      if (each.world === world) [best, least] = [each, far];
    }
  }
  return best;
}

const constant = (field: keyof Face) =>
  tgpu.const(
    d.arrayOf(d.vec3f, FACES),
    faces.map((face) => d.vec3f(face[field][0], face[field][1], face[field][2])),
  );

/** The faces on the GPU, and which world is in a dot. */
export const lattice = {
  worldAt,
  faces: FACES,
  normal: constant('normal'),
  origin: constant('origin'),
  alongI: constant('alongI'),
  alongJ: constant('alongJ'),
  toI: constant('toI'),
  toJ: constant('toJ'),
};

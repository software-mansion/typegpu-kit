// What the donut travels with: the box that folds round it, and the scooter, houses and trees of
// the planet it is delivered on

import { quatn, vec3n } from 'wgpu-matrix';
import { ROUTE } from './donut.ts';
import type { Solids } from './solids.ts';
import { pointAt, toWorld, type Point, type Pose, type Turn } from './torus.ts';

const PINK: Point = [1, 0.36, 0.6];
const ROSE: Point = [0.98, 0.32, 0.56];
const CARD: Point = [1, 0.97, 0.9];
const FOLD: Point = [0.97, 0.88, 0.78];
const LINING: Point = [0.36, 0.78, 0.7];
const INK: Point = [0.27, 0.1, 0.2];

/** The box round a donut of size 1: half its width and its height. */
const BOX = { half: 1.72, height: 1.52, card: 0.05 };

/** A place on the counter: a middle, a turn and a size. */
export interface Placed {
  readonly at: Point;
  readonly turn: Turn;
  size: number;
}

const local: Point = [0, 0, 0];
const world: Point = [0, 0, 0];
const joined = quatn.identity();

/** Puts a part given in the space of `place`. */
function part(
  shape: Solids['boxes'],
  place: Placed,
  middle: Point,
  turn: Turn | undefined,
  half: Point,
  color: Point,
  gloss = 0,
) {
  vec3n.scale(middle, place.size, local);
  vec3n.transformQuat(local, place.turn, local);
  vec3n.add(local, place.at, world);
  if (turn) quatn.multiply(place.turn, turn, joined);
  else quatn.copy(place.turn, joined);
  const { size } = place;
  shape.add(world, joined, [half[0] * size, half[1] * size, half[2] * size], color, gloss);
}

/**
 * The box: `walls` from 0, lying flat, to 1, upright, and its `lid` from 0, open, to 1, shut.
 * `place` is the middle of its floor.
 */
export function placeBox(solids: Solids, place: Placed, walls: number, lid: number) {
  const { half, height, card } = BOX;
  part(solids.boxes, place, [0, 0, 0], undefined, [half, card, half], LINING);
  const lean = (1 - walls) * 1.62;
  const [out, up] = [Math.sin(lean), Math.cos(lean)];
  const turn = quatn.identity();
  for (let side = 0; side < 4; side++) {
    const angle = (side * Math.PI) / 2;
    quatn.fromEuler(0, angle, 0, 'xyz', turn);
    quatn.rotateX(turn, lean, turn);
    const away = half + (out * height) / 2;
    const middle: Point = [Math.sin(angle) * away, (up * height) / 2, Math.cos(angle) * away];
    part(solids.boxes, place, middle, turn, [half, height / 2, card], side % 2 ? FOLD : CARD);
  }

  // The lid hangs from the top of the back wall
  const back = Math.PI;
  const hinge: Point = [0, up * height, -(half + out * height)];
  const swing = lean + (1 - lid) * 2.1;
  quatn.fromEuler(0, back, 0, 'xyz', turn);
  quatn.rotateX(turn, swing, turn);
  const reach: Point = [0, 0, -half];
  vec3n.transformQuat(reach, turn, reach);
  vec3n.add(reach, hinge, reach);
  part(solids.boxes, place, reach, turn, [half + 0.04, card, half + 0.04], CARD);
  // The shop's sign on it: a ring of dots
  for (let k = 0; k < 14; k++) {
    const angle = (k / 14) * Math.PI * 2;
    const dot: Point = [Math.cos(angle) * 0.85, card + 0.03, -half + Math.sin(angle) * 0.85];
    vec3n.transformQuat(dot, turn, dot);
    vec3n.add(dot, hinge, dot);
    part(solids.balls, place, dot, turn, [0.2, 0.05, 0.2], PINK);
  }
}

/** The driver on a scooter with the box behind, riding along +x. `chew` opens the lid a little. */
export function placeScooter(solids: Solids, place: Placed, seconds: number, chew: number) {
  const { boxes, balls } = solids;
  const bounce = Math.abs(Math.sin(seconds * 19)) * 0.02 * (1 - chew);
  const wheel = (x: number) => part(balls, place, [x, 0.13, 0], undefined, [0.17, 0.17, 0.06], INK);
  wheel(-0.33);
  wheel(0.36);
  const y = 0.2 + bounce;
  part(boxes, place, [0, y, 0], undefined, [0.36, 0.05, 0.1], [0.2, 0.72, 0.78]);
  part(boxes, place, [-0.24, y + 0.12, 0], undefined, [0.2, 0.09, 0.11], [0.2, 0.72, 0.78]);
  part(
    boxes,
    place,
    [0.36, y + 0.2, 0],
    quatn.fromEuler(0, 0, 0.3, 'xyz'),
    [0.04, 0.26, 0.09],
    [0.2, 0.72, 0.78],
  );
  part(boxes, place, [0.3, y + 0.46, 0], undefined, [0.03, 0.03, 0.2], INK);
  // The driver, who turns round to the box to eat
  const lean = quatn.fromEuler(0, 0, -0.18 + chew * 0.5, 'xyz');
  part(balls, place, [-0.02 - chew * 0.06, y + 0.42, 0], lean, [0.13, 0.25, 0.13], [1, 0.62, 0.12]);
  const nod = chew * Math.abs(Math.sin(seconds * 11)) * 0.05;
  const head: Point = [0.05 - chew * 0.16, y + 0.76 - nod, 0];
  part(balls, place, head, undefined, [0.15, 0.15, 0.15], [1, 0.8, 0.62]);
  part(balls, place, [head[0] - 0.01, head[1] + 0.05, 0], undefined, [0.17, 0.14, 0.17], ROSE, 1);
  // The visor looks ahead, or back at the box
  const looking = chew > 0.5 ? -1 : 1;
  const visor: Point = [head[0] + looking * 0.1, head[1], 0.03];
  part(balls, place, visor, undefined, [0.1, 0.09, 0.16], INK, 1);
  if (chew > 0.5) {
    // A piece at a time, from the box to under the visor
    const way = ((seconds * 1.9) % 1) / 0.6;
    const up = Math.sin(Math.min(1, way) * Math.PI * 0.5);
    const size = way < 1 ? 1 : Math.max(0, 1 - (way - 1) * 4);
    const piece: Point = [
      RACK[0] + (visor[0] - 0.08 - RACK[0]) * up,
      RACK[1] + 0.3 + (visor[1] - RACK[1] - 0.34) * up,
      0.12,
    ];
    part(balls, place, piece, undefined, [0.13 * size, 0.1 * size, 0.1 * size], [1, 0.72, 0.3]);
    part(
      balls,
      place,
      [piece[0], piece[1] + 0.05 * size, 0.14],
      undefined,
      [0.14 * size, 0.08 * size, 0.1 * size],
      PINK,
      1,
    );
  }
  const arm = quatn.fromEuler(0, 0, chew > 0.5 ? 1 : -0.9, 'xyz');
  part(balls, place, [0.12 - chew * 0.3, y + 0.5, 0.14], arm, [0.2, 0.05, 0.05], [1, 0.62, 0.12]);
}

/** Where the scooter carries the box, in the scooter's space. */
export const RACK: Point = [-0.42, 0.42, 0];

/** The planet's houses and trees, on its own axes, clear of the route. */
const BANDS = [
  { tube: ROUTE.tube - 0.75, count: 9 },
  { tube: ROUTE.tube - 1.5, count: 8 },
];
const TOWN = BANDS.flatMap(({ tube, count }, band) =>
  Array.from({ length: count }, (_, i) => {
    const ring = ((i + band * 0.37) / count) * Math.PI * 2;
    const { point, normal } = pointAt(ring, tube, 0);
    const turn = quatn.rotationTo([0, 1, 0], normal);
    quatn.rotateY(turn, Math.PI / 2 - ring, turn);
    const tree = (i * 5 + band * 2) % 7 > 2;
    return { point, turn, tree, size: 0.85 + ((i * 7) % 5) * 0.07, color: (i + band) % 4 };
  }),
);
const WALLS: readonly Point[] = [
  [1, 0.94, 0.84],
  [1, 0.77, 0.4],
  [0.62, 0.86, 1],
  [1, 0.72, 0.78],
];

export function placeTown(solids: Solids, pose: Pose) {
  const place: Placed = { at: [0, 0, 0], turn: quatn.identity(), size: 1 };
  for (const { point, turn, tree, size, color } of TOWN) {
    toWorld(pose, point, place.at);
    quatn.multiply(pose.turn, turn, place.turn);
    place.size = pose.scale * size;
    if (tree) {
      part(solids.boxes, place, [0, 0.05, 0], undefined, [0.03, 0.08, 0.03], [0.55, 0.32, 0.2]);
      part(solids.balls, place, [0, 0.17, 0], undefined, [0.1, 0.12, 0.1], [0.2, 0.62, 0.36]);
      continue;
    }
    part(solids.boxes, place, [0, 0.1, 0], undefined, [0.12, 0.12, 0.1], WALLS[color]!);
    part(
      solids.boxes,
      place,
      [0, 0.24, 0],
      quatn.fromEuler(0, 0, Math.PI / 4, 'xyz'),
      [0.1, 0.1, 0.115],
      [0.93, 0.33, 0.3],
    );
  }
}

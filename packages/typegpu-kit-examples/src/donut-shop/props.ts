// What the donut travels with: the box that folds round it, and the scooter, houses and trees of
// the planet it is delivered on

import { quatn, vec3n } from 'wgpu-matrix';
import { mix } from './cues.ts';
import { ROUTE } from './donut.ts';
import type { Solids } from './solids.ts';
import { pointAt, toWorld, type Point, type Pose, type Turn } from './torus.ts';

const PINK: Point = [1, 0.36, 0.6];
const ROSE: Point = [0.98, 0.32, 0.56];
const CARD: Point = [1, 0.97, 0.9];
const FOLD: Point = [0.97, 0.88, 0.78];
const LINING: Point = [0.14, 0.62, 0.6];
const PAINT: Point = [0.2, 0.72, 0.78];
const JACKET: Point = [1, 0.62, 0.12];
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

/** The driver's meal: seconds a bite, bites until it is gone. */
export const MEAL = { each: 0.33, bites: 3 };
/** Where the driver's mouth is, in the scooter's space. */
export const MOUTH: Point = [0.24, 0.92, 0.16];

/**
 * The driver on a scooter with the box behind, riding along +x, `seconds` into the order and `meal`
 * seconds into eating it, below 0 before.
 */
export function placeScooter(solids: Solids, place: Placed, seconds: number, meal: number) {
  const { boxes, balls } = solids;
  const bounce = Math.abs(Math.sin(seconds * 19)) * 0.02;
  const wheel = (x: number) => part(balls, place, [x, 0.13, 0], undefined, [0.17, 0.17, 0.06], INK);
  wheel(-0.33);
  wheel(0.36);
  const y = 0.2 + bounce;
  part(boxes, place, [0, y, 0], undefined, [0.36, 0.05, 0.1], PAINT);
  part(boxes, place, [-0.24, y + 0.12, 0], undefined, [0.2, 0.09, 0.11], PAINT);
  const fork = quatn.fromEuler(0, 0, 0.3, 'xyz');
  part(boxes, place, [0.36, y + 0.2, 0], fork, [0.04, 0.26, 0.09], PAINT);
  part(boxes, place, [0.3, y + 0.46, 0], undefined, [0.03, 0.03, 0.2], INK);

  // Leaning on the handlebar, or sitting back with a donut and no hands
  const eating = Math.min(1, Math.max(0, meal / 0.15));
  const lean = quatn.fromEuler(0, 0, -0.18 * (1 - eating), 'xyz');
  part(balls, place, [-0.02, y + 0.42, 0], lean, [0.13, 0.25, 0.13], JACKET);
  const phase = (Math.max(0, meal) / MEAL.each) % 1;
  // The head comes down on every bite
  const nod = eating * Math.max(0, Math.sin(phase * Math.PI * 2 - Math.PI / 2)) * 0.05;
  const head: Point = [0.05 - eating * 0.05 + nod, y + 0.76 - nod * 0.6, 0];
  part(balls, place, head, undefined, [0.15, 0.15, 0.15], [1, 0.8, 0.62]);
  part(balls, place, [head[0] - 0.02, head[1] + 0.06, 0], undefined, [0.18, 0.15, 0.17], ROSE, 1);
  part(balls, place, [head[0] + 0.1, head[1] + 0.05, 0.03], undefined, [0.1, 0.07, 0.16], INK, 1);
  const reach = quatn.fromEuler(0, 0, mix(-0.9, 0.55, eating), 'xyz');
  const hand: Point = [0.12, y + mix(0.5, 0.52, eating), 0.15];
  part(balls, place, hand, reach, [0.2, 0.05, 0.05], JACKET);

  // What is left of it, eaten from the driver's side
  const left = MEAL.bites - Math.floor(meal / MEAL.each);
  if (meal < 0 || left <= 0) return;
  const beads = 10;
  for (let k = 0; k < beads; k++) {
    const angle = ((k + 0.5) / beads - 0.5) * Math.PI * 2 * (left / MEAL.bites);
    const middle = [MOUTH[0] + 0.07 - (1 - eating) * 0.1, MOUTH[1] - 0.06 - (1 - eating) * 0.2];
    const at: Point = [
      middle[0]! + Math.cos(angle) * 0.125,
      middle[1]! + Math.sin(angle) * 0.125,
      0.2,
    ];
    part(balls, place, at, undefined, [0.075, 0.075, 0.06], [0.95, 0.62, 0.24]);
    at[2] += 0.035;
    part(balls, place, at, undefined, [0.066, 0.066, 0.05], PINK, 1);
  }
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
    return { point, turn, tree, size: 1.05 + ((i * 7) % 5) * 0.07, color: (i + band) % 4 };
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

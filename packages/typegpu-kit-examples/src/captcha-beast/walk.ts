// The way of a walk from square to square: over and under the gutters, up walls and to the button

import type { Layout } from './layout.ts';
import { BUTTON, columnOf, rowOf } from './squares.ts';
import type { Knot } from './trail.ts';

/** How deep the cat rests behind the bars, and how it passes a gutter: before or behind it. */
const DEPTH = { rest: -0.2, front: 0.3, behind: -0.24 };
/** How far a turn on the spot takes it back. */
const TURN = 0.2;

/** Where the cat stands in a place. */
export const floorOf = (layout: Layout, place: number): Knot => {
  const { gutter, button } = layout.board;
  if (place === BUTTON)
    return {
      x: button.x + button.z - (layout.wide ? 0.45 : 0.42),
      y: button.y + button.w,
      z: 0.14,
      ground: 1,
    };
  return {
    x: columnOf(place) - 1,
    y: rowOf(place) - 1.5 + gutter.y / 2,
    z: DEPTH.rest,
    ground: 1,
  };
};

/** A walk to plan: the squares, one after another, and how the cat stands before it. */
export interface Walk {
  readonly squares: readonly number[];
  readonly start: Knot;
  /** The place it stands in. */
  readonly cat: number;
  /** The side it faces, -1 or 1, and the one it is to face at the end, if that matters. */
  readonly heading: number;
  readonly faces?: number | undefined;
}

/** The way of a walk, and the side the cat faces after it. */
export function walk(
  layout: Layout,
  { squares, start, cat, heading, faces }: Walk,
): { knots: Knot[]; facing: number } {
  const knots: Knot[] = [];
  let facing = heading;
  let at = start;
  let front = true;
  let place = cat;
  squares.forEach((next, i) => {
    const last = i === squares.length - 1;
    const after = squares[i + 1];
    const climbs =
      after !== undefined &&
      after !== BUTTON &&
      next !== BUTTON &&
      columnOf(after) === columnOf(next);
    const to = floorOf(layout, next);
    const from = place === BUTTON ? start : floorOf(layout, place);
    const across = Math.sign(to.x - at.x) || facing;
    const level = Math.abs(to.y - from.y) < 0.01;
    const turned = Math.abs(to.x - from.x) > 0.01 && across !== facing;
    if (turned) {
      // Doubles back past its own shoulder, nearer to us
      knots.push(
        { ...at, x: at.x + facing * 0.08, z: at.z + 0.12 },
        { ...at, x: at.x - facing * 0.02, z: at.z + 0.32 },
      );
      facing = across;
    }
    if (level) {
      const z = front ? DEPTH.front : DEPTH.behind;
      knots.push({ x: (from.x + to.x) / 2, y: to.y, z, ground: 1 });
      front = !front;
    } else if (next === BUTTON || place === BUTTON) {
      // A leap, and a step on from where it lands
      const x = to.x - facing * 0.34;
      const { wide } = layout;
      // Over the grid's edge, in front of its bar, when the button stands beside the grid
      const over = wide ? -1.54 : (at.x + x) / 2;
      const far = at.y > 0.3;
      // Low from high up, clear of the headline
      const y = Math.max(at.y, to.y) + (far ? 0.12 : 0.3);
      knots.push({ x: over, y, z: DEPTH.front, ground: 0 });
      if (far) knots.push({ x: wide ? over : x, y: 0.1, z: DEPTH.front, ground: 0 });
      knots.push({ ...to, x });
    } else {
      // Up or down in front of the bar, and a step on, so that it sits on its own feet
      const x = to.x - facing * 0.3;
      knots.push({ x, y: (from.y + to.y) / 2 + 0.05, z: DEPTH.front, ground: 0 });
      front = false;
      if (climbs) {
        // Straight on up, without a stop in between
        at = { x, y: to.y + 0.2, z: DEPTH.front, ground: 0 };
        knots.push(at);
        place = next;
        return;
      }
      knots.push({ ...to, x: to.x - facing * 0.2 });
    }
    // Leaves room for the head at the grid's edge, and turns up a wall in a wide bend
    const edge = next !== BUTTON && columnOf(next) - 1 === facing;
    const turns = last && faces && faces !== facing;
    const ahead = climbs ? -0.36 : turns ? TURN : last && edge ? -0.06 : 0;
    at = { ...to, x: to.x + facing * ahead };
    knots.push(at);
    place = next;
  });
  if (faces && faces !== facing) {
    // Turns on the spot, nearer to us
    facing = faces;
    at = { ...at, x: at.x + facing * TURN };
    knots.push(
      { ...at, x: at.x - facing * 0.18, z: at.z + 0.2 },
      { ...at, x: at.x - facing * 0.11, z: at.z + 0.03 },
      at,
    );
  }
  return { knots, facing };
}

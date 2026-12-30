// Sprinkles: they fall, land where there is donut to land on, stick and turn with it

import { quatn, vec3n } from 'wgpu-matrix';
import type { Printer } from './print.ts';
import type { Solids } from './solids.ts';
import { distance, toOwn, toWorld, type Point, type Pose, type Turn } from './torus.ts';
import { RING } from './icing.ts';
import { glyphOf } from './strokes.ts';

const CAPACITY = 220;
const GRAVITY = -13;
/** What a sprinkle is, and how tall it is printed in the world. */
const MARKS = [..."!,;:*~?/'!"].map(glyphOf);
const TALL = 0.3;
/** Its size as a solid, in the box. */
const HALF = [0.032, 0.1, 0.032] as const;
const COLORS: readonly Point[] = [
  [1, 0.98, 0.9],
  [1, 0.86, 0.2],
  [0.24, 0.84, 0.8],
  [0.45, 0.3, 0.95],
  [1, 0.42, 0.2],
];

interface Sprinkle {
  readonly at: Point;
  readonly velocity: Point;
  /** In the world while it falls, on the donut's own axes once it sticks. */
  readonly turn: Turn;
  readonly color: Point;
  readonly spin: Point;
  readonly glyph: number;
  stuck: boolean;
  gone: boolean;
}

const random = (from: number, to: number) => from + Math.random() * (to - from);

export const SPRINKLES = CAPACITY;

export function createSprinkles() {
  let sprinkles: Sprinkle[] = [];
  const own: Point = [0, 0, 0];
  const turned = quatn.identity();
  const change = quatn.identity();
  const at: Point = [0, 0, 0];
  const tip: Point = [0, 0, 0];
  const normal: Point = [0, 0, 0];

  return {
    /** Drops one from `y` over a point of the counter. */
    drop(x: number, y: number, z: number, speed = -2) {
      if (sprinkles.length >= CAPACITY) sprinkles.shift();
      sprinkles.push({
        at: [x, y, z],
        velocity: [random(-0.3, 0.3), speed, random(-0.3, 0.3)],
        turn: quatn.fromEuler(random(0, 6), random(0, 6), random(0, 6), 'xyz'),
        color: COLORS[Math.floor(random(0, COLORS.length))]!,
        spin: [random(-9, 9), random(-4, 4), random(-9, 9)],
        glyph: MARKS[Math.floor(random(0, MARKS.length))]!,
        stuck: false,
        gone: false,
      });
    },

    clear() {
      sprinkles = [];
    },

    /** Moves what falls, past where `eaten` says there is no donut left. Returns how many landed. */
    step(dt: number, pose: Pose, eaten: (own: Point) => boolean) {
      let landed = 0;
      for (const one of sprinkles) {
        if (one.stuck) continue;
        one.velocity[1] += GRAVITY * dt;
        vec3n.addScaled(one.at, one.velocity, dt, one.at);
        quatn.fromEuler(one.spin[0] * dt, one.spin[1] * dt, one.spin[2] * dt, 'xyz', change);
        quatn.multiply(change, one.turn, one.turn);
        if (one.at[1] < -4) one.gone = true;
        toOwn(pose, one.at, own);
        if (distance(own) > 0 || eaten(own)) continue;

        // It lies down along the icing and turns with it from now on
        landed++;
        one.stuck = true;
        const out = Math.hypot(own[0], own[2]) || 1;
        const outward: Point = [
          own[0] - (own[0] / out) * RING,
          own[1],
          own[2] - (own[2] / out) * RING,
        ];
        vec3n.normalize(outward, outward);
        vec3n.addScaled(own, outward, -distance(own) + 0.012, one.at);
        const side = vec3n.normalize(
          vec3n.cross(outward, [random(-1, 1), random(-1, 1), random(-1, 1)]),
        );
        quatn.rotationTo([0, 1, 0], side, one.turn);
      }
      if (sprinkles.some((one) => one.gone)) sprinkles = sprinkles.filter((one) => !one.gone);
      return landed;
    },

    /** Knocks off every sprinkle within `radius` of a point of the donut's space. */
    knock([x, y, z]: Point, radius: number) {
      for (const one of sprinkles) {
        if (!one.stuck || Math.hypot(one.at[0] - x, one.at[1] - y, one.at[2] - z) > radius)
          continue;
        one.gone = true;
      }
      sprinkles = sprinkles.filter((one) => !one.gone);
    },

    /** Keeps only those within `radius` of a point, as on the last crumb. */
    keep([x, y, z]: Point, radius: number) {
      sprinkles = sprinkles.filter(
        (one) => one.stuck && Math.hypot(one.at[0] - x, one.at[1] - y, one.at[2] - z) < radius,
      );
    },

    /**
     * Prints them as the punctuation they are, where they face an eye that way, with `unit` pixels
     * to a unit of the world.
     */
    print(
      printer: Printer,
      pose: Pose,
      eye: Point,
      unit: number,
      onScreen: (at: ArrayLike<number>) => { readonly x: number; readonly y: number },
    ) {
      for (const one of sprinkles) {
        let size = TALL * unit;
        if (one.stuck) {
          const out = Math.hypot(one.at[0], one.at[2]) || 1;
          const inner = 1 - RING / out;
          vec3n.set(one.at[0] * inner, one.at[1], one.at[2] * inner, normal);
          vec3n.normalize(vec3n.transformQuat(normal, pose.turn, normal), normal);
          size *= pose.scale * Math.min(1, Math.max(0, vec3n.dot(normal, eye) * 5 - 0.6));
          if (size <= 0) continue;
          toWorld(pose, one.at, at);
          quatn.multiply(pose.turn, one.turn, turned);
        } else {
          vec3n.copy(one.at, at);
          quatn.copy(one.turn, turned);
        }
        const from = onScreen(at);
        vec3n.transformQuat([0, 0.1, 0], turned, tip);
        const to = onScreen(vec3n.add(at, tip, tip));
        const turn = Math.atan2(to.x - from.x, from.y - to.y);
        printer.add(from.x, from.y, size, turn, one.glyph, one.color);
      }
    },

    /** Places them as solids for this frame, for the box to cover. */
    place(solids: Solids, pose: Pose) {
      for (const one of sprinkles) {
        const size = one.stuck ? pose.scale : 1;
        const half: Point = [HALF[0] * size, HALF[1] * size, HALF[2] * size];
        if (one.stuck) {
          toWorld(pose, one.at, at);
          quatn.multiply(pose.turn, one.turn, turned);
          solids.balls.add(at, turned, half, one.color, 0);
        } else {
          solids.balls.add(one.at, one.turn, half, one.color, 0);
        }
      }
    },
  };
}

export type Sprinkles = ReturnType<typeof createSprinkles>;

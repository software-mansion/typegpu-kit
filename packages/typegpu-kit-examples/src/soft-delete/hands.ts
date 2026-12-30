import type { cameras } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import { type Air, Hand, NOTHING, type Fleet } from './canopy.ts';
import type { Desk } from './desk.ts';
import { CELLS, COWARD } from './files.ts';
import { buttonUnder, cellUnder, inWindow, WINDOW, type ButtonName } from './layout.ts';

type Vec3 = [number, number, number];
type View = Pick<cameras.OrbitCamera, 'rayAt'>;

/** How far in front of the window a carried file hangs. */
const LIFT = 1.3;
/** Speed of the air a stroke gives, as a share of the pointer's, its most, and how fast it dies. */
export const GUST = { stroke: 1.5, hover: 0.35, most: 15, settle: 1.9, reach: 4.2 };
/** Where the air a stroke moves is, along the view. */
const DEEP = 42;
/** Room round a file and a canopy that still counts as a hit. */
const ROOM = { file: 1.35, canopy: 0.35 };
/** How far the coward has to be pushed before it goes. */
export const BRINK = 1.75;
/** How far it gives for each unit it is dragged. */
const GRIT = 0.6;

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) =>
  a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;

export type Hands = ReturnType<typeof createHands>;

/** What the pointer holds and blows, whether a person or the show moves it. */
export function createHands(
  view: View,
  desk: Desk,
  fleet: Fleet,
  on: { touch(): void; push(button: ButtonName): void; pick(): void; drop(file: number): void },
) {
  const ray = { origin: [0, 0, 0] as Vec3, direction: [0, 0, -1] as Vec3 };
  const hand: d.Infer<typeof Hand> = { ...NOTHING };
  const gust = d.vec3f();
  let grab = 0;
  let stroke: 'file' | 'cloth' | 'air' | 'shove' | undefined;
  let shoved = 0;
  let depth = 0;
  let toDepth = 0;
  /** Where the stroke was at the last frame, where it is now, and how hard it blows. */
  let last: Vec3 = [0, 0, 0];
  let stroked: Vec3 | undefined;
  let push = 0;
  let moved = -1;
  let now = 0;

  const aim = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    hand.start = d.vec3f(...ray.origin);
    hand.along = d.vec3f(...ray.direction);
  };
  /** The point of the ray at height `z` towards the viewer. */
  const onPlane = (z: number): Vec3 => {
    const t = (z - ray.origin[2]) / ray.direction[2];
    return [0, 1, 2].map((k) => ray.origin[k]! + ray.direction[k]! * t) as Vec3;
  };
  const depthTo = (z: number) => (z - ray.origin[2]) / ray.direction[2];

  /** The nearest file or canopy in the air under the ray. */
  const inAir = () => {
    let found: { file: number; cloth: boolean; depth: number } | undefined;
    for (const [i, { place }] of desk.files.entries()) {
      const body = desk.body(i);
      if (place !== 'air' || !body) continue;
      const balls = [
        {
          at: [0, 1, 2].map((k) => (body.at[0]![k]! + body.at[1]![k]! + body.at[2]![k]!) / 3),
          radius: ROOM.file,
          cloth: false,
        },
        { at: body.centre, radius: body.radius + ROOM.canopy, cloth: true },
      ];
      for (const { at, radius, cloth } of balls) {
        if (cloth && !desk.files[i]!.open) continue;
        const toward = [0, 1, 2].map((k) => at[k]! - ray.origin[k]!);
        const along = dot(toward, ray.direction);
        const off = Math.sqrt(Math.max(dot(toward, toward) - along * along, 0));
        if (off < radius && along > 0 && along < (found?.depth ?? Infinity)) {
          found = { file: i, cloth, depth: along };
        }
      }
    }
    return found;
  };

  /** Notes where a stroke is; `update` works out the speed of the air it moves. */
  const blow = (x: number, y: number, gain: number, fresh: boolean) => {
    aim(x, y);
    stroked = [0, 1, 2].map((k) => ray.origin[k]! + ray.direction[k]! * DEEP) as Vec3;
    push = gain;
    if (fresh) last = stroked;
    moved = now;
  };

  const take = (file: number, cloth: boolean, far: number) => {
    hand.file = file;
    hand.cloth = cloth ? 1 : 0;
    hand.grab = ++grab;
    depth = far;
    toDepth = far;
    stroke = cloth ? 'cloth' : 'file';
  };

  /** Lets go of a file: into its cell over the window, or into the air. */
  const release = () => {
    if (stroke === 'file' && hand.file >= 0) {
      const point = onPlane(WINDOW.z + LIFT);
      const file = hand.file;
      if (inWindow(point[0], point[1], -0.4)) desk.back(file);
      else {
        desk.fall(file, [0, 0, 0], [0, 0]);
        on.drop(file);
      }
    }
    if (stroke === 'shove') desk.coward.goal = 0;
    hand.file = -1;
    stroke = undefined;
  };

  const press = (x: number, y: number) => {
    aim(x, y);
    const [px, py] = onPlane(WINDOW.z);
    if (inWindow(px, py)) {
      const button = buttonUnder(px, py);
      if (button) return on.push(button);
      const cell = cellUnder(px, py);
      if (cell >= 0 && cell < CELLS) {
        if (cell === COWARD && desk.coward.fear > 0) desk.coward.goal += 0.6;
        else desk.choose(cell);
        on.pick();
      }
      return;
    }
    // A tap in the air puffs it upward
    blow(x, y, 0, true);
    stroked = undefined;
    gust.y = 11;
  };

  const pointing: Pointing = {
    move(x, y) {
      blow(x, y, GUST.hover, now - moved > 0.2);
    },
    leave() {
      moved = -1;
    },
    press(x, y) {
      on.touch();
      press(x, y);
    },
    drag(x, y, start) {
      on.touch();
      if (!start) {
        if (stroke === 'air') return blow(x, y, GUST.stroke, false);
        aim(x, y);
        if (stroke === 'shove') {
          desk.coward.goal = Math.max((onPlane(WINDOW.z)[0] - shoved) * GRIT, 0);
          return;
        }
        if (stroke === 'file') {
          // Close to the window it hangs in front of it, and beyond its edge it swings out
          const point = onPlane(WINDOW.z + LIFT);
          if (desk.files[hand.file]?.open === false || inWindow(point[0], point[1], 1))
            toDepth = depthTo(WINDOW.z + LIFT);
        }
        return;
      }
      release();
      aim(x, y);
      const [px, py] = onPlane(WINDOW.z);
      if (inWindow(px, py)) {
        const cell = cellUnder(px, py);
        if (cell === COWARD && desk.files[cell]!.place === 'window') {
          // It holds on to the page and has to be shoved over the edge
          desk.coward.fear = Math.max(desk.coward.fear, 0.01);
          stroke = 'shove';
          shoved = px;
          return on.pick();
        }
        if (!buttonUnder(px, py) && cell >= 0 && desk.files[cell]!.place === 'window') {
          desk.lift(cell);
          take(cell, false, depthTo(WINDOW.z + LIFT));
          on.pick();
          return;
        }
        if (buttonUnder(px, py)) return press(x, y);
      }
      const hit = inAir();
      if (hit) {
        if (!hit.cloth) desk.lift(hit.file);
        take(hit.file, hit.cloth, hit.depth);
        on.pick();
        return;
      }
      stroke = 'air';
      blow(x, y, GUST.stroke, true);
    },
    end: release,
  };

  return {
    pointing,
    /** Whether a stroke is held down. */
    get busy() {
      return stroke !== undefined;
    },
    /** Whether a file hangs from the pointer, for the window's edge to light up. */
    get carrying() {
      return stroke === 'file';
    },
    /** Holds a file at a place in the world, as the show's own cursor does. */
    carry(file: number, x: number, y: number) {
      view.rayAt(0, 0, ray);
      const at: Vec3 = [x, y, WINDOW.z + LIFT];
      const toward = [0, 1, 2].map((k) => at[k]! - ray.origin[k]!) as Vec3;
      const far = Math.hypot(...toward);
      if (hand.file !== file) {
        desk.lift(file, [x, y - 0.7, WINDOW.z + LIFT]);
        take(file, false, far);
      }
      depth = far;
      toDepth = far;
      hand.start = d.vec3f(...ray.origin);
      hand.along = d.vec3f(toward[0] / far, toward[1] / far, toward[2] / far);
    },
    /** Lets go of what the show carried. */
    let(file: number) {
      if (hand.file !== file) return;
      hand.file = -1;
      stroke = undefined;
      desk.fall(file, [0, 0, 0], [0, 0]);
      on.drop(file);
    },
    release,
    /** Writes the hold and the gust for this frame, and returns the gust's speed. */
    update(dt: number, air: d.Infer<typeof Air>) {
      now += dt;
      const { coward } = desk;
      if (desk.files[COWARD]!.place === 'window' && coward.x > BRINK) {
        desk.fall(COWARD, [2.6, 1.2, 0.6], [0.4, -1.4]);
        coward.goal = 0;
        coward.fear = 1;
      }
      if (stroked && dt > 0) {
        for (const k of [0, 1, 2] as const) {
          gust[k] = gust[k]! + (((stroked[k] - last[k]) / dt) * push - gust[k]!) * 0.5;
        }
        const speed = Math.hypot(gust.x, gust.y, gust.z);
        if (speed > GUST.most)
          for (const k of [0, 1, 2] as const) gust[k] = (gust[k]! * GUST.most) / speed;
        last = stroked;
        stroked = undefined;
      }
      depth += (toDepth - depth) * (1 - Math.exp(-dt * 12));
      const calm = Math.exp(-dt * GUST.settle);
      for (const k of [0, 1, 2] as const) gust[k] = gust[k]! * calm;
      air.start = d.vec3f(...ray.origin);
      air.along = d.vec3f(...ray.direction);
      air.gust = d.vec3f(gust);
      air.reach = GUST.reach;
      hand.depth = depth;
      fleet.hand.write(hand);
      return Math.hypot(gust.x, gust.y, gust.z);
    },
  };
}

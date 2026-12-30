// The view of the note: a camera that fits it, comes closer and tilts it

import { cameras, type SizeSource } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { mat4, vec3 } from 'wgpu-matrix';
import { layoutFor, type Placed } from './layout.ts';

const FOV = 0.46;
/** Desk shown round the note, as a multiple of its size. */
const ROOM = 1.075;
const NEAREST = 9;

export function createStage(root: TgpuRoot, size: SizeSource) {
  const camera = cameras.custom(root);
  /** What the view heads for: the point of the note in its middle, the zoom and the note's tilt. */
  const goal = { x: 0, y: 0, zoom: 1, tiltX: 0, tiltY: 0 };
  const now = { ...goal };
  let layout: Placed = layoutFor(size.width / size.height);
  const fitted = { width: 0, height: 0 };
  /** Seconds since something hit the paper. */
  let struck = Infinity;
  const turn = mat4.identity();
  const ray = { origin: vec3.create(), direction: vec3.create() };

  const aspectOf = () => size.width / Math.max(size.height, 1);
  /** Half the height the view shows of the note's plane, with all of the note in it. */
  const farthest = () => Math.max(layout.half.y, layout.half.x / aspectOf()) * ROOM;

  return {
    camera,
    goal,
    get layout() {
      return layout;
    },
    /** The note's axes in the world. */
    axes: { right: d.vec3f(1, 0, 0), up: d.vec3f(0, 1, 0), out: d.vec3f(0, 0, 1) },
    /** Angle a pixel spans, in radians. */
    get pixel() {
      return (2 * Math.tan(FOV / 2)) / size.height;
    },

    /** Pixels to a unit of the note when all of it is in view. */
    get unit() {
      return size.height / (2 * farthest());
    },

    /** Lays the note out again after a resize. Returns whether it did. */
    fit() {
      const { width, height } = size;
      if (width === fitted.width && height === fitted.height) return false;
      Object.assign(fitted, { width, height });
      layout = layoutFor(aspectOf());
      return true;
    },

    /** Zooms by `by` toward a point of the note, keeping to it. */
    zoom(by: number, at: readonly [number, number]) {
      const zoom = Math.min(Math.max(goal.zoom / by, 1), NEAREST);
      const kept = goal.zoom / zoom;
      const { half } = layout;
      const [spanX, spanY] = [half.x * (1 - 1 / zoom), half.y * (1 - 1 / zoom)];
      goal.x = Math.min(Math.max(at[0] + (goal.x - at[0]) * kept, -spanX), spanX);
      goal.y = Math.min(Math.max(at[1] + (goal.y - at[1]) * kept, -spanY), spanY);
      goal.zoom = zoom;
    },

    /** Shakes the paper after `delay` seconds, as a stamp does. */
    strike(delay: number) {
      struck = -delay;
    },

    update(dt: number, rate = 6) {
      struck += dt;
      const shake = struck > 0 && struck < 1 ? Math.exp(-struck * 9) * Math.sin(struck * 34) : 0;
      const ease = 1 - Math.exp(-rate * dt);
      for (const key of ['x', 'y', 'tiltX', 'tiltY'] as const) {
        now[key] += (goal[key] - now[key]) * ease;
      }
      now.zoom *= (goal.zoom / now.zoom) ** ease;
      const aspect = aspectOf();
      const spread = Math.tan(FOV / 2);
      const far = farthest() / spread;
      const eye = [now.x, now.y, far / now.zoom];
      mat4.identity(turn);
      mat4.rotateX(turn, -now.tiltY + shake * 0.045, turn);
      mat4.rotateY(turn, now.tiltX - shake * 0.05, turn);
      this.axes.right = d.vec3f(turn[0]!, turn[1]!, turn[2]!);
      this.axes.up = d.vec3f(turn[4]!, turn[5]!, turn[6]!);
      this.axes.out = d.vec3f(turn[8]!, turn[9]!, turn[10]!);
      const view = mat4.multiply(mat4.lookAt(eye, [now.x, now.y, 0], [0, 1, 0]), turn);
      camera.write(view, mat4.perspective(FOV, aspect, 0.05, 40));
    },

    /** The point of the note under a point of the surface. */
    noteAt(x: number, y: number): [number, number] {
      camera.rayAt(x, y, ray);
      const { origin, direction } = ray;
      const t = -origin[2]! / direction[2]!;
      return [origin[0]! + direction[0]! * t, origin[1]! + direction[1]! * t];
    },
  };
}

export type Stage = ReturnType<typeof createStage>;

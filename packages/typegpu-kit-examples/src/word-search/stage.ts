// The view of the page: a camera leaning over it, far enough to show what the layout needs

import { cameras, type SizeSource } from '@typegpu/kit';
import type { TgpuRoot } from 'typegpu';
import { mat4, vec3 } from 'wgpu-matrix';

const FOV = 0.27;
/** Radians the view leans back from looking straight down. */
export const LEAN = 0.32;
/** The page's axes across and up the view, and toward the eye. */
export const UP = [0, Math.cos(LEAN), Math.sin(LEAN)] as const;
export const TOWARD = [0, -Math.sin(LEAN), Math.cos(LEAN)] as const;

export function createStage(root: TgpuRoot, size: SizeSource) {
  const camera = cameras.custom(root);
  const ray = { origin: vec3.create(), direction: vec3.create() };
  /** Where the eye drifts to, in units, how much nearer it comes, and what it looks at. */
  const goal = { x: 0, y: 0, near: 0, atX: 0, atY: 0 };
  const now = { ...goal };
  let far = 20;
  let middle = 0;
  let shake = 0;
  let clock = 0;

  const aspectOf = () => size.width / Math.max(size.height, 1);

  /** The view from `distance` away, looking at `y` up the page. */
  const viewFrom = (distance: number, y: number, drift: typeof now) =>
    mat4.lookAt(
      [drift.x + drift.atX, y + drift.atY + TOWARD[1] * distance + drift.y, TOWARD[2] * distance],
      [drift.atX, y + drift.atY, 0],
      [0, 1, 0],
    );
  const lens = () => mat4.perspective(FOV, aspectOf(), 1, 160);
  const still = { x: 0, y: 0, near: 0, atX: 0, atY: 0 };

  return {
    camera,
    goal,

    /** Stands back until a page this large fills the view. */
    fit([halfX, halfY]: readonly [number, number]) {
      const through = lens();
      const point = vec3.create();
      let [near, distant] = [2, 140];
      for (let i = 0; i < 24; i++) {
        far = (near + distant) / 2;
        // Look where the page's near and far edges are as far from the view's
        let [low, high] = [-halfY, halfY];
        let whole = mat4.identity();
        for (let k = 0; k < 12; k++) {
          middle = (low + high) / 2;
          whole = mat4.multiply(through, viewFrom(far, middle, still));
          const top = vec3.transformMat4([0, halfY, 0], whole, point)[1]!;
          const bottom = -vec3.transformMat4([0, -halfY, 0], whole, point)[1]!;
          if (top > bottom) low = middle;
          else high = middle;
        }
        const [x, y] = vec3.transformMat4([halfX, -halfY, 0], whole, point);
        if (y! < -1 || x! > 1) near = far;
        else distant = far;
      }
      camera.write(viewFrom(far, middle, now), through);
    },

    /** Takes the view the goal asks for at once. */
    cut() {
      Object.assign(now, goal);
    },

    /** Knocks the table. */
    knock(by: number) {
      shake = Math.max(shake, by);
    },

    update(dt: number) {
      clock += dt;
      shake *= Math.exp(-dt * 6);
      const ease = 1 - Math.exp(-dt * 3.2);
      for (const key of ['x', 'y', 'near', 'atX', 'atY'] as const) {
        now[key] += (goal[key] - now[key]) * ease;
      }
      const jolt = Math.sin(clock * 47) * shake * 0.09;
      const drift = {
        ...now,
        x: now.x + Math.sin(clock * 0.37) * 0.25,
        y: now.y + Math.sin(clock * 0.29) * 0.18,
      };
      camera.write(viewFrom(far * (1 - now.near), middle + jolt, drift), lens());
    },

    /** The point of the flat page under a point of the surface. */
    pageAt(x: number, y: number): [number, number] {
      camera.rayAt(x, y, ray);
      const { origin, direction } = ray;
      const t = -origin[2]! / direction[2]!;
      return [origin[0]! + direction[0]! * t, origin[1]! + direction[1]! * t];
    },
  };
}

export type Stage = ReturnType<typeof createStage>;

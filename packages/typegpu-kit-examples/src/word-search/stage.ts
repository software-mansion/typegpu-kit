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
  const place = (distance: number, y: number, drift: typeof now) => {
    const eye = [
      drift.x + drift.atX,
      y + drift.atY + TOWARD[1] * distance + drift.y,
      TOWARD[2] * distance,
    ];
    const view = mat4.lookAt(eye, [drift.atX, y + drift.atY, 0], [0, 1, 0]);
    camera.write(view, mat4.perspective(FOV, aspectOf(), 1, 160));
  };
  const point = vec3.create();
  const still = { x: 0, y: 0, near: 0, atX: 0, atY: 0 };

  return {
    camera,
    goal,

    /** Stands back until a page this large fills the view. */
    fit([halfX, halfY]: readonly [number, number]) {
      let [near, distant] = [2, 140];
      for (let i = 0; i < 24; i++) {
        far = (near + distant) / 2;
        // Look where the page's near and far edges are as far from the view's
        let [low, high] = [-halfY, halfY];
        let edge = 0;
        for (let k = 0; k < 12; k++) {
          middle = (low + high) / 2;
          place(far, middle, still);
          camera.projectAt([0, halfY, 0], point);
          const top = point[1]!;
          camera.projectAt([0, -halfY, 0], point);
          const bottom = 1 - point[1]!;
          edge = Math.min(top, bottom);
          if (top > bottom) low = middle - (high - low) / 2;
          if (top > bottom) high = middle;
          else low = middle;
        }
        camera.projectAt([halfX, -halfY, 0], point);
        if (edge < 0 || point[0]! > 1) near = far;
        else distant = far;
      }
      place(far, middle, now);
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
      place(far * (1 - now.near), middle + jolt, {
        ...now,
        x: now.x + Math.sin(clock * 0.37) * 0.25,
        y: now.y + Math.sin(clock * 0.29) * 0.18,
      });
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

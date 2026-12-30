// The camera leans in to a finger that draws over the board, about the point under the finger, so
// that the keys it touches stay where it touches them

import { cameras } from '@typegpu/kit';

/** How much of its distance the camera gives up, and seconds it takes to and from there. */
const CLOSER = 0.42;
const SECONDS = { closer: 0.8, back: 1.6 };
/** The height of the caps that the finger meets, about. */
const LEVEL = 1.6;

type V3 = [number, number, number];

/** Where a camera stands before anyone touches the board. */
export interface Stand {
  readonly yaw: number;
  readonly pitch: number;
  readonly distance: number;
  readonly target: Readonly<V3>;
}

export function createGaze(view: cameras.OrbitCamera) {
  const ray: { origin: V3; direction: V3 } = { origin: [0, 0, 0], direction: [0, -1, 0] };
  const met: V3 = [0, 0, 0];
  const focus = { x: 0, z: 0 };
  let held = 0;

  return {
    /** Puts the camera at `stand`, or as near to `finger` as `room`, from 0 to 1, lets it. */
    follow(stand: Stand, finger: readonly [number, number] | undefined, room: number, dt: number) {
      Object.assign(view.goal, stand);
      view.jump();
      if (finger) {
        view.rayAt(finger[0], finger[1], ray);
        if (cameras.hitHeight(ray, LEVEL, met) !== undefined) {
          const quick = held > 0 ? 1 - Math.exp(-dt * 14) : 1;
          focus.x += (met[0] - focus.x) * quick;
          focus.z += (met[2] - focus.z) * quick;
        }
      }
      held += finger ? dt / SECONDS.closer : -dt / SECONDS.back;
      held = Math.min(1, Math.max(0, held));
      const lean = held * held * (3 - 2 * held) * room;
      if (lean <= 0) return;
      const near = 1 - CLOSER * lean;
      const [x, y, z] = stand.target;
      view.goal.distance = stand.distance * near;
      met[0] = focus.x + (x - focus.x) * near;
      met[1] = y;
      met[2] = focus.z + (z - focus.z) * near;
      view.goal.target = met;
      view.jump();
    },
  };
}

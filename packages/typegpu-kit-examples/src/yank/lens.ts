// The lens: it follows the coin once the yank is over, and lets the rest of the phone go soft

import { cameras, clock, dof, type Frame } from '@typegpu/kit';
import { std, type d, type TgpuRoot } from 'typegpu';
import type { V3 } from './stage.ts';

/** The opening, in metres, for the whole phone and for the coin. */
const OPEN = { wide: 0.006, near: 0.018 };
/** Metres behind the focus over which the blur ends, as the letters lie on the backdrop. */
const BACK = [1, 1.45] as const;

export interface LensOptions {
  readonly view: ReturnType<typeof cameras.orbit>;
  readonly source: dof.Lens['source'];
  readonly depth: dof.Lens['depth'];
}

export function createLens(root: TgpuRoot, { view, source, depth }: LensOptions) {
  const blur = dof.create(root, {
    camera: view,
    source,
    depth,
    radius: (distance) => {
      'use gpu';
      const focus = dof.focus();
      return dof.thinLens(distance, focus) * std.smoothstep(BACK[1], BACK[0], distance - focus);
    },
    settings: { focus: view.goal.distance, aperture: OPEN.wide, limit: 0.012 },
  });
  let aperture = OPEN.wide;
  let focus = view.goal.distance;
  const coin: V3 = [0, 0, 0];
  const eye: V3 = [0, 0, 0];

  return {
    blur,
    /** Records the blur, pulling the focus to `at` by `dt` seconds if it is `near`. */
    record(frame: Frame, at: d.v3f | undefined, near: boolean, dt: number) {
      if (at) {
        coin[0] = at.x;
        coin[1] = at.y;
        coin[2] = at.z;
      }
      const { target, distance } = view.pose;
      cameras.eyeOf(view.pose, eye);
      // How far the coin lies along the way the camera looks
      let along = 0;
      for (let i = 0; i < 3; i++) along += (coin[i]! - eye[i]!) * (target[i]! - eye[i]!);
      const wanted = near ? along / distance : distance;
      const share = clock.ease(dt, 4);
      focus += (wanted - focus) * share;
      aperture += ((near ? OPEN.near : OPEN.wide) - aperture) * clock.ease(dt, near ? 1.6 : 5);
      blur.settings.patch({ focus, aperture });
      blur.record(frame);
    },
  };
}

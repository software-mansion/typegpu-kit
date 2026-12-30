// The camera's two shots and the fall between them: the record from straight above, as an album
// cover, and the country from behind the needle

import { cameras, type Surface } from '@typegpu/kit';
import type { TgpuRoot } from 'typegpu';

/** Seconds the camera takes from one shot to the other. */
const FALL = 2.3;
/** Seconds of each part of the show when nobody touches it. */
const SHOW = { first: 0.55, country: 10, record: 2.4, scratch: 5.2 };
/** Seconds after the last touch until the show goes on. */
const PATIENCE = 12;
const SQUARE = 1.15;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smoother = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
const clamp = (t: number) => Math.min(1, Math.max(0, t));

/** Where the album cover sits on the desk for a picture of this shape. */
export function layout(aspect: number) {
  if (aspect > SQUARE) {
    const height = 2.34;
    const width = height * aspect;
    // The record bleeds off the right of the cover, the title fills what is left of it
    const right = 1.14;
    const room = width - right - 1;
    const em = Math.min(room * 0.86, 1.72) / 4.05;
    return {
      height,
      x: right - width / 2,
      z: 0,
      em,
      left: right - width + room * 0.075,
      top: -height / 2 + room * 0.085,
    };
  }
  const width = Math.max(2.16, 4.05 * aspect);
  const height = width / aspect;
  const em = (width * 0.9) / 4.05;
  const block = em * 2.95;
  const top = -1.04 - block;
  return { height, x: 0, z: (top + 1.05) / 2, em, left: -width * 0.45, top };
}

export type Shot = 'auto' | 'record' | 'country';

export function createShots(root: TgpuRoot, surface: Surface) {
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: 5,
    pitchRange: [0.02, Math.PI / 2],
    distanceRange: [0.05, 40],
    near: 0.02,
    far: 120,
  });
  /** Share of the fall, before easing, and where it heads. */
  let fallen = 0;
  let goal = 0;
  let clock = SHOW.record - SHOW.first;
  let idle = Infinity;
  /** The needle's distance from the spindle, followed slowly. */
  let reach: number | undefined;

  return {
    view,
    get country() {
      return smoother(fallen);
    },
    /** Someone touched it: the show waits. */
    touch() {
      idle = 0;
    },
    flip() {
      goal = goal > 0.5 ? 0 : 1;
      clock = 0;
    },
    fly(by: number) {
      fallen = clamp(fallen - Math.log(by) * 0.55);
      goal = fallen;
    },

    /** Moves the camera, and returns true when the show wants a scratch. */
    update(dt: number, shot: Shot, needle: readonly [number, number, number]) {
      idle += dt;
      let scratch = false;
      if (shot !== 'auto') goal = shot === 'country' ? 1 : 0;
      else if (idle > PATIENCE) {
        const before = clock;
        clock += dt;
        if (goal === 1) scratch = before < SHOW.scratch && clock >= SHOW.scratch;
        if (goal !== 1 && clock > SHOW.record) {
          goal = 1;
          clock = 0;
        } else if (goal === 1 && clock > SHOW.country) {
          goal = 0;
          clock = 0;
        }
      }
      const step = dt / FALL;
      fallen = goal > fallen ? Math.min(goal, fallen + step) : Math.max(goal, fallen - step);

      const aspect = surface.width / surface.height;
      const cover = layout(aspect);
      const q = smoother(fallen);
      const r = Math.hypot(needle[0], needle[2]);
      reach = reach === undefined ? r : reach + (r - reach) * Math.min(1, dt * 2);
      // Narrow pictures stand further out, where the needle comes before the sun
      const narrow = clamp((1.5 - aspect) / 0.9);
      const at = view.goal;
      const lens = mix(0.5, mix(0.8, 1.05, narrow), q);
      const flat = cover.height / 2 / Math.tan(0.25);
      at.fov = lens;
      at.distance = Math.exp(mix(Math.log(flat), Math.log(mix(0.46, 0.5, narrow)), q));
      at.pitch = mix(Math.PI / 2, 0.2, q ** 0.8);
      at.yaw = mix(0, mix(0.68, 0.78, narrow), q);
      at.target[0] = mix(cover.x, reach * 0.98 - mix(0.17, 0.05, narrow), q ** 0.7);
      at.target[1] = mix(0, 0.075, q);
      at.target[2] = mix(cover.z, reach * 0.2 + 0.06, q ** 0.7);
      view.jump();
      return scratch;
    },
  };
}

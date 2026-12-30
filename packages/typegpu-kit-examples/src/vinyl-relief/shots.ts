// The camera's two shots and the fall between them: the record from straight above, as an album
// cover, and the country from behind the needle

import { cameras, type Surface } from '@typegpu/kit';
import type { TgpuRoot } from 'typegpu';

/** Seconds the camera takes from one shot to the other. */
export const FALL = 1.25;
/** Seconds of each part of the show when nobody touches it. */
const SHOW = { first: 0.8, country: 10, record: 2.4, scratch: 5.2 };
/** Seconds after the last touch until the show goes on. */
const PATIENCE = 12;
/** A scratch takes the camera this share of the way to the needle, and down by this angle. */
const SCRATCH = { near: 0.26, low: 0.07 };
const SQUARE = 1.15;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smoother = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
const clamp = (t: number) => Math.min(1, Math.max(0, t));

/** The title's widest line and its height with the line under it, in em. */
const TITLE = { width: 4.05, height: 3.2 };

/** Where things lie on the desk in the album cover, for a picture of this shape. */
function layout(aspect: number) {
  if (aspect > SQUARE) {
    const height = 2.34;
    const width = height * aspect;
    // The title and the strip fill what the record leaves
    const right = 1.18;
    const room = width - right - 1;
    const left = right - width + room * 0.075;
    const em = Math.min(room * 0.86, 1.9) / TITLE.width;
    const wide = em * (TITLE.width - 0.1);
    return {
      height,
      x: right - width / 2,
      z: 0,
      title: { left, top: -height / 2 + room * 0.085, em },
      strip: { left, bottom: height / 2 - 0.05 - wide * 0.09, width: wide, tall: wide * 0.24 },
    };
  }
  const need = { width: 2.16, height: 4.5 };
  const width = Math.max(need.width, need.height * aspect);
  const height = width / aspect;
  const em = Math.min(0.48, (height - 2.9) / TITLE.height);
  const wide = 1.95;
  const top = -1.06 - TITLE.height * em;
  const bottom = 1.06 + wide * 0.26;
  return {
    height,
    x: 0,
    z: (top + bottom + wide * 0.09) / 2,
    title: { left: -wide / 2, top, em },
    strip: { left: -wide / 2, bottom, width: wide, tall: wide * 0.17 },
  };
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
  let aspect = 1;
  let cover = layout(aspect);

  return {
    view,
    get country() {
      return smoother(fallen);
    },
    /** Where things lie in the album cover, in a picture of this shape. */
    fit(shape: number) {
      aspect = shape;
      cover = layout(shape);
      return cover;
    },
    /** Someone touched it: the show waits. */
    touch() {
      idle = 0;
    },
    /** Runs the show from its start, from above, until `fall` or its own time. */
    replay() {
      goal = 0;
      clock = 0;
      idle = Infinity;
    },
    fall() {
      goal = 1;
      clock = 0;
    },
    flip() {
      goal = goal > 0.5 ? 0 : 1;
      clock = 0;
    },
    fly(by: number) {
      fallen = clamp(fallen - Math.log(Math.max(by, 0.01)) * 0.55);
      goal = fallen;
    },

    /** Moves the camera, shaken by beats and scratches, and returns true when the show wants one. */
    update(
      dt: number,
      shot: Shot,
      needle: readonly [number, number, number],
      shaken: { readonly kick: number; readonly lean: number; readonly strain: number },
    ) {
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

      const q = smoother(fallen);
      const r = Math.hypot(needle[0], needle[2]);
      reach = reach === undefined ? r : reach + (r - reach) * Math.min(1, dt * 2);
      // Narrow pictures stand further out, where the needle comes before the sun
      const narrow = clamp((1.5 - aspect) / 0.9);
      const at = view.goal;
      const lens = mix(0.5, mix(0.84, 1.06, narrow), q);
      const flat = cover.height / 2 / Math.tan(0.25);
      at.fov = lens;
      at.distance = Math.exp(mix(Math.log(flat), Math.log(mix(0.47, 0.56, narrow)), q));
      at.pitch = mix(Math.PI / 2, mix(0.3, 0.16, narrow), q ** 0.8);
      at.yaw = mix(0, mix(0.74, 0.86, narrow), q);
      at.target[0] = mix(cover.x, reach * 0.98 - mix(0.19, 0.1, narrow), q ** 0.7);
      // Halfway down a wide picture leans to the arm, so the traveller is in it all the way
      at.target[0] += 0.34 * Math.sin(Math.PI * q) * (1 - narrow);
      at.target[1] = mix(0, mix(0.075, 0.108, narrow), q);
      at.target[2] = mix(cover.z, reach * 0.2 + mix(0.06, 0.01, narrow), q ** 0.7);
      // A beat nudges the view, a scratch pulls it in on the needle and down to the road
      const near = SCRATCH.near * shaken.strain * q;
      for (let n = 0; n < 3; n++)
        at.target[n] = mix(at.target[n]!, needle[n]! + (n === 1 ? 0.05 : 0), near);
      at.distance *= (1 - near) * (1 - 0.012 * shaken.kick * q);
      at.pitch -= SCRATCH.low * (1 - 1.8 * narrow) * shaken.strain * q;
      at.yaw += 0.05 * shaken.lean * q;
      view.jump();
      return scratch;
    },
  };
}

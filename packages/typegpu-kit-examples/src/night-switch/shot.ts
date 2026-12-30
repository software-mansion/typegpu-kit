// The camera's shot: framed for wide and upright pictures, drifting, closing in on the moon by
// night so its dots split, and always leaving room for the hand of whoever turns it

import { cameras, clock, type Scope, type Surface } from '@typegpu/kit';
import { SHOW } from './mechanism.ts';
import { CENTRE, TRAVEL } from './switchgear.ts';

/** The view as it rests: `wide` and `tall` world units fit into it at the switch. */
const LANDSCAPE = { fov: 0.66, pitch: 0.34, height: 5.1, wide: 35 };
/** The same on an upright phone, which looks down a longer avenue. */
const PORTRAIT = { fov: 0.95, pitch: 0.44, height: 1.5, wide: 27 };
const TALL = 26.6;
/** The slow drift that shows the dots stuck to the walls: radians to each side, once a show. */
const DRIFT = { yaw: 0.17, pace: (Math.PI * 2) / SHOW.loop };
/** The close-up: its share of the distance, where it looks, and when it comes and goes. */
const CLOSE = { distance: 0.5, x: TRAVEL * 0.62, y: CENTRE - 1.2, from: 1.9, to: 3.7, back: 1.3 };
/** How much nearer a clunk throws the view, and how fast it recovers, a second. */
const PUNCH = { depth: 0.09, recovery: 6 };
/** Seconds after someone last turned the view until it starts home, and how fast, a second. */
const HOMING = { after: 5, rate: 0.9 };

const smooth = (t: number) => {
  const x = Math.min(1, Math.max(0, t));
  return x * x * (3 - 2 * x);
};

export function createShot(root: Scope, surface: Surface) {
  const fitted = () => {
    const aspect = surface.width / surface.height;
    const upright = Math.min(1, Math.max(0, (1.3 - aspect) / 0.8));
    const mix = (key: keyof typeof LANDSCAPE) =>
      LANDSCAPE[key] + (PORTRAIT[key] - LANDSCAPE[key]) * upright;
    const fov = mix('fov');
    const half = Math.tan(fov / 2) * 2;
    const distance = Math.max(TALL / half, mix('wide') / (half * aspect));
    return { fov, distance, pitch: mix('pitch'), height: mix('height') };
  };
  const rest = fitted();
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, rest.height, 0],
    distance: rest.distance,
    pitch: rest.pitch,
    pitchRange: [0.04, 0.95],
    distanceRange: [9, 150],
    fov: rest.fov,
    near: 1,
    far: 700,
  });

  /** What someone has turned the view by, on top of the shot: distance as a power of e. */
  const turned = { yaw: 0, pitch: 0, distance: 0 };
  const written = { yaw: 0, pitch: rest.pitch, distance: rest.distance };
  let quiet = Infinity;
  let close = 0;
  let punch = 0;

  return {
    view,
    /** The clunk is felt in the camera. */
    kick(strength: number) {
      punch = strength;
    },
    /** Moves the view on. `show` holds the seconds into the unattended show, while it runs. */
    update(dt: number, time: number, show: number | undefined) {
      const { goal } = view;
      const by = {
        yaw: goal.yaw - written.yaw,
        pitch: goal.pitch - written.pitch,
        distance: Math.log(goal.distance / written.distance),
      };
      quiet += dt;
      if (Math.abs(by.yaw) + Math.abs(by.pitch) + Math.abs(by.distance) > 1e-6) quiet = 0;
      const home = quiet > HOMING.after ? Math.exp(-dt * HOMING.rate) : 1;
      for (const key of ['yaw', 'pitch', 'distance'] as const) {
        turned[key] = (turned[key] + by[key]) * home;
      }

      const near =
        show === undefined
          ? 0
          : smooth((show - CLOSE.from) / (CLOSE.to - CLOSE.from)) *
            (1 - smooth((show - SHOW.back) / CLOSE.back));
      close += (near - close) * clock.ease(dt, 6);
      punch *= Math.exp(-dt * PUNCH.recovery);

      const shot = fitted();
      const yaw = Math.sin(time * DRIFT.pace) * DRIFT.yaw;
      const distance =
        shot.distance * (1 + (CLOSE.distance - 1) * close) * (1 - PUNCH.depth * punch);
      goal.yaw = yaw + turned.yaw;
      goal.pitch = Math.min(0.95, Math.max(0.04, shot.pitch * (1 - 0.35 * close) + turned.pitch));
      goal.distance = Math.min(150, Math.max(9, distance * Math.exp(turned.distance)));
      goal.fov = shot.fov;
      goal.target[0] = CLOSE.x * close;
      goal.target[1] = shot.height + (CLOSE.y - shot.height) * close;
      Object.assign(written, { yaw: goal.yaw, pitch: goal.pitch, distance: goal.distance });
      view.update(dt);
    },
  };
}

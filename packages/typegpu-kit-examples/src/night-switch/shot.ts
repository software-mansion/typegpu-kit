// The camera's shot: framed for wide and upright pictures, drifting, closing in on the moon by
// night so its dots split, and always leaving room for the hand of whoever turns it

import { cameras, clock, type Scope, type Surface } from '@typegpu/kit';
import { SHOW } from './mechanism.ts';
import { CENTRE, TRAVEL } from './switchgear.ts';

/** The view as it rests. `wide` and `TALL` world units fit into it at the switch. */
const LANDSCAPE = { fov: 0.66, pitch: 0.34, height: 5.1, wide: 35 };
/** The same on an upright phone, which looks down a longer avenue. */
const PORTRAIT = { fov: 0.95, pitch: 0.44, height: 1.2, wide: 29 };
const TALL = 26.6;
/** The slow drift that shows the dots stuck to the walls: radians to each side, once a show. */
const DRIFT = { yaw: 0.17, pace: (Math.PI * 2) / SHOW.loop };
/** The close-up: its share of the distance, where it looks, and when it comes and goes. */
const CLOSE = { distance: 0.4, x: TRAVEL * 0.8, y: CENTRE + 0.4, from: 4.3, to: 5.9, back: 6.7 };
/** The close-up on an upright phone, which aims over the ball to leave the stars their sky. */
const CLOSE_UPRIGHT = { distance: 0.34, x: TRAVEL, y: CENTRE + 3.6 };
/** How much nearer a clunk throws the view, and how fast it recovers, a second. */
const PUNCH = { depth: 0.09, recovery: 6 };
/** Seconds after someone last turned the view until it starts home, and how fast, a second. */
const HOMING = { after: 5, rate: 0.9 };

/** How low, high, near and far the view goes. */
const PITCH = [0.04, 0.95] as const;
const DISTANCE = [13, 150] as const;

const clamp = (value: number, [least, most]: readonly [number, number]) =>
  Math.min(most, Math.max(least, value));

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
    /** Height of the picture for each unit of distance. */
    const spread = Math.tan(fov / 2) * 2;
    const distance = Math.max(TALL / spread, mix('wide') / (spread * aspect));
    return { fov, distance, pitch: mix('pitch'), height: mix('height'), upright };
  };
  const rest = fitted();
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, rest.height, 0],
    distance: rest.distance,
    pitch: rest.pitch,
    pitchRange: PITCH,
    distanceRange: DISTANCE,
    fov: rest.fov,
    near: 1,
    far: 700,
  });

  /** What someone has turned the view by, on top of the shot: distance as a power of e. */
  const turned = { yaw: 0, pitch: 0, distance: 0 };
  const written = { yaw: 0, pitch: rest.pitch, distance: rest.distance };
  let quiet = Infinity;
  let close = 0;
  /** Whether the show has run up to its close-up, rather than gone on from after it. */
  let due = false;
  let punch = 0;
  let phase = 0;

  return {
    view,
    /** How upright the picture is, 0 to 1. */
    get upright() {
      return fitted().upright;
    },
    /** The clunk is felt in the camera, as hard as `strength`, 0 to 1. */
    kick(strength: number) {
      punch = Math.max(punch, strength);
    },
    /**
     * Moves the view on. `show` holds the seconds into the unattended show, while it runs, and
     * `still` keeps the shot where it is, under a hand that rolls the ball.
     */
    update(dt: number, show: number | undefined, still: boolean) {
      const { goal } = view;
      const by = {
        yaw: goal.yaw - written.yaw,
        pitch: goal.pitch - written.pitch,
        distance: Math.log(goal.distance / written.distance),
      };
      quiet += dt;
      if (Math.abs(by.yaw) + Math.abs(by.pitch) + Math.abs(by.distance) > 1e-6) quiet = 0;
      const home = quiet > HOMING.after ? Math.exp(-dt * HOMING.rate) : 1;
      // Home is straight ahead by the shorter way, after however many turns
      const ahead = Math.round(turned.yaw / (Math.PI * 2)) * Math.PI * 2;
      turned.yaw = ahead + (turned.yaw + by.yaw - ahead) * home;
      turned.pitch = (turned.pitch + by.pitch) * home;
      turned.distance = (turned.distance + by.distance) * home;

      if (show === undefined) due = false;
      else if (show < CLOSE.from) due = true;
      const near =
        show === undefined || !due
          ? 0
          : smooth((show - CLOSE.from) / (CLOSE.to - CLOSE.from)) *
            (1 - smooth((show - CLOSE.back) / (SHOW.day - CLOSE.back)));
      if (!still) {
        close += (near - close) * clock.ease(dt, 6);
        phase += dt * DRIFT.pace;
      }
      punch *= Math.exp(-dt * PUNCH.recovery);

      const shot = fitted();
      const closer = (key: keyof typeof CLOSE_UPRIGHT) =>
        CLOSE[key] + (CLOSE_UPRIGHT[key] - CLOSE[key]) * shot.upright;
      const pitch = shot.pitch * (1 - 0.35 * close);
      const distance =
        shot.distance * (1 + (closer('distance') - 1) * close) * (1 - PUNCH.depth * punch);
      goal.yaw = Math.sin(phase) * DRIFT.yaw * (1 - 0.55 * shot.upright) + turned.yaw;
      goal.pitch = clamp(pitch + turned.pitch, PITCH);
      goal.distance = clamp(distance * Math.exp(turned.distance), DISTANCE);
      // What the limits took is not owed back when the hand returns
      turned.pitch = goal.pitch - pitch;
      turned.distance = Math.log(goal.distance / distance);
      goal.fov = shot.fov;
      goal.target[0] = closer('x') * close;
      goal.target[1] = shot.height + (closer('y') - shot.height) * close;
      Object.assign(written, { yaw: goal.yaw, pitch: goal.pitch, distance: goal.distance });
      view.update(dt);
    },
  };
}

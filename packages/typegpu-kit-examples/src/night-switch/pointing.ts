// Hands on the switch: a tap flips it, a stroke on its track rolls the ball, others turn the view

import { cameras } from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import type { Audio } from './audio.ts';
import type { Mechanism } from './mechanism.ts';
import { BALL, CENTRE, RIDE, TRAVEL } from './switchgear.ts';

/** How far a pointer may slip, as a share of the picture, and still tap. */
const STILL = 0.004;
/** Pixels a stroke across the whole picture turns the view by, as `cameras.turn` counts them. */
const REACH = { x: 420, y: 300 };

interface Stroke {
  x: number;
  y: number;
  /** World units from the ball to the pointer that rolls it, unless the stroke turns the view. */
  readonly offset: number | undefined;
  moved: boolean;
}

interface Parts {
  readonly view: cameras.OrbitCamera;
  readonly mechanism: Mechanism;
  readonly audio: Pick<Audio, 'wake'>;
}

export function createPointing({ view, mechanism, audio }: Parts) {
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** Where on the ball's plane a pointer is, along the track and above its middle. */
  const onTrack = (x: number, y: number) => {
    view.rayAt(x, y, ray);
    const [ox, oy, oz] = ray.origin as [number, number, number];
    const [dx, dy, dz] = ray.direction as [number, number, number];
    const far = (RIDE + BALL * 0.5 - oz) / dz;
    return { along: ox + dx * far, above: oy + dy * far - CENTRE, ahead: far > 0 };
  };

  let stroke: Stroke | undefined;
  /** Where the ball headed when the pointer went down, for a tap that slipped and let go of it. */
  let heading: number | undefined;

  return {
    /** Whether a pointer is down. */
    get busy() {
      return stroke !== undefined;
    },
    /** Whether a pointer rolls the ball. */
    get rolling() {
      return stroke?.moved === true && stroke.offset !== undefined;
    },
    /** Flips the switch from the panel. */
    flip() {
      audio.wake();
      mechanism.flip(mechanism.heading);
    },
    press() {
      // Hosts may press before they end the tap's stroke, which must not let go of the ball again
      stroke = undefined;
      audio.wake();
      mechanism.flip(heading ?? mechanism.heading);
      heading = undefined;
    },
    drag(x: number, y: number, start: boolean) {
      if (start || !stroke) {
        audio.wake();
        heading = mechanism.heading;
        const { along, above, ahead } = onTrack(x, y);
        const aside = Math.hypot(Math.max(0, Math.abs(along) - TRAVEL), above);
        // Grabbed away from the ball, the track calls it to the pointer
        const offset = along - (mechanism.place * 2 - 1) * TRAVEL;
        const on = ahead && aside < BALL * 1.45;
        stroke = {
          x,
          y,
          offset: on ? Math.max(-BALL, Math.min(BALL, offset)) : undefined,
          moved: false,
        };
        return;
      }
      stroke.moved ||= Math.hypot(x - stroke.x, y - stroke.y) > STILL;
      if (!stroke.moved) return;
      if (stroke.offset !== undefined) {
        mechanism.hold(((onTrack(x, y).along - stroke.offset) / TRAVEL + 1) / 2);
        return;
      }
      cameras.turn(view.goal, (x - stroke.x) * REACH.x, (y - stroke.y) * REACH.y);
      stroke.x = x;
      stroke.y = y;
    },
    end() {
      audio.wake();
      if (stroke?.moved && stroke.offset !== undefined) mechanism.release();
      stroke = undefined;
    },
  } satisfies Pointing & { busy: boolean; rolling: boolean; flip(): void };
}

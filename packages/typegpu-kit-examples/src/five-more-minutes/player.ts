import { cameras } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { createAudio } from './audio.ts';
import { createGhost } from './ghost.ts';
import { HEM, PATCHES, WIDTH } from './layout.ts';
import type { createSense } from './sense.ts';
import type { Story } from './story.ts';

type Triple = [number, number, number];

interface Parts {
  readonly view: cameras.OrbitCamera;
  readonly story: Story;
  readonly audio: ReturnType<typeof createAudio>;
  readonly sense: ReturnType<typeof createSense>;
}

/** Seconds without a pointer until the touch dot comes back. */
const PATIENCE = 5;
/** Seconds after which a stroke that took no hold of the duvet has missed. */
const MISSES = 0.3;
/** Metres from a patch's middle that a tap still presses it. */
const NEAR = 0.4;
/** Metres up at which the ray's place on the bed is taken. */
const HIGH = 0.25;
/** Where the patches rest, until the duvet's first report. */
const REST = (['snooze', 'stop'] as const).map((name): Triple => [
  PATCHES[name].x - WIDTH / 2,
  0.3,
  HEM + PATCHES[name].y - 0.12,
]);

/** Whoever pulls the duvet: a pointer, or the touch dot while nobody plays. */
export function createPlayer({ view, story, audio, sense }: Parts) {
  const ghost = createGhost();
  let quiet = PATIENCE;
  /** Whether a real pointer is down, however still. */
  let down = false;
  /** Where on the bed the stroke began and is now, across and along. */
  const from = [0, 0];
  const to = [0, 0];
  const spot: Triple = [0, 0, 0];
  const eye: Triple = [0, 0, 0];

  const now = {
    ray: { origin: [0, 0, 0] as Triple, direction: [0, 0, -1] as Triple },
    /** Whether a finger is on the picture. */
    touches: false,
    /** Seconds since it took hold, or undefined while it holds nothing. */
    holding: undefined as number | undefined,
    /** Counts the strokes, and whether one starts this frame. */
    stroke: 0,
    starts: false,
    /** Metres it has pulled, or undefined while it holds nothing. */
    pull: undefined as number | undefined,
    /** Where it is on the picture, from the top left. */
    finger: d.vec2f(0.5),
  };

  /** Where the pointer has moved to before its stroke's first frame. */
  const later = { origin: [0, 0, 0] as Triple, direction: [0, 0, -1] as Triple };
  let moved = false;

  const point = (x: number, y: number) => {
    now.finger.x = x;
    now.finger.y = y;
    // Until the duvet is picked, the ray stays where the stroke began
    const ray = now.starts ? later : now.ray;
    view.rayAt(x, y, ray);
    moved = now.starts;
    if (cameras.hitHeight(ray, HIGH, spot) === undefined) return;
    to[0] = spot[0];
    to[1] = Math.min(4, spot[2]);
  };

  const grab = () => {
    from[0] = to[0];
    from[1] = to[1];
    now.holding = 0;
    now.stroke++;
    now.starts = true;
  };

  /** Metres between the pointer's ray and a point. */
  const missBy = (p: Triple) => {
    const { origin, direction } = now.ray;
    const off = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
    const deep = off[0] * direction[0] + off[1] * direction[1] + off[2] * direction[2];
    return Math.hypot(...off.map((o, k) => o - direction[k] * deep));
  };

  const show = (p: Triple) => {
    if (!view.projectAt(p, spot)) return;
    now.finger.x = spot[0];
    now.finger.y = spot[1];
  };

  /** Whether the duvet has reported that this stroke took hold of it. */
  const holdsFabric = () => sense.latest?.stroke === now.stroke;

  /** Lets the touch dot pull while nobody else does. */
  const haunt = (dt: number) => {
    ghost.update(dt, story.now.ringing > 0, story.now.torn);
    const { at, holds, starts, taps, presses } = ghost.now;
    now.touches = holds || presses;
    if (taps) {
      const stop = sense.latest?.stop;
      show(stop ? [stop.x, stop.y, stop.z] : REST[1]);
      story.tapStop();
    }
    if (!holds) {
      now.holding = undefined;
      return;
    }
    cameras.eyeOf(view.pose, eye);
    const length = Math.hypot(at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]);
    for (let k = 0; k < 3; k++) {
      now.ray.origin[k] = eye[k];
      now.ray.direction[k] = (at[k] - eye[k]) / length;
    }
    to[0] = at[0];
    to[1] = at[2];
    const held = sense.latest?.held;
    // Once the duvet flies, it takes the dot along
    show(story.now.exposed && held ? [held.x, held.y, held.z] : at);
    if (starts) grab();
    else if ((now.holding ?? 0) > MISSES && !story.now.exposed && !holdsFabric()) ghost.leave();
  };

  const pointing: Pointing = {
    drag(x, y, start) {
      quiet = 0;
      down = true;
      audio.wake();
      if (start) now.starts = false;
      point(x, y);
      if (start) {
        ghost.leave();
        grab();
      }
    },
    end() {
      down = false;
      now.holding = undefined;
    },
    press(x, y) {
      quiet = 0;
      audio.wake();
      now.starts = false;
      point(x, y);
      const seen = sense.latest;
      const [snooze, stop] = [seen?.snooze, seen?.stop].map((p, k) =>
        missBy(p ? [p.x, p.y, p.z] : REST[k]),
      );
      if (Math.min(snooze, stop) > NEAR) story.poke();
      else if (snooze < stop) story.tapSnooze();
      else story.tapStop();
    },
  };

  return {
    now,
    pointing,

    /** Lets the ray follow the pointer, once the duvet's picking is recorded. */
    picked() {
      now.starts = false;
      if (!moved) return;
      moved = false;
      now.ray.origin = [...later.origin];
      now.ray.direction = [...later.direction];
    },

    update(dt: number) {
      quiet = down ? 0 : quiet + dt;
      if (quiet >= PATIENCE) {
        haunt(dt);
      } else {
        if (ghost.now.holds) {
          ghost.leave();
          now.holding = undefined;
        }
        // The sleeper has torn the duvet away
        if (story.now.torn) now.holding = undefined;
        now.touches = now.holding !== undefined;
      }
      if (now.holding === undefined) {
        now.pull = undefined;
        return;
      }
      now.holding += dt;
      now.pull = holdsFabric() ? to[1] - from[1] + Math.abs(to[0] - from[0]) * 0.5 : undefined;
    },
  };
}

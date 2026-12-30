// The crank on the CPU: turned by strokes, by its own spring when let go, or by the idle show.
// Everything else follows its angle, one tooth at a time

import type { cameras } from '@typegpu/kit';
import { ARM, GRIP, HUB } from './device.ts';
import { clamp, mix, smooth } from './rig.ts';

const TAU = Math.PI * 2;
/** Radians per second that let the whole world out, and the speed of the idle show. */
const FULL = 6.4;
/** Seconds the crank rests after a stroke before its spring takes it back, and until the show. */
const REST = 0.4;
const WAIT = 3.2;
/** The spring's fastest unwinding in radians per second. */
const UNWIND = 15;
/** The ratchet's pawl: stiffness and damping of its settling on a tooth, per second. */
const PAWL = { stiff: 2600, damp: 46 };

/** The idle show in seconds. A hand winds, stops, lets go, watches it unwind and takes hold. */
const SHOW = { stop: 5, rest: 5.5, spring: 6, still: 7, wind: 7.8, race: 8.4, full: 9, end: 10 };
/** When the show's hand lets go and takes hold again. */
const HAND = { off: 5.55, on: 7.45 };
/** The turns the show comes out ahead by, so its last frame leads to its first. */
const AHEAD = 5;

/** The crank's angle through the show, 200 to the second. */
const winding = (() => {
  const steps = SHOW.end * 200;
  const h = 1 / 200;
  const forwards = (t: number) => {
    if (t < SHOW.rest) return FULL * (1 - smooth(SHOW.stop, SHOW.rest, t));
    return t < SHOW.wind ? 0 : mix(1.5, FULL, smooth(SHOW.race, SHOW.full, t));
  };
  const back = (t: number) =>
    t > SHOW.spring && t < SHOW.still
      ? Math.sin((Math.PI * (t - SHOW.spring)) / (SHOW.still - SHOW.spring))
      : 0;
  let wound = 0;
  let sprung = 0;
  const parts = Array.from({ length: steps + 1 }, (_, k) => {
    const part = [wound, sprung] as const;
    wound += forwards((k + 0.5) * h) * h;
    sprung += back((k + 0.5) * h) * h;
    return part;
  });
  const [ahead, behind] = parts[steps]!;
  // The spring takes back whatever the hand wound beyond the whole turns
  const taken = (ahead - AHEAD * TAU) / behind;
  return parts.map(([a, b]) => a - b * taken);
})();
const windingAt = (t: number) => {
  const at = Math.min(t * 200, winding.length - 1.001);
  const k = Math.floor(at);
  return mix(winding[k]!, winding[k + 1]!, at - k);
};

export type Crank = ReturnType<typeof createCrank>;

/** `onTooth` runs as the ratchet passes a tooth, with its number and the way it turned. */
export function createCrank(teeth: number, onTooth: (tooth: number, way: number) => void) {
  const pitch = TAU / teeth;
  let angle = 0;
  let shown = 0;
  let pace = 0;
  let tooth = 0;
  let energy = 0;
  let show: number = SHOW.still + 0.2;
  let held = false;
  /** Seconds since the last stroke ended, or since the start. */
  let since = Infinity;
  let pending = 0;
  let speed = 0;
  /** Whether the spring pulls, as it does once let go with someone out, until all are back. */
  let pulls = false;

  return {
    /** The angle the ratchet holds, springing from tooth to tooth. */
    get shown() {
      return shown;
    },
    /** How fast it turns, in radians per second. */
    get speed() {
      return speed;
    },
    /** How far the world wants out, from 0 to 1. */
    get out() {
      return smooth(0.22, 0.7, energy);
    },
    /** Whether the spring is taking everything back. */
    get unwinding() {
      return !held && speed < -1 && (since < Infinity || show < SHOW.still);
    },
    /** Whether a hand is on it: the pointer's, or the show's. */
    get handled() {
      return held || (since === Infinity && (show < HAND.off || show > HAND.on));
    },
    /** Seconds until the show starts over, or `Infinity` while it is not playing. */
    get remaining() {
      return since === Infinity ? SHOW.end - show : Infinity;
    },

    hold() {
      held = true;
      pulls = false;
      since = 0;
    },
    /** Turns it by a stroke. */
    turn(by: number) {
      pending += clamp(by, -1.2, 1.2);
    },
    release() {
      held = false;
      since = 0;
    },
    /** Gives it a flick of a few teeth, for a tap. */
    flick(by: number) {
      since = 0;
      speed = Math.sign(by) * Math.max(Math.abs(speed), FULL * 1.1);
    },

    update(dt: number, gearing: number) {
      if (dt <= 0) return;
      // What the pointer turned since the last frame counts even if it has let go
      const by = pending * gearing;
      pending = 0;
      angle += by;
      if (held) {
        speed += (by / dt - speed) * (1 - Math.exp(-dt * 12));
      } else if (since < WAIT) {
        since += dt;
        // Coasts to a stop, rests a beat, then the spring lets go for as long as anyone is out
        pulls = pulls ? energy > 0.04 : since > REST && this.out > 0.02;
        const wanted = pulls ? -UNWIND * smooth(0, 0.25, since - REST) : 0;
        speed += (wanted - speed) * (1 - Math.exp(-dt * (wanted ? 16 : 7)));
        angle += speed * dt;
        if (since >= WAIT) {
          since = Infinity;
          show = HAND.on;
        }
      } else {
        const next = show + dt;
        const ends = next >= SHOW.end;
        const step =
          windingAt(ends ? next - SHOW.end : next) - windingAt(show) + (ends ? AHEAD * TAU : 0);
        show = ends ? next - SHOW.end : next;
        speed = step / dt;
        angle += step;
      }

      const spinning = !held && speed < 0 ? 0 : Math.abs(speed) / FULL;
      const eases = spinning > energy ? 3.2 : held ? 1.1 : since < REST ? 0.3 : 3.4;
      const resting = !held && since === Infinity && show > SHOW.stop && show < SHOW.spring;
      if (!resting) energy += (Math.min(spinning, 1.2) - energy) * (1 - Math.exp(-dt * eases));

      const next = Math.floor(angle / pitch + 0.5);
      if (next !== tooth) {
        const way = Math.sign(next - tooth);
        // At most a few clicks a frame, however fast it spins
        for (let k = Math.max(Math.abs(next - tooth) - 3, 0); k < Math.abs(next - tooth); k++) {
          onTooth(tooth + way * (k + 1), way);
        }
        tooth = next;
      }

      // Fine steps keep the pawl's stiff spring stable at any frame rate
      const steps = Math.min(Math.ceil(dt / 0.004), 12);
      const h = Math.min(dt, 0.048) / steps;
      for (let k = 0; k < steps; k++) {
        pace += ((tooth * pitch - shown) * PAWL.stiff - pace * PAWL.damp) * h;
        shown += pace * h;
      }
      if (Math.abs(tooth * pitch - shown) > pitch * 3) shown = tooth * pitch;
    },
  };
}

/** How far the pointer goes, in radii of its circle, before the circle's middle follows it. */
const FOLLOW = 4;
/** The least radius a stroke turns about, as a share of the picture's height. */
const LEAST = 0.05;

/** How near the crank's middle a stroke takes hold of its grip, in arms. */
const REACH = 1.9;

const nearest = (angle: number) => angle - TAU * Math.round(angle / TAU);

/**
 * Turns strokes into the crank's. One that starts at the crank moves its grip along the circle it
 * makes in the picture. One that starts elsewhere turns it by going round in circles of any size.
 */
export function createStroke(view: Pick<cameras.CpuView, 'projectAt'>, crank: Crank) {
  const hub = [0, 0, 0];
  const top = [0, 0, 0];
  const front = [0, 0, 0];
  const middle = { x: 0, y: 0 };
  const last = { x: 0, y: 0, angle: 0 };
  let gripped = false;

  /** The crank angle whose grip lies nearest under a point, and how far out it is in arms. */
  const onCrank = (x: number, y: number, aspect: number) => {
    const [hx, hy, hz] = HUB;
    const seen =
      view.projectAt([hx + GRIP, hy, hz], hub) &&
      view.projectAt([hx + GRIP, hy + ARM, hz], top) &&
      view.projectAt([hx + GRIP, hy, hz + ARM], front);
    if (!seen) return { angle: 0, reach: Infinity };
    const ax = (top[0]! - hub[0]!) * aspect;
    const ay = top[1]! - hub[1]!;
    const bx = (front[0]! - hub[0]!) * aspect;
    const by = front[1]! - hub[1]!;
    const px = (x - hub[0]!) * aspect;
    const py = y - hub[1]!;
    const det = ax * by - ay * bx;
    // A crank seen edge on cannot be followed round
    if (Math.abs(det) < 1e-5) return { angle: 0, reach: Infinity };
    const up = (px * by - py * bx) / det;
    const out = (ax * py - ay * px) / det;
    return { angle: Math.atan2(out, up), reach: Math.hypot(up, out) };
  };

  return {
    drag(x: number, y: number, start: boolean, aspect: number) {
      const at = onCrank(x, y, aspect);
      const px = x * aspect;
      if (start) {
        gripped = at.reach < REACH;
        middle.x = px;
        middle.y = y;
        last.x = px;
        last.y = y;
        last.angle = at.angle;
        crank.hold();
        return;
      }
      if (gripped) {
        crank.turn(nearest(at.angle - last.angle));
        last.angle = at.angle;
      } else {
        const rx = last.x - middle.x;
        const ry = last.y - middle.y;
        const r = Math.max(Math.hypot(rx, ry), LEAST);
        // Counter-clockwise in the picture is forwards, as seen from the crank's side
        crank.turn((ry * (px - last.x) - rx * (y - last.y)) / (r * r));
        const moved = Math.hypot(px - last.x, y - last.y);
        const ease = 1 - Math.exp(-moved / (FOLLOW * r));
        middle.x += (px - middle.x) * ease;
        middle.y += (y - middle.y) * ease;
      }
      last.x = px;
      last.y = y;
    },
    end() {
      crank.release();
    },
    /** A tap gives the crank a flick. */
    tap(_x: number, _y: number) {
      crank.flick(1);
    },
  };
}

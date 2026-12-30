// The crank on the CPU: turned by strokes, by its own spring when let go, or by the idle show.
// Everything else follows its angle, one tooth at a time

import { clamp, mix, smooth } from './rig.ts';

const TAU = Math.PI * 2;
/** Radians per second that let the whole world out, and the speed of the idle show. */
const FULL = 6.4;
/** The show: winds, rests a beat, lets go and winds again, over this many seconds. */
const SHOW = 10;
/** Seconds the crank rests after a stroke before its spring takes it back, and until the show. */
const REST = 0.4;
const WAIT = 3.2;
/** The spring's fastest unwinding in radians per second. */
const UNWIND = 15;
/** The ratchet's pawl: stiffness and damping of its settling on a tooth, per second. */
const PAWL = { stiff: 2600, damp: 46 };

/** The show's speed in radians per second at `t` seconds. */
const showSpeed = (t: number) => {
  if (t < 5.4) return FULL;
  if (t < 6) return FULL * (1 - smooth(5.4, 6, t));
  if (t < 6.4) return 0;
  if (t < 7.7) return -UNWIND * Math.sin((Math.PI * (t - 6.4)) / 1.3);
  if (t < 8.1) return 0;
  return mix(1.6, FULL, smooth(8.8, SHOW, t));
};

export type Crank = ReturnType<typeof createCrank>;

/** `onTooth` runs as the ratchet passes a tooth, with its number and the way it turned. */
export function createCrank(teeth: number, onTooth: (tooth: number, way: number) => void) {
  const pitch = TAU / teeth;
  let angle = 0;
  let shown = 0;
  let pace = 0;
  let tooth = 0;
  let energy = 1;
  let show = 0;
  let held = false;
  /** Seconds since the last stroke ended, or since the start. */
  let since = Infinity;
  let pending = 0;
  let speed = FULL;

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
      return !held && speed < -1 && (since === Infinity ? show > 6.3 && show < 7.7 : true);
    },
    get held() {
      return held;
    },

    hold() {
      held = true;
      pending = 0;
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
      if (held) {
        const by = pending * gearing;
        pending = 0;
        angle += by;
        speed += (by / dt - speed) * (1 - Math.exp(-dt * 12));
      } else if (since < WAIT) {
        since += dt;
        // Coasts to a stop, rests a beat, then the spring lets go for as long as anyone is out
        const wanted = since > REST && energy > 0.04 ? -UNWIND * smooth(0, 0.25, since - REST) : 0;
        speed += (wanted - speed) * (1 - Math.exp(-dt * (wanted ? 16 : 7)));
        angle += speed * dt;
        if (since >= WAIT) {
          since = Infinity;
          show = 8.1;
        }
      } else {
        show = (show + dt) % SHOW;
        speed = showSpeed(show);
        angle += speed * dt;
      }

      const spinning = !held && speed < 0 ? 0 : Math.abs(speed) / FULL;
      const eases = spinning > energy ? 3.2 : held ? 1.1 : since < REST ? 0.3 : 3.4;
      const resting = !held && since === Infinity && show > 5.4 && show < 6.4;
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

const TAU = Math.PI * 2;
/** Radians the sun runs for a drag over half the picture's height, once the ring is a horizon. */
const PULL = 1.5;
/** The ring's size, in half pictures, past which a drag runs along the horizon. */
const WIDE = 1.2;
/** Half pictures from the ring's middle within which a drag loses its grip. */
const GRIP = 0.1;
/** How fast a flick dies down, a second, and radians a second below which the planet rests. */
const DRAG = 0.75;
const RESTS = 0.35;
/** Seconds of rest before the sun runs back to its own hour, and how fast it does. */
const PATIENCE = 1.2;
const RETURN = 1.6;
/** Radians a second a tap adds. */
const KICK = 7;
/** Most seconds a tap lasts. */
const TAPS = 0.35;
/** Most radians a second around the spinner, and where the whole picture turns to night and back. */
const FASTEST = 60;
const CALMEST = 7;

/** The planet's spin by hand: a drag takes the sun along, a flick lets days fly past. */
export function createSpin() {
  let held = false;
  let last: readonly [x: number, y: number] = [0, 0];
  let pulled = 0;
  let speed = 0;
  /** Seconds the last touch has rested here. */
  let holding = 0;
  /** The speed a touch caught, which a tap adds to. */
  let caught = 0;
  let rested = PATIENCE;
  let turned = 0;
  let run = 0;
  let shown = 0;

  return {
    /** Radians the sun stands ahead of its own hour. */
    get turned() {
      return turned;
    },
    /** Whether a hand stops time. */
    get held() {
      return held;
    },
    /** Days spun by hand since the planet last rested. */
    get days() {
      return Math.floor(Math.abs(run) / TAU);
    },
    /** Radians a second by hand. */
    get speed() {
      return speed;
    },
    /** How much of the caption shows. */
    get shown() {
      return shown;
    },

    /** Follows a stroke at x and y from the ring's middle, in half pictures, y up. */
    drag(x: number, y: number, start: boolean, ring: number) {
      if (start) {
        held = true;
        holding = 0;
        caught = speed;
        speed = 0;
        if (rested >= PATIENCE) run = 0;
      } else if (ring < WIDE) {
        const by = Math.atan2(x, y) - Math.atan2(last[0], last[1]);
        // Near the middle a small move is a wide angle, so it counts for less
        const grip = Math.min(1, Math.hypot(x, y) / GRIP);
        pulled += (by - TAU * Math.round(by / TAU)) * grip * grip;
      } else {
        pulled += (x - last[0]) * PULL;
      }
      last = [x, y];
      rested = 0;
    },
    release() {
      held = false;
    },
    /** A tap sends the planet round once or so. */
    kick() {
      // Letting go of a moment held still keeps it
      if (holding > TAPS) return;
      if (caught === 0) caught = speed;
      if (rested >= PATIENCE) run = 0;
      speed = Math.min(FASTEST, caught + KICK);
      caught = 0;
      rested = 0;
    },
    /** Runs on, no faster than eyes bear where the light is all `around`, from 0 to 1. */
    update(dt: number, around: number) {
      if (dt <= 0) return;
      const most = FASTEST + (CALMEST - FASTEST) * around;
      speed = Math.max(-most, Math.min(most, speed));
      let by = speed * dt;
      // A flick can end between two frames, with its last move still to run
      if (held || pulled !== 0) {
        by = Math.max(-most * 2 * dt, Math.min(most * 2 * dt, pulled));
        const now = by / dt;
        speed += (now - speed) * (1 - Math.exp(-dt * 12));
        pulled = 0;
        caught *= Math.exp(-dt * 8);
        holding += dt;
      } else {
        holding = 0;
        speed *= Math.exp(-dt * DRAG);
        if (Math.abs(speed) < RESTS) {
          rested += dt;
          speed *= Math.exp(-dt * 4);
        }
      }
      turned += by;
      run += by;
      const away = rested < PATIENCE ? 1 : 0;
      if (!away) {
        turned -= TAU * Math.round(turned / TAU);
        turned *= Math.exp(-dt * RETURN);
        if (shown < 0.01) run = 0;
      }
      shown += (away - shown) * (1 - Math.exp(-dt * 5));
    },
  };
}

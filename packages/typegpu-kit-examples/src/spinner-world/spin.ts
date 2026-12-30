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
/** Most radians a second. */
const FASTEST = 60;

/** The planet's spin by hand: a drag takes the sun along, a flick lets days fly past. */
export function createSpin() {
  let held = false;
  let last: readonly [x: number, y: number] = [0, 0];
  let pulled = 0;
  let speed = 0;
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
      if (rested >= PATIENCE) run = 0;
      speed = Math.min(FASTEST, speed + KICK);
      rested = 0;
    },
    update(dt: number) {
      if (dt <= 0) return;
      let by = speed * dt;
      // A flick can end between two frames, with its last move still to run
      if (held || pulled !== 0) {
        by = pulled;
        const now = Math.max(-FASTEST, Math.min(FASTEST, pulled / dt));
        speed += (now - speed) * (1 - Math.exp(-dt * 12));
        pulled = 0;
      } else {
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

// The switch's mechanism, without a GPU: a heavy ball that rolls between two stops, latches with a
// clunk that sends a wave over the land, and flips itself when nobody touches it

/** Waves in flight at once: as many as a hand can clunk out in a wave's life. */
export const WAVES = 22;
/** World units a wave runs a second. */
export const WAVE_SPEED = 27;
/** Seconds a wave takes to reach the last hills, after which the land forgets it. */
const LIFE = 4.8;
const SUBSTEP = 1 / 240;

/** How hard the ball falls towards a stop, a second squared, in lengths of the track. */
const FALL = 3.4;
/** The grip of a finger: a spring that a heavy ball lags behind. */
const GRIP = { stiffness: 260, damping: 26 };
/** Speed a stop gives back, and the slowest hit that latches with a full clunk. */
const BOUNCE = 0.16;
const LOUD = 1.6;

/**
 * Seconds of the unattended show: when it starts the ball towards dusk, lets it fall into night,
 * throws it back to day and begins again.
 */
export const SHOW = { creep: 0.3, night: 2, day: 7.7, loop: 10.8 };
/** Seconds the ball takes to reach dusk. */
const CREEP = 1.2;
/** How fast a flip starts the ball, in lengths of the track a second. */
const THROW = 0.7;
/** Seconds after the last touch until the show goes on. */
const PATIENCE = 5;

export interface Wave {
  /** Seconds since the clunk. */
  age: number;
  /** 1 brings night, 0 day. */
  night: number;
  /** The stop it starts from, 0 or 1. */
  from: number;
  strength: number;
}

export interface Listener {
  /** The ball hit a stop, as hard as `strength`, 0 to 1. `latched` when that flipped the switch. */
  hit(strength: number, night: boolean, latched: boolean): void;
}

export type Mechanism = ReturnType<typeof createMechanism>;

export function createMechanism(listener: Listener) {
  const waves: Wave[] = [];
  /** Where the ball is, 0 at day's stop and 1 at night's. */
  let place = 0;
  let speed = 0;
  /** What the land looks like where no wave has been. */
  let settled = 0;
  let night = 0;
  /** Where a finger or the show holds the ball, or the stop it falls to. */
  let held: number | undefined;
  let goal = 0;
  let debt = 0;
  /** The show's clock, and seconds since a touch. */
  let show = 0;
  let idle = Infinity;
  let touched = false;
  /** The switch's own shudder. */
  let shake = 0;
  let shakeSpeed = 0;

  const clunk = (stop: number) => {
    const strength = Math.min(1, Math.abs(speed) / LOUD);
    const latched = stop !== night;
    if (strength > 0.08 || latched) {
      shakeSpeed += (stop ? 1 : -1) * strength * 7;
      listener.hit(strength, stop === 1, latched);
    }
    if (!latched) return;
    night = stop;
    if (waves.length === WAVES) settled = waves.shift()!.night;
    waves.push({ age: 0, night, from: stop, strength: 0.55 + 0.45 * strength });
  };

  const step = (dt: number) => {
    for (const wave of waves) wave.age += dt;
    if (held === undefined) {
      speed += (goal ? FALL : -FALL) * dt;
    } else {
      speed += ((held - place) * GRIP.stiffness - speed * GRIP.damping) * dt;
    }
    place += speed * dt;
    const stop = place <= 0 ? 0 : place >= 1 ? 1 : undefined;
    if (stop !== undefined && (stop ? speed > 0 : speed < 0)) {
      clunk(stop);
      place = stop;
      speed = Math.abs(speed) < 0.25 ? 0 : -speed * BOUNCE;
    }
    shakeSpeed += (-shake * 900 - shakeSpeed * 14) * dt;
    shake += shakeSpeed * dt;
  };

  const throwTo = (stop: number) => {
    held = undefined;
    if (goal === stop) return;
    goal = stop;
    speed += stop ? THROW : -THROW;
  };

  /** Runs the unattended show from its clock. */
  const perform = (dt: number) => {
    // After a touch it goes on from whichever stop the ball rests at
    if (touched) show = night ? SHOW.day - 1 : 0;
    touched = false;
    show = (show + dt) % SHOW.loop;
    if (show < SHOW.creep || show >= SHOW.day) {
      throwTo(0);
    } else if (show < SHOW.night) {
      const t = Math.min(1, (show - SHOW.creep) / CREEP);
      held = 0.5 * t * t * (3 - 2 * t);
    } else {
      throwTo(1);
    }
  };

  const touch = () => {
    idle = 0;
    touched = true;
  };

  return {
    waves: waves as readonly Wave[],
    get place() {
      return place;
    },
    get speed() {
      return speed;
    },
    get shake() {
      return shake;
    },
    get settled() {
      return settled;
    },
    /** 1 when the switch last latched at night. */
    get night() {
      return night;
    },
    /** Seconds into the unattended show, while it runs. */
    get show() {
      return idle > PATIENCE ? show : undefined;
    },
    hold(at: number) {
      touch();
      held = Math.min(1.06, Math.max(-0.06, at));
    },
    /** Lets go: the ball falls to the nearer stop, or the one it was thrown at. */
    release() {
      touch();
      // A flick may end before the ball has caught up with the hand
      goal = (held ?? place) + speed * 0.12 > 0.5 ? 1 : 0;
      held = undefined;
    },
    /** The stop the ball heads for, or the one it last latched at while the show runs. */
    get heading() {
      return idle > PATIENCE ? night : goal;
    },
    /** Throws the ball at the stop across from `from`. */
    flip(from: number) {
      touch();
      goal = from;
      throwTo(from ? 0 : 1);
    },
    /** Moves everything on. The show waits while somebody's hand is `busy`. */
    update(seconds: number, busy: boolean) {
      // After a hitch the ball, its waves and the show go on together from where they were
      const dt = Math.min(seconds, 0.1);
      idle += dt;
      if (held !== undefined && idle <= PATIENCE) idle = 0;
      if (!busy && idle > PATIENCE) perform(dt);
      debt += dt;
      for (; debt >= SUBSTEP; debt -= SUBSTEP) step(SUBSTEP);
      while (waves.length > 0 && waves[0]!.age > LIFE) settled = waves.shift()!.night;
    },
  };
}

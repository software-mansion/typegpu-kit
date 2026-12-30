// The switch's mechanism, without a GPU: a heavy ball that rolls between two stops, latches with a
// clunk that sends a wave over the land, and flips itself when nobody touches it

/** Waves in flight at once: as many as a hand can clunk out in a wave's life. */
export const WAVES = 18;
/** World units a wave runs a second. */
export const WAVE_SPEED = 27;
/** Seconds a wave takes to cross everything and settle, after which the land forgets it. */
const LIFE = 3.6;
const SUBSTEP = 1 / 240;

/** How hard the ball falls towards a stop, a second squared, in lengths of the track. */
const FALL = 3.4;
/** The grip of a finger: a spring that a heavy ball lags behind. */
const GRIP = { stiffness: 260, damping: 26 };
/** Speed a stop gives back, and the slowest hit that latches with a full clunk. */
const BOUNCE = 0.16;
const LOUD = 1.6;

/**
 * Seconds of the unattended show: when it lets go of the ball, starts it back, reaches dusk, lets it
 * fall into day and begins again.
 */
export const SHOW = { night: 0.14, back: 5.3, dusk: 6.4, day: 7.5, loop: 10.4 };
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

  /** Runs the unattended show from its clock. */
  const perform = (dt: number) => {
    show = (show + dt) % SHOW.loop;
    if (show < SHOW.night) {
      held = undefined;
      goal = 0;
    } else if (show < SHOW.back) {
      held = undefined;
      goal = 1;
    } else if (show < SHOW.day) {
      // Creeps back and lingers at dusk
      const t = Math.min(1, (show - SHOW.back) / (SHOW.dusk - SHOW.back));
      const eased = t * t * (3 - 2 * t);
      held = 1 - 0.5 * eased;
    } else {
      held = undefined;
      goal = 0;
    }
  };

  const touch = () => {
    idle = 0;
    // After a touch the show waits for its turn from whichever stop the ball rests at
    show = 0;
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
    /** Throws the ball at the other stop: other than it heads for, or than the show left it at. */
    flip() {
      const from = idle > PATIENCE ? night : goal;
      touch();
      goal = from ? 0 : 1;
      held = undefined;
      speed += goal ? 0.7 : -0.7;
    },
    update(dt: number, { performing }: { performing: boolean }) {
      idle += dt;
      if (held !== undefined && idle <= PATIENCE) idle = 0;
      if (performing && idle > PATIENCE) {
        // Night's half of the show, when a touch left the ball there
        if (show === 0 && night === 1 && idle < Infinity) show = SHOW.back - 1;
        perform(dt);
      }
      debt = Math.min(debt + dt, 0.1);
      for (; debt >= SUBSTEP; debt -= SUBSTEP) step(SUBSTEP);
      for (const wave of waves) wave.age += dt;
      while (waves.length > 0 && waves[0]!.age > LIFE) settled = waves.shift()!.night;
    },
  };
}

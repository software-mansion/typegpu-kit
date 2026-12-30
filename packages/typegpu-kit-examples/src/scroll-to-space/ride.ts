import { ease, STOPS, TALL } from './page.ts';

/** Seconds into the climb, and the screens scrolled by then: slow at the frog, and in the black. */
const CLIMB: readonly (readonly [number, number])[] = [
  [0, 0],
  [0.5, 0.5],
  [1.2, 2.1],
  [2.1, 3.4],
  [3, 4.9],
  [3.8, 6.1],
  [4.8, 7.15],
  [5.6, 7.85],
  [6.4, 8.15],
  [7.1, 8.9],
  [9, 10.9],
  [9.8, 11.6],
  [11, 13.2],
  [12, TALL],
];
/** Screens a second that gravity adds every second. */
const PULL = 1.6;
/** Seconds that the page hangs after it is let go, or after the wheel turns. */
const HANG = 0.35;
const WHEEL_HANG = 1.4;
/** Above this many screens a page is in orbit, and stays there until it takes the cookie. */
const ORBIT = TALL - 0.75;
/** Falls from under this many screens end in a bump rather than in the milk. */
const LOW = 2.6;
/** Where the cookie passes the frog, and how much time slows down there. */
const MEETING = STOPS.frog - 0.05;
const SLOWED = 0.72;
/** Seconds without a touch before the show goes on. */
export const PATIENCE = 7;

const ends = CLIMB.length - 1;
const slopeAfter = (k: number) =>
  (CLIMB[k + 1]![1] - CLIMB[k]![1]) / (CLIMB[k + 1]![0] - CLIMB[k]![0]);
const slopes = CLIMB.map((_, k) => {
  if (k === 0 || k === ends) return 0;
  const [a, b] = [slopeAfter(k - 1), slopeAfter(k)];
  return (2 * a * b) / (a + b);
});

/** Screens scrolled `seconds` into the climb. */
function climbed(seconds: number) {
  if (seconds <= 0) return 0;
  if (seconds >= CLIMB[ends]![0]) return TALL;
  let k = 0;
  while (seconds > CLIMB[k + 1]![0]) k++;
  const width = CLIMB[k + 1]![0] - CLIMB[k]![0];
  const t = (seconds - CLIMB[k]![0]) / width;
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    CLIMB[k]![1] * (2 * t3 - 3 * t2 + 1) +
    CLIMB[k + 1]![1] * (3 * t2 - 2 * t3) +
    width * (slopes[k]! * (t3 - 2 * t2 + t) + slopes[k + 1]! * (t3 - t2))
  );
}

/**
 * `rest` is the street, `climb` the way up that a press starts, `top` the header in orbit, `free`
 * a page under a hand or gravity alone, and `splash` what comes after a long fall.
 */
export type Mode = 'rest' | 'climb' | 'top' | 'free' | 'splash';

export interface Events {
  readonly climb: () => void;
  readonly accept: () => void;
  readonly float: () => void;
  readonly splash: () => void;
  readonly bump: (speed: number) => void;
}

export type Ride = ReturnType<typeof createRide>;

/** Where the page is scrolled to, whoever scrolls it: the show, a hand or gravity. */
export function createRide(events: Events) {
  const ride = {
    /** Screens from the bottom of the page, and screens a second upwards. */
    at: 0,
    speed: 0,
    mode: 'rest' as Mode,
    /** Seconds in this mode. */
    since: 0,
    /** Seconds of the fall that a cookie takes part in, or -1. */
    falling: -1,
    /** How much of the cookie has come along on the fall, 0 to 1. */
    company: 0,
    /** How close a fall is to the glass, 0 to 1. */
    landing: 0,
    /** Seconds that the last fall took. */
    took: 0,
    /** How burnt the cookie is, 0 to 1. */
    char: 0,
    /** Screens that the last fall started from. */
    from: 0,
    gravity: 1,
    /** Seconds without a touch. */
    untouched: 2 * PATIENCE,
    held: false,
    get playing() {
      return ride.untouched >= PATIENCE;
    },
    /** How hot the air round the page is, 0 to 1. */
    get heat() {
      const fast = Math.min(Math.max((-ride.speed - 1.6) / 2, 0), 1);
      return fast * ease(11.4, 9.9, ride.at) * ease(5.6, 7.4, ride.at);
    },

    enter(mode: Mode) {
      ride.mode = mode;
      ride.since = 0;
    },
    touch() {
      ride.untouched = 0;
    },
    /** Presses the button that scrolls back to the top. */
    climb() {
      if (ride.mode === 'splash') return;
      ride.falling = -1;
      ride.enter('climb');
      while (climbed(ride.since) < ride.at && ride.since < 12) ride.since += 0.05;
      events.climb();
    },
    /** Takes the cookie, and falls. */
    accept() {
      if (ride.falling >= 0) return;
      ride.speed = 0;
      ride.char = 0;
      ride.from = ride.at;
      ride.falling = 0;
      hang = 0;
      ride.enter('free');
      events.accept();
    },
    /** Declines the cookie: nothing falls. */
    float() {
      events.float();
    },
    /** Takes hold of the page. */
    hold() {
      if (ride.mode === 'splash') return;
      ride.held = true;
      ride.falling = -1;
      ride.speed = 0;
      wanted = ride.at;
      ride.enter('free');
    },
    /** Moves a held page to a place. */
    move(at: number) {
      if (!ride.held) return;
      wanted = Math.min(Math.max(at, 0), TALL);
    },
    /** Puts the page back in the street, to rest there `wait` seconds before the show goes on. */
    settle(wait: number) {
      ride.falling = -1;
      ride.company = 0;
      ride.landing = 0;
      ride.enter('rest');
      ride.since = -wait;
    },
    /** Lets go of the page, which keeps its momentum if it was `thrown`. */
    release(thrown = true) {
      if (!ride.held) return;
      ride.held = false;
      if (!thrown) ride.speed = 0;
      if (ride.mode === 'free' && ride.falling < 0) hang = HANG;
    },
    /** Pushes the page by screens, as a wheel does. */
    push(by: number) {
      if (ride.mode === 'splash') return;
      if (ride.mode !== 'free') ride.enter('free');
      ride.falling = -1;
      ride.speed = Math.min(Math.max(ride.speed + by * 5, -9), 9);
      hang = WHEEL_HANG;
    },

    update(seconds: number) {
      if (!ride.held) ride.untouched += seconds;
      if (ride.mode !== 'splash') ride.took = ride.falling >= 0 ? ride.took + seconds : 0;
      // Time slows down as the cookie falls past the frog
      const met = ride.falling >= 0 ? ease(0.95, 0.35, Math.abs(ride.at - MEETING)) : 0;
      const dt = seconds * (1 - SLOWED * met);
      ride.since += dt;
      const before = ride.at;
      if (ride.mode === 'climb') {
        ride.at = climbed(ride.since);
        ride.speed = dt > 0 ? (ride.at - before) / dt : 0;
        if (ride.at >= TALL) ride.enter('top');
      } else if (ride.mode === 'top') {
        ride.speed = 0;
      } else if (ride.mode === 'free') {
        fly(dt);
      }
      if (ride.falling >= 0) ride.falling += dt;
      if (ride.mode !== 'splash') {
        const joining = ride.falling >= 0 ? dt / 0.95 : -dt / 0.5;
        ride.company = Math.min(Math.max(ride.company + joining, 0), 1);
      }
      const near = ride.mode === 'splash' ? 1 : ride.falling >= 0 ? ease(1.65, 0, ride.at) : 0;
      // A hand that stops the fall sends the lens back, but not at once
      ride.landing = Math.max(near, ride.landing - dt / 0.35);
      ride.char = ride.company > 0 ? Math.min(ride.char + ride.heat * dt * 1.2, 1) : 0;
    },
  };
  let wanted = 0;
  let hang = 0;

  const fly = (dt: number) => {
    if (ride.held) {
      const next = ride.at + (wanted - ride.at) * (1 - Math.exp(-dt * 24));
      const speed = dt > 0 ? (next - ride.at) / dt : 0;
      ride.speed += (speed - ride.speed) * (1 - Math.exp(-dt * 18));
      ride.at = next;
      return;
    }
    hang -= dt;
    const orbiting = ride.at > ORBIT && ride.falling < 0;
    const drag = ride.falling >= 0 ? 0 : hang > 0 || orbiting ? 3.2 : 0.25;
    ride.speed *= Math.exp(-dt * drag);
    // In orbit the page drifts up to its header
    if (hang <= 0 && orbiting) ride.speed += 2.4 * dt;
    if (hang <= 0 && !orbiting) {
      ride.speed -= PULL * ride.gravity * dt;
      if (ride.falling < 0 && ride.speed < -0.6 && ride.at > LOW) {
        ride.falling = 0;
        ride.from = ride.at;
      }
    }
    ride.at += ride.speed * dt;
    if (ride.at >= TALL) {
      ride.at = TALL;
      ride.speed = 0;
      ride.enter('top');
    } else if (ride.at <= 0) {
      ride.at = 0;
      if (ride.falling >= 0 && ride.from > LOW) {
        ride.speed = 0;
        ride.enter('splash');
        events.splash();
      } else if (ride.speed < -0.5) {
        events.bump(-ride.speed);
        ride.speed *= -0.28;
      } else {
        ride.speed = 0;
        ride.falling = -1;
        ride.enter('rest');
      }
    }
  };
  return ride;
}

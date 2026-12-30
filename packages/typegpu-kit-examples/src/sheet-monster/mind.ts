// What the cat does next: it wakes, watches, stalks, leaps and chews. Knows nothing of the GPU.

import {
  type Box,
  clamp,
  createCat,
  ease,
  headingOf,
  landingOf,
  lookAt,
  type Point,
  seen,
  settle,
  smooth,
  within,
} from './cat.ts';
import { mouthOf, pose, STEP } from './pose.ts';

export type Mood =
  | 'hidden'
  | 'waking'
  | 'watching'
  | 'stalking'
  | 'wiggling'
  | 'leaping'
  | 'biting'
  | 'chewing'
  | 'pacing'
  | 'leaving';

/** Units it walks a second, and in a hurry. */
const WALK = 1.7;
const RUSH = 3.4;
/** Units before its prey that it leaps from. */
const LEAP = 0.95;
/** Units of it that show behind its feet as it stalks. */
const BEHIND = 1.3;
/** Units that it tugs back what it has bitten. */
const TUG = 0.3;
/** Seconds of each part of a hunt. */
const TIMES = {
  waking: 1.55,
  wiggling: 0.55,
  leaping: 0.38,
  chewing: 1.0,
  shaking: 0.82,
  leaving: 1.0,
};
/** Seconds it holds what it is about to shake, staring at the reader, and that it wiggles in haste. */
const STARE = 0.22;
const HASTE = 0.25;

/** A cat that lives in a page, in points. */
export function createMind(events: {
  /** It bites its prey, for as many seconds as this returns, and shuts its mouth on it. */
  bite(prey: Point): number;
  gulp(): void;
  /** It leaps, and puts a paw down. */
  leap(): void;
  step(): void;
  /** It walks into a wall of its cage. */
  bump(): void;
}) {
  const cat = createCat();
  const { stance } = cat;
  let mood: Mood = 'hidden';
  /** Seconds in the mood, and since it was made. */
  let since = 0;
  let age = 0;
  let prey: Point | undefined;
  /** Where it looks: a point, or the reader. */
  let watched: Point | 'reader' = 'reader';
  let blink = 1.6;
  let facing = 1;
  let from: Point = { x: 0, y: 0 };
  let landing: Point = { x: 0, y: 0 };
  let speed = 0;
  let meal = 0;
  /** The size it grows to, and the walls that hold it. */
  let full = 1;
  let walls: Box | undefined;
  /** Holds its breath, and shakes what is in its mouth. */
  let still = false;
  let shakes = false;
  /** Whether it goes for its prey without taking its time. */
  let hasty = false;
  /** Seconds that it tugs at what it has bitten. */
  let tugs = 0;
  let wide = 0;

  const go = (next: Mood) => {
    mood = next;
    since = 0;
    // It comes at its prey from the middle, so that all of it shows
    if (next === 'stalking' && prey) facing = prey.x > middle() ? 1 : -1;
  };

  const kept = (x: number, y: number) => (walls ? within(walls, cat.scale, x, y) : { x, y });
  /** The middle of where it may go. */
  const middle = () => (walls ? (walls.left + walls.right) / 2 : wide * 0.42);
  const place = (x: number, y: number) => Object.assign(cat, kept(x, y));

  /** Walks towards `to`, and returns how far away it is, in the cat's units. */
  const walk = (to: Point, pace: number, dt: number) => {
    const [dx, dy] = [to.x - cat.x, to.y - cat.y];
    const far = Math.hypot(dx, dy) / cat.scale;
    const wanted = Math.min(pace, far * 3.2);
    speed += (wanted - speed) * ease(dt, 7);
    if (far > 0.02) {
      const step = Math.min(far, speed * dt) / far;
      cat.x += dx * step;
      cat.y += dy * step;
    }
    return far;
  };

  const update = (dt: number) => {
    since += dt;
    age += dt;
    if (mood !== 'stalking' && mood !== 'pacing') speed += (0 - speed) * ease(dt, 9);
    let crouch = 0.12;
    let leap = 0;
    let air = 0;
    let wiggle = 0;
    let jaw = 0;
    let tilt = 0;
    let lids = 1;
    let pupil = 0.5;
    let lash = 0.55;

    switch (mood) {
      case 'hidden':
        cat.ink = 0;
        cat.glow = 0;
        cat.lit = 0;
        lids = 0;
        break;
      case 'waking': {
        // Two cells light up, blink and grow round before there is a cat around them
        cat.lit = 1 - smooth((since - 1.22) / 0.08);
        cat.slit = smooth((since - 0.42) / 0.1);
        cat.round = smooth((since - 0.86) / 0.28);
        cat.glow = smooth((since - 1.14) / 0.08);
        lids = since > 0.68 && since < 0.77 ? 0 : 1;
        cat.ink = smooth((since - 0.95) / 0.5);
        crouch = 0.75 - 0.6 * smooth((since - 1) / 0.55);
        pupil = 0.24;
        if (since > TIMES.waking) go('watching');
        break;
      }
      case 'watching':
        cat.ink += (1 - cat.ink) * ease(dt, 8);
        cat.glow = 1;
        cat.lit = 0;
        pupil = watched === 'reader' ? 0.8 : 0.36;
        tilt = watched === 'reader' ? 0.24 * smooth((since - 0.35) / 0.4) : 0;
        crouch = 0.14;
        if (prey && since > 0.12) go('stalking');
        else if (walls && since > 1.1) go('pacing');
        break;
      case 'pacing': {
        // Up and down its cage, bumping its nose on the bars
        if (!walls) {
          go('watching');
          break;
        }
        const end = kept(facing > 0 ? 1e5 : -1e5, 1e5);
        const far = walk(end, 1.15, dt);
        watched = { x: cat.x + facing * 3 * cat.scale, y: cat.y - cat.scale };
        crouch = 0.25;
        lash = 0.8;
        if (far < 0.06) {
          events.bump();
          facing = -facing;
          watched = 'reader';
          go('watching');
        }
        break;
      }
      case 'stalking': {
        if (!prey) {
          go('watching');
          break;
        }
        watched = prey;
        const land = landingOf(cat, prey, facing);
        // It takes a shorter run where a longer one would begin outside the page
        const back = facing > 0 ? land.x : wide - land.x;
        const run = clamp(back / cat.scale - BEHIND, 0.1, LEAP);
        const spot = kept(land.x - facing * run * cat.scale, land.y);
        const long = Math.hypot(spot.x - cat.x, spot.y - cat.y) > 2.5 * cat.scale;
        const far = walk(spot, hasty || long ? RUSH : WALK, dt);
        crouch = 0.5;
        pupil = 0.8;
        lash = 0.35;
        if (far < 0.1 || since > 3) go('wiggling');
        break;
      }
      case 'wiggling':
        crouch = 0.78;
        pupil = 0.92;
        wiggle = Math.sin(since * 26) * smooth(since / 0.15);
        lash = 0.9;
        if (since > (hasty ? HASTE : TIMES.wiggling) && prey) {
          from = { x: cat.x, y: cat.y };
          const land = landingOf(cat, prey, facing);
          landing = kept(land.x, land.y);
          events.leap();
          go('leaping');
        }
        break;
      case 'leaping': {
        const t = since / TIMES.leaping;
        const s = smooth(t);
        place(from.x + (landing.x - from.x) * s, from.y + (landing.y - from.y) * s);
        air = Math.sin(Math.min(1, t) * Math.PI) * 0.42;
        leap = Math.sin(Math.min(1, t * 0.8) * Math.PI);
        crouch = 0.2;
        jaw = smooth(t * 2);
        pupil = 0.82;
        if (t >= 1) {
          if (prey) {
            tugs = events.bite(prey);
            watched = prey;
            from = { x: cat.x, y: cat.y };
            go('biting');
          } else go('watching');
          prey = undefined;
        }
        break;
      }
      case 'biting':
        // It tugs, and what it bit stretches out of its cell
        place(from.x - facing * TUG * cat.scale * smooth(since / tugs), from.y);
        crouch = 0.4;
        jaw = 1;
        pupil = 0.82;
        if (since > tugs) {
          events.gulp();
          meal = 1;
          go('chewing');
        }
        break;
      case 'chewing':
        crouch = 0.45 - 0.3 * smooth(since / 0.6);
        jaw = Math.max(0, Math.sin(since * 17)) * 0.55 * smooth((TIMES.chewing - since) / 0.4);
        lids = 0.55;
        pupil = 0.6;
        watched = 'reader';
        if (shakes) {
          [lids, pupil, jaw] = [1, 0.95, 0.16];
          tilt = Math.sin(Math.max(0, since - STARE) * 30) * 0.5;
        }
        if (since > (shakes ? TIMES.shaking : TIMES.chewing) || (prey && !shakes && since > 0.5)) {
          shakes = false;
          go('watching');
        }
        break;
      case 'leaving':
        crouch = 0.2 + 0.7 * smooth(since / 0.5);
        cat.ink = 1 - smooth((since - 0.1) / 0.5);
        lids = since < 0.75 ? 1 : 0;
        cat.glow = since < 0.95 ? 1 : 0;
        if (since > TIMES.leaving) {
          stance.belly = 0;
          go('hidden');
        }
        break;
    }

    blink -= dt;
    if (blink < 0) blink = 1.8 + ((age * 7.31) % 2.4);
    if (blink < 0.11 && !still && (mood === 'watching' || mood === 'stalking' || mood === 'pacing'))
      lids = 0;

    // It turns the way that shows its face
    const yaw = headingOf(facing);
    const spin = ease(dt, mood === 'leaping' ? 14 : 5.5);
    stance.yaw += (yaw - stance.yaw) * spin;
    const stride = clamp(speed / 1.5, 0, 1.15);
    stance.stride += (stride - stance.stride) * ease(dt, 10);
    if (speed > 0.03) {
      const before = Math.floor(stance.gait * 4);
      stance.gait += (speed * dt) / (STEP * Math.max(0.45, stance.stride));
      if (Math.floor(stance.gait * 4) !== before) events.step();
    }
    const lashes = still ? 0 : lash;
    const tuck = walls ? 1 : 0;
    settle(
      cat,
      { crouch, leap, air, wiggle, jaw, tilt, eyes: lids, lash: lashes, tuck },
      dt,
      shakes,
    );
    stance.sway += (still ? 0 : dt) * (mood === 'wiggling' ? 9 : 3.1);
    if (walls) {
      // Pulled inside as the cage shuts around it
      const inside = kept(cat.x, cat.y);
      cat.x += (inside.x - cat.x) * ease(dt, 11);
      cat.y += (inside.y - cat.y) * ease(dt, 11);
    }
    if (meal < 0) {
      stance.belly += (0 - stance.belly) * ease(dt, 7);
      if (stance.belly < 0.01) meal = 0;
    }
    if (meal > 0) {
      const bite = Math.min(meal, dt * 1.4);
      meal -= bite;
      stance.belly = Math.min(2.2, stance.belly + bite * 0.42);
    }
    cat.pupil += (pupil - cat.pupil) * ease(dt, 12);
    cat.scale += (full - cat.scale) * ease(dt, 7);
    const hunting =
      mood === 'stalking' || mood === 'wiggling' || mood === 'leaping' || mood === 'biting';
    if (hunting && prey) watched = prey;
    lookAt(cat, watched, watched === 'reader' ? 1 : hunting ? 0.75 : 1.15, dt);
    cat.pose = pose(stance);
  };

  return {
    cat,
    get mood() {
      return mood;
    },
    /** Whether it is too far into a leap to change its mind. */
    get busy() {
      return mood === 'leaping' || mood === 'biting';
    },
    /** Has it appear at a place, all at once if it is not to wake first. */
    wake(at: Point, way: 1 | -1) {
      facing = way;
      stance.yaw = way > 0 ? 0.62 : Math.PI - 0.62;
      stance.crouch = 0.75;
      stance.eyes = 1;
      stance.look = Math.PI / 2 - way * 0.5;
      stance.nod = 0;
      cat.pupil = 0.24;
      cat.scale = full;
      place(at.x, at.y);
      speed = 0;
      go('waking');
    },
    watch(at: Point | 'reader') {
      watched = at;
      still = false;
    },
    /** Has it hold still until it next looks elsewhere. */
    freeze() {
      still = true;
    },
    /** Has it shake what it bites next, or has bitten. */
    shake() {
      shakes = true;
    },
    /** Has it go for a point of the page, at once or in its own time. */
    hunt(at: Point, haste = false) {
      prey = at;
      hasty = haste;
      if (['watching', 'pacing', 'stalking', 'wiggling'].includes(mood)) go('stalking');
    },
    /** Gives back everything it has eaten. */
    empty() {
      meal = -1;
    },
    /** Gives up on its prey. */
    calm() {
      prey = undefined;
      if (['stalking', 'wiggling', 'leaping', 'biting'].includes(mood)) go('watching');
    },
    /** Has it move again, and stay if it was on its way out. */
    stay() {
      still = false;
      if (mood === 'leaving') go('watching');
    },
    /** Has it gone at once, and forget everything. */
    vanish() {
      prey = undefined;
      still = false;
      shakes = false;
      meal = 0;
      stance.belly = 0;
      go('hidden');
    },
    leave() {
      prey = undefined;
      if (mood !== 'hidden' && mood !== 'leaving') go('leaving');
    },
    /** Sets the size it grows or shrinks to, in points to a unit, for a page this wide, and the box it cannot leave. */
    fit(size: number, page: number, inside?: Box) {
      full = size;
      wide = page;
      walls = inside;
      if (mood === 'hidden') cat.scale = size;
    },
    mouthAt: () => seen(cat, mouthOf(cat.pose)),
    update,
  };
}

export type Mind = ReturnType<typeof createMind>;

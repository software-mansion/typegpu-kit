// What the cat does next: it wakes, watches, stalks, leaps and chews. Knows nothing of the GPU.

import { type Box, clamp, createCat, ease, lookAt, type Point, seen, smooth } from './cat.ts';
import { mouthOf, onPage, pose, type Stance, STEP } from './pose.ts';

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

/** Units it walks a second, and the most it may turn in a second, in radians. */
const WALK = 1.7;
const RUSH = 3.4;
/** Units before its prey that it leaps from. */
const LEAP = 0.95;
/** Units from its mouth to its prey as it bites, and that it then tugs back. */
const SHORT = 0.42;
const TUG = 0.3;
/** Seconds of each part of a hunt. */
const TIMES = {
  waking: 1.45,
  wiggling: 0.55,
  leaping: 0.38,
  chewing: 1.0,
  leaving: 1.0,
};
/** Its heading as it faces right, a little towards the reader. */
const ASIDE = 0.3;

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
  /** Seconds that it tugs at what it has bitten. */
  let tugs = 0;
  let home = 0;

  const go = (next: Mood) => {
    mood = next;
    since = 0;
    // It comes at its prey from the middle, so that all of it shows
    if (next === 'stalking' && prey) facing = prey.x > middle() ? 1 : -1;
  };

  /** Where its feet are as it bites `prey` at the end of a leap. */
  const landingFor = (at: Point, way: number): Point => {
    const yaw = way > 0 ? ASIDE : Math.PI - ASIDE;
    const bite: Stance = {
      ...stance,
      yaw,
      leap: 0.55,
      crouch: 0.35,
      air: 0,
      wiggle: 0,
      look: way > 0 ? 0.78 : Math.PI - 0.78,
      nod: -0.25,
      tilt: 0,
    };
    const mouth = onPage(mouthOf(pose(bite)));
    return { x: at.x - (mouth.x + way * SHORT) * cat.scale, y: at.y + mouth.y * cat.scale };
  };

  /** The nearest place to `x` and `y` where it is inside its walls. */
  const kept = (x: number, y: number): Point => {
    if (!walls) return { x, y };
    const middle = (walls.left + walls.right) / 2;
    const room = Math.min(1.65 * cat.scale, (walls.right - walls.left) / 2);
    const lowest = walls.bottom - 0.16 * cat.scale;
    return {
      x: room < 1 ? middle : clamp(x, walls.left + room, walls.right - room),
      y: clamp(y, Math.min(walls.top + 2.05 * cat.scale, lowest), lowest),
    };
  };
  /** The middle of where it may go. */
  const middle = () => (walls ? (walls.left + walls.right) / 2 : home);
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
    let sit = 0;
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
        cat.lit = 1 - smooth((since - 1.12) / 0.08);
        cat.slit = smooth((since - 0.2) / 0.12);
        cat.round = smooth((since - 0.72) / 0.32);
        cat.glow = smooth((since - 1.04) / 0.08);
        lids = since > 0.52 && since < 0.62 ? 0 : 1;
        cat.ink = smooth((since - 0.85) / 0.5);
        crouch = 0.75 - 0.6 * smooth((since - 0.9) / 0.6);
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
        const land = landingFor(prey, facing);
        const spot = kept(land.x - facing * LEAP * cat.scale, land.y);
        const far = walk(
          spot,
          Math.hypot(spot.x - cat.x, spot.y - cat.y) > 2.5 * cat.scale ? RUSH : WALK,
          dt,
        );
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
        if (since > TIMES.wiggling && prey) {
          from = { x: cat.x, y: cat.y };
          const land = landingFor(prey, facing);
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
        if (shakes) tilt = Math.sin(since * 30) * 0.5;
        if (since > TIMES.chewing) {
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
    const yaw = facing > 0 ? ASIDE : Math.PI - ASIDE;
    const spin = ease(dt, mood === 'leaping' ? 14 : 5.5);
    stance.yaw += (yaw - stance.yaw) * spin;
    const stride = clamp(speed / 1.5, 0, 1.15);
    stance.stride += (stride - stance.stride) * ease(dt, 10);
    if (speed > 0.03) {
      const before = Math.floor(stance.gait * 4);
      stance.gait += (speed * dt) / (STEP * Math.max(0.45, stance.stride));
      if (Math.floor(stance.gait * 4) !== before) events.step();
    }
    const soft = ease(dt, 10);
    stance.crouch += (crouch - stance.crouch) * ease(dt, 9);
    stance.sit += (sit - stance.sit) * ease(dt, 5);
    stance.leap += (leap - stance.leap) * ease(dt, 26);
    stance.air += (air - stance.air) * ease(dt, 30);
    stance.wiggle += (wiggle - stance.wiggle) * ease(dt, 40);
    stance.jaw += (jaw - stance.jaw) * ease(dt, 28);
    stance.tilt += (tilt - stance.tilt) * (shakes ? ease(dt, 40) : soft);
    stance.eyes += (lids - stance.eyes) * ease(dt, 34);
    stance.lash += ((still ? 0 : lash) - stance.lash) * soft;
    stance.tuck += ((walls ? 1 : 0) - stance.tuck) * soft;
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
    get since() {
      return since;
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
    hunt(at: Point) {
      prey = at;
      const ready = ['watching', 'pacing', 'stalking', 'wiggling'];
      if (ready.includes(mood)) go('stalking');
    },
    /** Gives back everything it has eaten. */
    empty() {
      meal = -1;
    },
    /** Gives up on its prey. */
    calm() {
      prey = undefined;
      if (mood === 'stalking' || mood === 'wiggling') go('watching');
    },
    leave() {
      prey = undefined;
      if (mood !== 'hidden' && mood !== 'leaving') go('leaving');
    },
    /** Sets the size it grows or shrinks to, in points to a unit, for a page this wide, and the box it cannot leave. */
    fit(size: number, page: number, inside?: Box) {
      full = size;
      home = page * 0.42;
      walls = inside;
      if (mood === 'hidden') cat.scale = size;
    },
    mouthAt: () => seen(cat, mouthOf(cat.pose)),
    update,
  };
}

export type Mind = ReturnType<typeof createMind>;

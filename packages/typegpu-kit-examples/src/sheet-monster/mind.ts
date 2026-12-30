// What the cat does next: it wakes, watches, stalks, leaps and chews. Knows nothing of the GPU.

import { mouthOf, pose, type Pose, type Stance, STEP, type Vec } from './pose.ts';

export interface Point {
  readonly x: number;
  readonly y: number;
}
export interface Box {
  readonly left: number;
  readonly top: number;
  readonly right: number;
  readonly bottom: number;
}

export type Mood = 'hidden' | 'waking' | 'watching' | 'stalking' | 'wiggling' | 'leaping' | 'chewing' | 'pacing' | 'leaving';

/** Units it walks a second, and the most it may turn in a second, in radians. */
const WALK = 1.7;
const RUSH = 3.4;
/** Units before its prey that it leaps from. */
const LEAP = 1.15;
/** Seconds of each part of a hunt. */
const TIMES = { waking: 1.0, wiggling: 0.55, leaping: 0.34, chewing: 1.0, leaving: 1.0 };
/** Its heading as it faces right, a little towards the reader. */
const ASIDE = 0.3;

const ease = (dt: number, rate: number) => 1 - Math.exp(-dt * rate);
const smooth = (t: number) => {
  const s = Math.min(1, Math.max(0, t));
  return s * s * (3 - 2 * s);
};
const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));

export interface Cat {
  readonly stance: Stance;
  /** Where its feet are, and points to one of its units. */
  x: number;
  y: number;
  scale: number;
  /** How much of its body shows, and of its eyes. */
  ink: number;
  glow: number;
  gaze: { x: number; y: number };
  pupil: number;
  pose: Pose;
}

/** A cat that lives in a page, in points. */
export function createMind(events: {
  /** It bites its prey. */
  bite(prey: Point): void;
  /** It leaps, and puts a paw down. */
  leap(): void;
  step(): void;
  /** It walks into a wall of its cage. */
  bump(): void;
}) {
  const stance: Stance = {
    yaw: 0.75,
    gait: 0,
    stride: 0,
    crouch: 0.8,
    sit: 0,
    wiggle: 0,
    leap: 0,
    air: 0,
    look: 1,
    nod: 0,
    tilt: 0,
    jaw: 0,
    eyes: 0,
    belly: 0,
    sway: 0,
    lash: 0.5,
  };
  const cat: Cat = {
    stance,
    x: 0,
    y: 0,
    scale: 1,
    ink: 0,
    glow: 0,
    gaze: { x: 0, y: 0 },
    pupil: 0.5,
    pose: pose(stance),
  };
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
  let home = 0;

  const go = (next: Mood) => {
    mood = next;
    since = 0;
  };

  /** Where on the page a point of the cat is, seen from the reader's side. */
  const DOWN = 0.36;
  const seen = (p: Vec): Point => ({
    x: cat.x + p[0] * cat.scale,
    y: cat.y - (p[1] * Math.cos(DOWN) - p[2] * Math.sin(DOWN)) * cat.scale,
  });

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
      look: way > 0 ? 0.35 : Math.PI - 0.35,
      nod: -0.25,
      tilt: 0,
    };
    const mouth = mouthOf(pose(bite));
    return {
      x: at.x - mouth[0] * cat.scale,
      y: at.y + (mouth[1] * Math.cos(DOWN) - mouth[2] * Math.sin(DOWN)) * cat.scale,
    };
  };

  const lookAt = (dt: number) => {
    const head = seen(cat.pose.head.at);
    const reader = watched === 'reader';
    const target = watched === 'reader' ? head : watched;
    const [dx, dy] = [(target.x - head.x) / cat.scale, (head.y - target.y) / cat.scale];
    const hunting = mood === 'stalking' || mood === 'wiggling' || mood === 'leaping';
    // Both eyes show as they open, before the head they are in turns away
    const opening = mood === 'waking' && since < 0.5;
    const depth = reader ? 1 : opening ? 5 : hunting ? 0.75 : 1.15;
    const long = Math.hypot(dx, dy, depth);
    const want: Vec = [dx / long, dy / long + (reader ? 0.22 : 0.1), depth / long];
    let look = Math.atan2(want[2], want[0]);
    look = clamp(look, stance.yaw - 1.75, stance.yaw + 1.75);
    const nod = clamp(Math.asin(clamp(want[1], -1, 1)), -0.7, 0.75);
    // A head turns in one quick move, not at an even pace
    const quick = ease(dt, reader ? 9 : 11);
    stance.look += (look - stance.look) * quick;
    stance.nod += (nod - stance.nod) * quick;
    const { forward, right, up } = cat.pose.head;
    const off = (axis: Vec) =>
      (want[0] - forward[0]) * axis[0] +
      (want[1] - forward[1]) * axis[1] +
      (want[2] - forward[2]) * axis[2];
    const sharp = ease(dt, 22);
    cat.gaze.x += (clamp(off(right) * 1.1, -0.5, 0.5) - cat.gaze.x) * sharp;
    cat.gaze.y += (clamp(off(up) * 0.8, -0.3, 0.3) - cat.gaze.y) * sharp;
  };

  /** The nearest place to `x` and `y` where it is inside its walls. */
  const kept = (x: number, y: number): Point => {
    if (!walls) return { x, y };
    const middle = (walls.left + walls.right) / 2;
    const room = Math.min(1.35 * cat.scale, (walls.right - walls.left) / 2);
    const lowest = walls.bottom - 0.16 * cat.scale;
    return {
      x: room < 1 ? middle : clamp(x, walls.left + room, walls.right - room),
      y: clamp(y, Math.min(walls.top + 1.75 * cat.scale, lowest), lowest),
    };
  };
  /** The middle of where it may go: it comes at its prey from there, so that all of it shows. */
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
        lids = 0;
        break;
      case 'waking': {
        // Two cells light up and blink before there is a cat around them
        cat.glow = 1;
        lids = since < 0.42 ? 1 : since < 0.56 ? 0 : 1;
        cat.ink = smooth((since - 0.5) / 0.55);
        crouch = 0.75 - 0.6 * smooth((since - 0.5) / 0.7);
        pupil = 0.24;
        if (since > TIMES.waking) go('watching');
        break;
      }
      case 'watching':
        cat.ink += (1 - cat.ink) * ease(dt, 8);
        cat.glow = 1;
        pupil = watched === 'reader' ? 0.72 : 0.6;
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
        if (since === dt) facing = prey.x > middle() ? 1 : -1;
        const land = landingFor(prey, facing);
        const spot = kept(land.x - facing * LEAP * cat.scale, land.y);
        const far = walk(spot, Math.hypot(spot.x - cat.x, spot.y - cat.y) > 2.5 * cat.scale ? RUSH : WALK, dt);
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
        pupil = 1;
        if (t >= 1) {
          if (prey) events.bite(prey);
          prey = undefined;
          meal = 1;
          go('chewing');
        }
        break;
      }
      case 'chewing':
        crouch = 0.45 - 0.3 * smooth(since / 0.6);
        jaw = Math.max(0, Math.sin(since * 17)) * 0.55 * smooth((TIMES.chewing - since) / 0.4);
        lids = 0.55;
        pupil = 0.6;
        watched = 'reader';
        if (since > TIMES.chewing) go('watching');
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
    if (blink < 0.11 && (mood === 'watching' || mood === 'stalking' || mood === 'pacing')) lids = 0;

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
    stance.tilt += (tilt - stance.tilt) * soft;
    stance.eyes += (lids - stance.eyes) * ease(dt, 34);
    stance.lash += (lash - stance.lash) * soft;
    stance.sway += dt * (mood === 'wiggling' ? 9 : 3.1);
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
    lookAt(dt);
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
    get hungry() {
      return prey !== undefined;
    },
    /** Has it appear at a place, all at once if it is not to wake first. */
    wake(at: Point, way: 1 | -1) {
      facing = way;
      stance.yaw = way > 0 ? 0.62 : Math.PI - 0.62;
      stance.crouch = 0.75;
      stance.look = Math.PI / 2 - way * 0.35;
      stance.nod = 0;
      cat.pupil = 0.24;
      cat.scale = full;
      place(at.x, at.y);
      speed = 0;
      go('waking');
    },
    watch(at: Point | 'reader') {
      watched = at;
    },
    hunt(at: Point) {
      prey = at;
      if (mood === 'watching' || mood === 'pacing') go('stalking');
      else if (mood === 'stalking') since = 0;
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
    /** Where on the page its head is. */
    headAt: () => seen(cat.pose.head.at),
    mouthAt: () => seen(mouthOf(cat.pose)),
    update,
  };
}

export type Mind = ReturnType<typeof createMind>;

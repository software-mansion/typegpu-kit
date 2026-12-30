// The endless zoom, on the CPU in double precision. The camera is always near one world of radius
// 1. Once it nears the dot it dives to, that dot becomes the world of radius 1, and the numbers
// start again

import { mat3d, vec3d } from 'wgpu-matrix';
import { dotNear, dotOnRay, type Dot, type Vec } from './geodesic.ts';

/** Radius of a dot of the finest lattice on a world of radius 1. */
export const DOT = 1 / 1600;
/** Radii from a world's middle to the camera at height 1. */
const DISTANCE = 3.3;
/** The logarithm of the zoom from a world to one of its dots. */
export const DEPTH = -Math.log(DOT);
/** Height at which the camera forgets the world outside. No part of it is on screen by then. */
const HANDOVER = 0.42;
/** Heights over a dot, in its radii, between which the camera turns from the world to the dot. */
const TURNING = { from: 8, to: 1 };
/** Radians per dot radius of height the camera may be off the dot, from `TURNING.from` up. */
const STRAY = 0.6;
/** Radians the camera may turn off a dot while the world around it still shows. */
const TILTED = 0.8;
/** Height over a dot, in its radii, below which a stroke turns the world in it. */
const HELD = 3;
/** How fast a camera strayed too far from a new goal is brought back, a second. */
const RETURN = 7;
/** Height over a dot, in its radii, down to which another may still be pressed. */
const FINAL = 1.3;
/** Height over the dots, in their radii, below which a ray picks them as balls. */
const BALLS = 50;
/** Seconds the camera and the pin take to a dot pressed among the balls. */
const GLIDE = 0.4;
/** How a world faces the camera that arrives: straight on, north up. */
const FRONT = vec3d.create(0, 0, 1);
const NORTH = vec3d.create(0, 1, 0);

/** The furthest the camera leans over the ground, in radians, and the heights it leans between. */
const LEAN = { most: 0.98, from: 0.4, full: 0.11, until: 20, upright: 4.2 };

/**
 * The idle dive's speed in e-foldings a second before scaling to the pace: slow where a world
 * hangs in view, where its dots split, and where they turn out to be worlds too.
 */
const PACE = {
  cruise: 1,
  world: 0.5,
  split: 0.4,
  splitHeight: 0.13,
  rush: 0.22,
  field: 0.55,
  wide: 0.75,
};
/** Heights over the dots, in their radii, where they rush by and where they show as worlds. */
const RUSH = 45;
const FIELD = 9;

/** Worlds an unattended dive visits, by number, and where on each it goes: degrees north and east. */
export interface Stop {
  readonly world: number;
  readonly at: readonly [north: number, east: number];
}

interface Level {
  /** Worlds passed since the first. Odd ones swap the inks. */
  readonly depth: number;
  readonly world: number;
  /** The dot the camera dives to. */
  goal: Dot;
  /** Turns this world's axes to those of the world in the goal. Default follows the camera. */
  turn: Float64Array | undefined;
}

const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
};
/** `smooth` over the logarithms. */
const smoothLog = (from: number, to: number, x: number) =>
  smooth(Math.log(from), Math.log(to), Math.log(x));

/** How far the camera's focus has moved from a world's middle, 0, to its surface, 1. */
const surfacing = (height: number) => 1 - smoothLog(0.3, 1, height);

const leaning = (height: number) =>
  (1 - smoothLog(LEAN.full, LEAN.from, height)) * smoothLog(LEAN.upright, LEAN.until, height / DOT);

/** Where the pin stands on a world it has come to: high up, so that the world shows under it. */
const PERCH = vec3d.normalize(vec3d.create(0.12, 0.68, 0.72));
/** Heights over a world between which the pin hops from where it arrived to the next goal. */
const HOP = { from: 1.02, to: 0.42 };

/** The angle between unit vectors. The arc cosine has none for two that round to the same. */
const angleOf = (a: Vec, b: Vec) => Math.atan2(vec3d.length(vec3d.cross(a, b)), vec3d.dot(a, b));

/** Rotates `v` from the unit vector `a` towards `b`, by all of the angle between them. */
const carry = (v: Vec, a: Vec, b: Vec): Vec => {
  const axis = vec3d.cross(a, b);
  const cosine = vec3d.dot(a, b);
  const along = vec3d.dot(axis, v) / (1 + cosine);
  const turned = vec3d.addScaled(vec3d.scale(v, cosine), vec3d.cross(axis, v), 1);
  return vec3d.addScaled(turned, axis, along);
};

/** The way from `a` a share `t` of the way to `b`, unit vectors. */
const towards = (a: Vec, b: Vec, t: number): Vec => {
  const angle = angleOf(a, b);
  if (angle < 1e-9) return vec3d.clone(b);
  const mixed = vec3d.scale(a, Math.sin((1 - t) * angle));
  return vec3d.normalize(vec3d.addScaled(mixed, b, Math.sin(t * angle)));
};

/** Radians the camera may be off the goal's zenith at a height over it in dots. */
const freedom = (over: number) => {
  if (over < HANDOVER || over > 60) return Math.PI;
  if (over <= HELD) return TILTED;
  if (over > TURNING.from) return DOT * over * STRAY;
  const t = Math.log(over / HELD) / Math.log(TURNING.from / HELD);
  return TILTED ** (1 - t) * (DOT * TURNING.from * STRAY) ** t;
};

/** The pin's way over a world to a goal at height `at`. */
const hopped = (at: number, goal: Vec) => {
  const hop = 1 - smoothLog(HOP.to, HOP.from, at);
  return { tip: towards(PERCH, goal, hop), hop };
};

/** The unit vector at `north` and `east` in degrees. The front is 0 north and 0 east. */
const compass = ([north, east]: readonly [number, number]): Vec => {
  const [n, e] = [(north * Math.PI) / 180, (east * Math.PI) / 180];
  return vec3d.create(Math.cos(n) * Math.sin(e), Math.sin(n), Math.cos(n) * Math.cos(e));
};

/** Rows of the turn that brings `front` to the front with `up` north. */
const turnOf = (front: Vec, up: Vec): Float64Array => {
  const east = vec3d.normalize(vec3d.cross(up, front));
  const north = vec3d.cross(front, east);
  return mat3d.transpose(mat3d.create(...east, ...north, ...front));
};
const turned = (turn: Float64Array, v: Vec): Vec => vec3d.transformMat3(v, turn);
const unturned = (turn: Float64Array, v: Vec): Vec => vec3d.transformMat3(v, mat3d.transpose(turn));

/** The point of a world of radius 1 a ray meets, or its closest to the ray. */
const under = (eye: Vec, ray: Vec): Vec => {
  const nearest = -vec3d.dot(eye, ray);
  const depth = nearest * nearest - vec3d.dot(eye, eye) + 1;
  const distance = depth > 0 ? nearest - Math.sqrt(depth) : nearest;
  return vec3d.normalize(vec3d.addScaled(eye, ray, distance));
};

/** Where a camera stands, and its axes: from what it looks at to it, and up and right on screen. */
export interface Place {
  readonly eye: Vec;
  readonly eyeward: Vec;
  readonly upward: Vec;
  readonly right: Vec;
}

/**
 * The ray through a point of the view, `x` right and `y` up of its middle. The view is
 * stereographic, which draws a sphere as a circle wherever it is. Near the middle `x` and `y` are
 * tangents, as in a flat perspective.
 */
export const rayThrough = ({ eyeward, upward, right }: Place, x: number, y: number): Vec => {
  const ray = vec3d.scale(eyeward, (x * x + y * y) / 4 - 1);
  vec3d.addScaled(ray, right, x, ray);
  vec3d.addScaled(ray, upward, y, ray);
  return vec3d.normalize(ray, ray);
};

/** Where in the view a point is, the inverse of `rayThrough`. */
export const viewed = ({ eye, eyeward, upward, right }: Place, point: Vec): [number, number] => {
  const away = vec3d.sub(point, eye);
  const depth = (vec3d.length(away) - vec3d.dot(away, eyeward)) / 2;
  return [vec3d.dot(away, right) / depth, vec3d.dot(away, upward) / depth];
};

export interface DiveOptions {
  /** Worlds to visit in turn, from the first. */
  readonly tour: readonly Stop[];
  /** The logarithm of the zoom at the start, from 0 at the first world to `DEPTH`. */
  readonly start: number;
}

/** The camera, relative to the world around it and to the world in the dot it dives to. */
export function createDive({ tour, start }: DiveOptions) {
  const levels = new Map<number, Level>();
  const stopOf = (depth: number) => tour[((depth % tour.length) + tour.length) % tour.length];

  /** The world at `depth`, made up on the way there. */
  const levelAt = (depth: number): Level => {
    const known = levels.get(depth);
    if (known) return known;
    const stop = stopOf(depth);
    const inner = levels.get(depth + 1);
    const outer = levels.get(depth - 1);
    const goal = dotNear(compass(stop.at), inner?.world ?? stopOf(depth + 1).world);
    const level = { depth, world: outer?.goal.world ?? stop.world, goal, turn: undefined };
    levels.set(depth, level);
    return level;
  };

  let level = levelAt(0);
  /** The logarithm of the camera's height over `level`, falling from 0 to -DEPTH in a dive. */
  let height = -start;
  /** The camera's axes: from the ground to it, and up and right on the screen. */
  let back: Vec = towards(FRONT, level.goal.direction, 1 - Math.exp(-start * 1.5));
  let up: Vec = carry(NORTH, FRONT, back);
  let right: Vec = vec3d.cross(up, back);
  let lean = 1;
  /** Where the camera left for a goal pressed late, and how far it has come, from 0 to 1. */
  let left: Vec | undefined;
  let glided = 1;
  const goalNow = (): Vec => {
    const goal = level.goal.direction;
    return left ? towards(left, goal, smooth(0, 1, glided)) : goal;
  };

  const face = (next: Vec) => {
    up = carry(up, back, next);
    back = vec3d.normalize(next);
    right = vec3d.normalize(vec3d.cross(up, back));
    up = vec3d.cross(back, right);
  };

  /** The turn to the goal's world, from the camera's up over the goal until it is settled. */
  const turnNow = () =>
    level.turn ?? turnOf(level.goal.direction, carry(up, back, level.goal.direction));

  const enter = () => {
    left = undefined;
    const turn = (level.turn = turnNow());
    [back, up, right] = [back, up, right].map((axis) => turned(turn, axis));
    level = levelAt(level.depth + 1);
    height += DEPTH;
    // Worlds this far out are made up anew on the way back
    levels.delete(level.depth - 40);
  };
  const leave = () => {
    left = undefined;
    const inner = level;
    level = levelAt(level.depth - 1);
    // As a dive from the front leaves it
    const { direction } = level.goal;
    level.turn ??= turnOf(direction, carry(NORTH, FRONT, direction));
    if (level.goal.world !== inner.world) level.goal = dotNear(level.goal.direction, inner.world);
    const { turn } = level;
    [back, up, right] = [back, up, right].map((axis) => unturned(turn, axis));
    height -= DEPTH;
    levels.delete(level.depth + 40);
  };

  /** Where the camera stands and looks, with the world's middle at 0. */
  const place = () => {
    const e = Math.exp(height);
    const over = e / DOT;
    const goal = goalNow();
    const angle = lean * LEAN.most * leaning(e);
    const [c, s] = [Math.cos(angle), Math.sin(angle)];
    const eyeward = vec3d.addScaled(vec3d.scale(back, c), up, -s);
    const upward = vec3d.addScaled(vec3d.scale(up, c), back, s);

    // The focus glides from the world's middle to the ground, on to the goal, and onto its ground
    const ground = towards(goal, back, over < HELD ? 0 : smoothLog(HELD, TURNING.from, over));
    const focus = vec3d.scale(ground, over < TURNING.from ? 1 : surfacing(e));
    if (over < 1) vec3d.addScaled(focus, back, DOT * surfacing(over), focus);
    const eye = vec3d.addScaled(focus, eyeward, DISTANCE * e);
    return { eye, eyeward, upward, right, focus, over, distance: DISTANCE * e };
  };

  return {
    place,
    turnNow,
    get level() {
      return level;
    },
    /** The world in the goal's dot, and the one after it. */
    get inner() {
      return levelAt(level.depth + 1);
    },
    /** The logarithm of the zoom since the first world. */
    get zoomed() {
      return level.depth * DEPTH - height;
    },
    /** How far the camera has come to a goal pressed late, from 0 to 1. */
    get glided() {
      return glided;
    },
    /** Height over the goal in radii of its dot. */
    get over() {
      return Math.exp(height) / DOT;
    },
    set lean(value: number) {
      lean = value;
    },

    /**
     * Dives to the dot a ray meets on this world, or the nearest to it. Among the balls only a
     * press chooses another. Once the goal's fills the view, the ray chooses a dot on that one.
     * Returns the depth of the world it chose on.
     */
    aim(eye: Vec, ray: Vec, pressed: boolean) {
      const over = Math.exp(height) / DOT;
      if (over <= FINAL) {
        const turn = (level.turn ??= turnNow());
        const from = vec3d.scale(vec3d.sub(eye, level.goal.direction), 1 / DOT);
        const inner = levelAt(level.depth + 1);
        const goal = dotNear(under(turned(turn, from), turned(turn, ray)));
        if (vec3d.distance(goal.direction, inner.goal.direction) > 1e-9) {
          inner.goal = goal;
          inner.turn = undefined;
          levels.delete(inner.depth + 1);
        }
        return inner.depth;
      }
      if (!pressed && over <= TURNING.from) return level.depth;
      const direction = under(eye, ray);
      const goal = (over < BALLS && dotOnRay(direction, eye, ray, DOT)) || dotNear(direction);
      if (vec3d.distance(goal.direction, level.goal.direction) < 1e-9) return level.depth;
      if (over <= TURNING.from) {
        left = goalNow();
        glided = 0;
      }
      level.goal = goal;
      level.turn = undefined;
      levels.delete(level.depth + 1);
      return level.depth;
    },

    /** Turns the world under the camera by angles right and up on the screen. */
    turn(x: number, y: number) {
      const angle = Math.hypot(x, y);
      if (angle < 1e-12) return;
      const way = vec3d.addScaled(vec3d.scale(right, x / angle), up, y / angle);
      face(vec3d.addScaled(vec3d.scale(back, Math.cos(angle)), way, Math.sin(angle)));
    },

    /** The world this one is a dot of. */
    get outer() {
      return levelAt(level.depth - 1);
    },

    /**
     * The pin's tip, and how far it is on its hop to the goal, from 0 to 1. It stands on the world
     * in the dot it marked until it hops on to that world's own goal.
     */
    pin() {
      const e = Math.exp(height);
      const goal = goalNow();
      if (e / DOT > HOP.from) {
        const { tip, hop } = hopped(e, goal);
        // On the ground until its dot is a ball to stand on
        const risen = DOT * (1 - smoothLog(7, 50, e / DOT));
        return { tip: vec3d.addScaled(tip, unturned(turnNow(), PERCH), risen), hop };
      }
      const { tip, hop } = hopped(e / DOT, levelAt(level.depth + 1).goal.direction);
      return { tip: vec3d.addScaled(goal, unturned(turnNow(), tip), DOT), hop };
    },

    /** Distance from the camera to what it turns about, in radii of what it looks at. */
    get reach() {
      const e = Math.exp(height);
      // Past the handover to come, a stroke turns the world in the dot
      const near = e / DOT < HELD ? e / DOT : e;
      return DISTANCE * near + surfacing(near) - 1;
    },

    /**
     * Zooms in by `change` e-foldings over `dt` seconds, drawing the goal to the middle on the way
     * down with `pull`, 0 to leave it where it is.
     */
    zoom(change: number, dt: number, pull: number) {
      glided = Math.min(glided + dt / GLIDE, 1);
      if (glided >= 1) left = undefined;
      const over = Math.exp(height) / DOT;
      if (change > 0 && pull > 0) {
        // Facing the world in the goal, the way leads on to that world's own goal. A step that
        // comes to it part of the way through turns for the rest alone, at any frame rate
        const facing = Math.log(TURNING.to / over) + change;
        const goal =
          facing > 0
            ? unturned(turnNow(), levelAt(level.depth + 1).goal.direction)
            : level.goal.direction;
        const share = 1 - Math.exp(-pull * (facing > 0 ? Math.min(facing, change) : change));
        face(towards(back, goal, share));
      }

      height -= change;
      const edge = Math.log(HANDOVER);
      if (change < 0 && height > edge - 1) {
        // On the way out the world turns back to the side it was met on, before the one it is a
        // dot of comes into view
        face(towards(back, FRONT, 1 - Math.exp(change * 5)));
        if (angleOf(back, FRONT) > TILTED) height = Math.min(height, edge);
      }

      // Above a dot the camera stands over it, however the world in it was turned
      const off = angleOf(back, level.goal.direction);
      const free = freedom(Math.exp(height) / DOT);
      if (off > free) {
        const kept = change < 0 ? free : free + (off - free) * Math.exp(-dt * RETURN);
        face(towards(level.goal.direction, back, kept / off));
      }
      if (Math.exp(height) / DOT < TURNING.from) level.turn ??= turnNow();
      if (height < edge - DEPTH) enter();
      else if (height > edge) leave();
    },

    /** E-foldings the idle dive makes in `dt` seconds at `seconds` a world. */
    step(dt: number, seconds: number) {
      const share = (dt * TRAVEL) / seconds;
      // The speed half way, so that a loop takes as long at any frame rate
      return share * speedAt(height - (share * speedAt(height)) / 2);
    },
  };
}
export type Dive = ReturnType<typeof createDive>;

/** The idle dive's speed at a height's logarithm, before scaling to the pace. The same each world. */
function speedAt(height: number) {
  let speed = PACE.cruise;
  for (const world of [-DEPTH, 0, DEPTH]) {
    const dip = (at: number, depth: number) => {
      speed -= depth * Math.exp(-(((height - world - at) / PACE.wide) ** 2));
    };
    dip(0, PACE.world);
    dip(Math.log(PACE.splitHeight), PACE.split);
    dip(Math.log(DOT * RUSH), PACE.rush);
    dip(Math.log(DOT * FIELD), PACE.field);
  }
  return speed;
}

/** Seconds one world takes at a pace of 1, which scales the idle dive to whole loops. */
const TRAVEL = (() => {
  const steps = 4000;
  let seconds = 0;
  for (let k = 0; k < steps; k++) {
    seconds += DEPTH / steps / speedAt(Math.log(HANDOVER) - (DEPTH * (k + 0.5)) / steps);
  }
  return seconds;
})();

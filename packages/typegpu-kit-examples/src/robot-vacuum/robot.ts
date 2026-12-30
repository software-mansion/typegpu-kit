// The robot's rounds: laps of a room, doors, routes to a tapped room, and the trail behind it. The
// robot and its route are kept in the coordinates of the room they are in, which never grow, and
// only that room's own frame moves with the view

import {
  apply,
  between,
  carry,
  compose,
  distance,
  hash,
  home,
  invert,
  mirror,
  neighbour,
  ORIGIN,
  polar,
  settle,
  sideAngle,
  SIDES,
  step,
  straighten,
  WALL,
  wayTo,
  type Frame,
  type Name,
  type Room,
  type Vec,
} from './plane.ts';

/** From a room's centre to the lap, which leaves the furniture inside it. */
const LAP = 0.56;
/** The lap's corner radius: a hexagon with sides `LAP` from the centre. */
const CORNER = Math.atanh(Math.tanh(LAP) / Math.cos(Math.PI / SIDES));
/** Points of the trail that are kept. */
export const TRAIL = 72;
/** Points of the route shown ahead. */
export const AHEAD = 24;
/** Seconds a finished room takes to turn clean. */
const POLISH = 0.9;

/** Where frames are too far out to place anything, and too far to see it. */
const BEYOND = 1e6;

/** A stop, in its own room's coordinates. */
interface Stop {
  readonly p: Vec;
  /** The side whose door this is. Past it the robot is in the next room, which mirrors this one. */
  readonly door?: number;
  /** The room is clean once it has passed. */
  readonly done?: boolean;
  /** The tapped place. */
  readonly pin?: boolean;
}

/** The side of a room nearest to `p`, in the room's coordinates. */
const nearestSide = (p: Vec) => {
  const turn = Math.round((Math.atan2(p[1], p[0]) - sideAngle(0)) / (Math.PI / 3));
  return ((turn % SIDES) + SIDES) % SIDES;
};

export function createRobot(random: () => number) {
  let room = home();
  let at = polar(LAP, sideAngle(3));
  let heading = 0;
  let route: Stop[] = [];
  let trail: Vec[] = [at];
  let driven = 0;
  let cleaned = 0;
  /** The room at the end of the route, and the side it leaves from. */
  let last: { name: Name; side: number } = { name: room.name, side: 3 };
  /** The room finished last. */
  let finished: Room | undefined;
  const polishing = new Map<number, number>();
  const clean = new Set<number>();

  const here = () => settle(apply(room.frame, at));

  const stop = (r: number, angle: number, more: Omit<Stop, 'p'> = {}) =>
    route.push({ p: polar(r, angle), ...more });

  /** Drives round the last room from its side to side `to`, and once more round when `full`. */
  const lap = (to: number, full: boolean) => {
    const from = last.side;
    const right = (to - from + SIDES) % SIDES;
    const way = right <= SIDES / 2 ? 1 : -1;
    const count = (way > 0 ? right : SIDES - right) + (full ? SIDES : 0);
    stop(LAP, sideAngle(from));
    for (let k = 0; k < count; k++) stop(CORNER, sideAngle(from + way * (k + 0.5)));
    stop(LAP, sideAngle(to), { done: full });
    last.side = to;
  };

  /** Crosses the door in side `door` of the last room. */
  const cross = (door: number) => {
    stop(WALL, sideAngle(door), { door });
    last = { name: step(last.name, door), side: door };
  };

  /** Laps the last room and leaves for a room not cleaned yet. */
  const wander = () => {
    const open = Array.from({ length: SIDES }, (_, i) => i).filter(
      (i) => i !== last.side && !clean.has(hash(step(last.name, i))),
    );
    const to = open[Math.floor(random() * open.length)] ?? (last.side + 3) % SIDES;
    lap(to, !clean.has(hash(last.name)));
    cross(to);
  };

  return {
    /** Where the robot is in the view. */
    get at() {
      return here();
    },
    get room() {
      return room;
    },
    /** Whether the robot's room is still to be cleaned. */
    get dusty() {
      return !clean.has(hash(room.name));
    },
    get heading() {
      return heading;
    },
    get trail(): readonly Vec[] {
      return trail;
    },
    get driven() {
      return driven;
    },
    get cleaned() {
      return cleaned;
    },
    get finished() {
      return finished;
    },

    /**
     * The robot and the points ahead of it in the view, as far as the pin when there is one, and the
     * room beyond the next door.
     */
    ahead() {
      const goal = route.findIndex((s) => s.pin);
      const points = [here()];
      let within = room;
      let next: Room | undefined;
      let pin: Vec | undefined;
      for (const s of route.slice(0, goal < 0 ? 9 : goal + 1)) {
        const p = settle(apply(within.frame, s.p));
        if (points.length <= AHEAD) points.push(p);
        if (s.pin) pin = p;
        if (s.door !== undefined) {
          within = neighbour(within, s.door);
          next ??= within;
        }
        if (within.frame[2][2] > BEYOND) break;
      }
      return { points, pin, next, sent: goal >= 0 };
    },

    /** Counts a room as clean already. */
    know({ name }: Room, polish: (hash: number, level: number) => void) {
      clean.add(hash(name));
      polish(hash(name), 1);
      cleaned++;
    },

    /** Moves everything by an isometry of the view. */
    shift(by: Frame) {
      room.frame = straighten(compose(by, room.frame));
      if (finished && finished !== room) {
        finished.frame = straighten(compose(by, finished.frame));
        if (finished.frame[2][2] > 100) finished = undefined;
      }
      trail = trail.map((p) => settle(apply(by, p)));
    },

    /** Sends the robot to the place on the lap nearest `p`, by the doors between. */
    send(p: Vec) {
      route = [];
      last = { name: room.name, side: nearestSide(at) };
      let goal = apply(invert(room.frame), p);
      for (const side of wayTo(room, p)) {
        lap(side, false);
        cross(side);
        goal = mirror(goal, side);
      }
      const side = nearestSide(goal);
      const angle = Math.atan2(goal[1], goal[0]);
      lap(side, false);
      stop(Math.atanh(Math.tanh(LAP) / Math.cos(angle - sideAngle(side))), angle, { pin: true });
    },

    /** Drives for `dt` seconds. Calls `polish` with a room's hash and how clean it is, 0 to 1. */
    drive(dt: number, speed: number, polish: (hash: number, level: number) => void) {
      let left = dt * speed;
      driven += left;
      while (left > 0) {
        while (route.length < 9) wander();
        const next = route[0]!;
        const gap = distance(at, next.p);
        if (gap > left) {
          at = between(at, next.p, left / gap);
          break;
        }
        left -= gap;
        at = next.p;
        route.shift();
        trail.push(here());
        const key = hash(room.name);
        if (next.done && !clean.has(key)) {
          clean.add(key);
          polishing.set(key, 0);
          cleaned++;
          finished = room;
        }
        // A door's middle is on the mirror, so it has the same coordinates on both sides
        if (next.door !== undefined) room = neighbour(room, next.door);
      }
      // Far points leave the disk's last pixel, and their coordinates grow as e^distance
      while (trail.length > TRAIL || (trail.length > 1 && trail[0]![2] > 4e4)) trail.shift();

      const goal = apply(invert(carry(ORIGIN, here())), apply(room.frame, route[0]!.p));
      const turn = Math.atan2(goal[1], goal[0]) - heading;
      heading += Math.atan2(Math.sin(turn), Math.cos(turn)) * (1 - Math.exp(-dt * 11));

      for (const [key, level] of polishing) {
        const now = Math.min(1, level + dt / POLISH);
        polish(key, now);
        if (now < 1) polishing.set(key, now);
        else polishing.delete(key);
      }
    },
  };
}

export type Robot = ReturnType<typeof createRobot>;

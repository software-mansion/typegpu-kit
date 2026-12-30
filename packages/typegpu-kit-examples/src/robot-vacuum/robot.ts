// The robot's rounds: laps of a room, doors, routes to a tapped room, and the trail behind it.
// Everything it holds is in the view's coordinates and moves with `shift`

import {
  apply,
  between,
  carry,
  compose,
  distance,
  hash,
  home,
  invert,
  neighbour,
  ORIGIN,
  polar,
  settle,
  sideAngle,
  SIDES,
  straighten,
  WALL,
  wayTo,
  type Frame,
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

interface Stop {
  p: Vec;
  /** The room the robot is in once it has passed. */
  readonly room: Room;
  /** The room is clean once it has passed. */
  readonly done: boolean;
}

export function createRobot(random: () => number) {
  let room = home();
  let at: Vec = apply(room.frame, polar(LAP, sideAngle(3)));
  let heading = 0;
  let route: Stop[] = [];
  let trail: Vec[] = [at];
  let driven = 0;
  let cleaned = 0;
  /** The room at the end of the route, and the side it is entered by. */
  let last = { room, side: 3 };
  let pin: { p: Vec; room: Room } | undefined;
  const rooms = new Set<Room>([room]);
  const polishing = new Map<number, number>();
  const clean = new Set<number>();

  const stop = (of: Room, r: number, angle: number, done = false) => {
    rooms.add(of);
    route.push({ p: apply(of.frame, polar(r, angle)), room: of, done });
  };

  /** Drives round `of` from side `from` to side `to`, and once more round when `full`. */
  const lap = (of: Room, from: number, to: number, full: boolean) => {
    const right = (to - from + SIDES) % SIDES;
    const way = right <= SIDES / 2 ? 1 : -1;
    const count = (way > 0 ? right : SIDES - right) + (full ? SIDES : 0);
    stop(of, LAP, sideAngle(from));
    for (let k = 0; k < count; k++) stop(of, CORNER, sideAngle(from + way * (k + 0.5)));
    stop(of, LAP, sideAngle(to), full);
  };

  /** Crosses the door in side `to` of the last room. */
  const cross = (to: number) => {
    const next = neighbour(last.room, to);
    stop(next, WALL, sideAngle(to));
    last = { room: next, side: to };
  };

  /** Laps the last room and leaves for a room not cleaned yet. */
  const wander = () => {
    const open = Array.from({ length: SIDES }, (_, i) => i).filter(
      (i) => i !== last.side && !clean.has(hash(neighbour(last.room, i).name)),
    );
    const to = open[Math.floor(random() * open.length)] ?? (last.side + 3) % SIDES;
    lap(last.room, last.side, to, !clean.has(hash(last.room.name)));
    cross(to);
  };

  return {
    get at() {
      return at;
    },
    get room() {
      return room;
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
    get pin() {
      return pin?.p;
    },
    /** The robot, then the points ahead of it. */
    ahead() {
      const goal = pin ? route.findIndex((s) => s.room === pin?.room) + 1 : 9;
      return [at, ...route.slice(0, Math.min(goal, AHEAD)).map(({ p }) => p)];
    },

    /** Counts `room` as clean already. */
    know({ name }: Room, polish: (hash: number, level: number) => void) {
      clean.add(hash(name));
      polish(hash(name), 1);
      cleaned++;
    },

    /** Moves everything by an isometry of the view. */
    shift(by: Frame) {
      at = settle(apply(by, at));
      trail = trail.map((p) => settle(apply(by, p)));
      for (const s of route) s.p = settle(apply(by, s.p));
      for (const r of rooms) r.frame = straighten(compose(by, r.frame));
      if (pin) pin.p = settle(apply(by, pin.p));
    },

    /** Sends the robot to the room that holds `p`, by the doors between. */
    send(p: Vec) {
      const way = wayTo(room, p);
      route = [];
      rooms.clear();
      rooms.add(room);
      const here = apply(invert(room.frame), at);
      const angle = Math.atan2(here[1], here[0]);
      const nearest = Math.round((angle - sideAngle(0)) / (Math.PI / 3));
      last = { room, side: ((nearest % SIDES) + SIDES) % SIDES };
      for (const side of way) {
        lap(last.room, last.side, side, false);
        cross(side);
      }
      pin = { p, room: last.room };
    },

    /** Drives for `dt` seconds. Calls `polish` with a room's hash and how clean it is, 0 to 1. */
    drive(dt: number, speed: number, polish: (hash: number, level: number) => void) {
      let left = dt * speed;
      driven += left;
      while (left > 0) {
        while (route.length < AHEAD) wander();
        const next = route[0]!;
        const gap = distance(at, next.p);
        if (gap > left) {
          at = between(at, next.p, left / gap);
          break;
        }
        left -= gap;
        at = next.p;
        route.shift();
        trail.push(at);
        if (next.room !== room) rooms.delete(room);
        room = next.room;
        if (next.done && !clean.has(hash(room.name))) {
          clean.add(hash(room.name));
          polishing.set(hash(room.name), 0);
          cleaned++;
        }
        if (pin?.room === room) pin = undefined;
      }
      // Far points leave the disk's last pixel, and their coordinates grow as e^distance
      while (trail.length > TRAIL || (trail.length > 1 && trail[0]![2] > 4e4)) trail.shift();

      const goal = apply(carry(at, ORIGIN), route[0]!.p);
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

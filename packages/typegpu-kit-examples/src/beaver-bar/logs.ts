// The logs: in the beaver's paws, in the dam, under your pointer or afloat

import { d } from 'typegpu';
import { quat, vec3, type Quat } from 'wgpu-matrix';
import type { LogParts, Models } from './models.ts';
import { BASIN, courseAt as bendAt, DAM, DEPTH, LENGTH } from './relief.ts';
import { LOGS, type Water } from './water.ts';

type Vec3 = [number, number, number];
type State = 'gone' | 'held' | 'set' | 'pulled' | 'loose';

/** Where each course of the dam lies: height over the bed, radius, length and a slight tilt. */
const COURSES = [
  { up: 0.13, radius: 0.155, length: 1.22, yaw: 0.04, roll: 0.015, z: 0.04 },
  { up: 0.385, radius: 0.13, length: 1.42, yaw: -0.07, roll: -0.035, z: 0.015 },
  { up: 0.6, radius: 0.108, length: 1.2, yaw: 0.09, roll: 0.05, z: 0.05 },
] as const;
export const SLOTS = COURSES.length;
const GRAVITY = 7;
/** How fast the gorge carries a log off. */
const CURRENT = 1.5;

export interface Log {
  readonly parts: LogParts;
  readonly radius: number;
  readonly length: number;
  /** Its course in the dam, or the one it was cut for. */
  slot: number;
  state: State;
  position: Vec3;
  velocity: Vec3;
  /** Turns about y and z, and how fast. */
  yaw: number;
  roll: number;
  spin: number;
  /** Where its model was last put, and its turns there. */
  placed: readonly number[];
}

interface Parts {
  readonly models: Models;
  readonly water: Water;
  readonly height: (x: number, z: number) => number;
  /** Called where a log falls into the river. */
  readonly onSplash: (x: number, y: number, z: number) => void;
}

export function createLogs({ models, water, height, onSplash }: Parts) {
  const bed = height(DAM.x, DAM.z + 0.05);
  // Two logs a course, so one can be on its way while the other floats off
  const logs: Log[] = Array.from({ length: LOGS }, (_, k) => {
    const slot = k % SLOTS;
    const { radius, length } = COURSES[slot]!;
    return {
      parts: models.addLog(radius, length, (k * 0.37) % 1),
      radius,
      length,
      slot,
      state: 'gone',
      position: [0, -9, 0],
      velocity: [0, 0, 0],
      yaw: 0,
      roll: 0,
      spin: 0,
      placed: [],
    };
  });
  const along = (log: Log): Vec3 => {
    const c = Math.cos(log.roll);
    return [Math.cos(log.yaw) * c, Math.sin(log.roll), -Math.sin(log.yaw) * c];
  };
  const turned = (log: Log): Quat =>
    quat.mul(
      quat.fromEuler(0, log.yaw, log.roll, 'xyz'),
      quat.fromEuler(0, 0, -Math.PI / 2, 'xyz'),
    );
  let shake = 0;
  let time = 0;

  const courseAt = (slot: number): Vec3 => {
    const { up, z } = COURSES[slot]!;
    return [DAM.x, bed + up, DAM.z + z];
  };

  /** The loose log it can best reach, for when no other is left. */
  const nearestLoose = () =>
    logs
      .filter((log) => log.state === 'loose')
      .reduce((a, b) =>
        Math.abs(b.position[0] - DAM.x) < Math.abs(a.position[0] - DAM.x) ? b : a,
      );

  const inCourse = (slot: number) => logs.find((log) => log.state === 'set' && log.slot === slot);

  return {
    all: logs,
    bed,
    courseAt,
    /** The log standing in a course of the dam. */
    inCourse,
    get standing() {
      return logs.filter((log) => log.state === 'set').length;
    },
    /** How hard the dam trembles, from 0 to 1. */
    tremble(amount: number) {
      shake = amount;
    },

    /** A fresh log for the lowest empty course, in the paws. */
    take(slot: number): Log {
      const log =
        logs.find((each) => each.slot === slot && each.state === 'gone') ??
        logs.find((each) => each.state === 'gone') ??
        nearestLoose();
      log.state = 'held';
      log.slot = slot;
      log.yaw = 0;
      log.roll = 0;
      log.spin = 0;
      return log;
    },
    hold(log: Log, position: ArrayLike<number>, roll: number, yaw: number) {
      log.position = [position[0]!, position[1]!, position[2]!];
      log.roll = roll;
      log.yaw = yaw;
    },
    /** Lays a log on the lowest course that is free. */
    set(log: Log) {
      while (log.slot > 0 && !inCourse(log.slot - 1)) log.slot--;
      const { yaw, roll } = COURSES[log.slot]!;
      Object.assign(log, { state: 'set', position: courseAt(log.slot), yaw, roll });
    },
    free(log: Log, velocity: Vec3, spin: number) {
      log.state = 'loose';
      log.velocity = velocity;
      log.spin = spin;
    },
    clear() {
      for (const log of logs) if (log.state !== 'held') log.state = 'gone';
    },

    /** Moves loose logs on: down the river, whose surface is at `level`, or to rest on land. */
    update(dt: number, level: (x: number, z: number) => number) {
      time += dt;
      const dammed = this.standing > 0;
      let changed = false;
      for (const log of logs) {
        const { position: p, velocity: v } = log;
        if (log.state === 'set') {
          // What lies on a stolen log comes down in its place
          if (log.slot > 0 && !inCourse(log.slot - 1)) log.slot--;
          const { yaw, roll } = COURSES[log.slot]!;
          const ease = Math.min(dt * 16, 1);
          courseAt(log.slot).forEach((to, k) => (p[k]! += (to - p[k]!) * ease));
          log.yaw += (yaw - log.yaw) * ease;
          log.roll += (roll - log.roll) * ease;
        }
        if (log.state === 'loose') {
          const over = Math.abs(p[2]) < DEPTH / 2 + 0.22 && Math.abs(p[0]) < LENGTH / 2;
          const ground = height(p[0], p[2]);
          const surface = level(p[0], p[2]);
          const lies = Math.max(ground + log.radius, surface + log.radius * 0.35);
          const floor = over ? lies : -99;
          v[1] -= GRAVITY * dt;
          for (let k = 0; k < 3; k++) p[k]! += v[k]! * dt;
          if (p[1] < floor) {
            if (v[1] < -1.2 && surface > ground + 0.02) onSplash(p[0], surface, p[2]);
            p[1] += (floor - p[1]) * Math.min(dt * 18, 1);
            v[1] = Math.max(v[1], 0) + (floor - p[1]) * 6;
            const ease = Math.min(dt * 5, 1);
            let [onward, aside] = [0, 0];
            if (surface > ground + 0.02) {
              const leaving = p[0] > BASIN && !(dammed && p[2] < DAM.z);
              // The current takes it down the bed, as far as a dam, and off the bar
              onward = leaving ? (DAM.x - p[0]) * 1.6 : Math.min((BASIN - p[0]) * 2, 0.8);
              if (!leaving && !dammed) onward = 0.8;
              aside = leaving ? CURRENT : bendAt(p[0]) - p[2];
            }
            v[0] += (onward - v[0]) * ease;
            v[2] += (aside - v[2]) * ease;
            log.spin *= 1 - ease;
            // It comes to lie flat, whichever side is up
            log.roll -= (log.roll - Math.round(log.roll / Math.PI) * Math.PI) * ease;
            log.yaw -= (log.yaw - Math.round(log.yaw / Math.PI) * Math.PI) * ease * 0.4;
          }
          log.yaw += log.spin * dt;
          log.roll += log.spin * 0.45 * dt;
          if (p[1] < -4) log.state = 'gone';
        }
        if (log.state === 'gone') p[1] = -9;
        const jolt = log.state === 'set' ? shake * Math.sin(time * 61 + log.slot * 2) * 0.012 : 0;
        const at: Vec3 = [p[0], p[1] + jolt, p[2] + jolt * 0.7];
        const pose = [...at, log.yaw, log.roll, log.state === 'set' ? 1 : 0];
        if (pose.every((value, k) => value === log.placed[k])) continue;
        log.placed = pose;
        changed = true;
        models.placeLog(log.parts, at, turned(log));
      }

      if (!changed) return;
      water.logs.write(
        logs.map((log) => {
          const way = along(log);
          const half = log.length / 2;
          const [x, y, z] = log.position;
          return {
            start: d.vec4f(x - way[0] * half, y - way[1] * half, z - way[2] * half, log.radius),
            end: d.vec4f(
              x + way[0] * half,
              y + way[1] * half,
              z + way[2] * half,
              log.state === 'set' ? 1 : 0,
            ),
          };
        }),
      );
    },

    /** The standing log a ray passes nearest to, within `reach` of its bark. */
    under(origin: ArrayLike<number>, direction: ArrayLike<number>, reach: number): Log | undefined {
      let found: Log | undefined;
      let nearest = reach;
      for (const log of logs) {
        if (log.state !== 'set') continue;
        const way = along(log);
        for (let k = -8; k <= 8; k++) {
          const t = (k / 16) * log.length;
          const at = [
            log.position[0] + way[0] * t,
            log.position[1] + way[1] * t,
            log.position[2] + way[2] * t,
          ];
          const to = vec3.sub(at, origin as Vec3);
          const ahead = vec3.dot(to, direction as Vec3);
          const off = Math.sqrt(Math.max(vec3.dot(to, to) - ahead * ahead, 0)) - log.radius;
          if (off < nearest) {
            nearest = off;
            found = log;
          }
        }
      }
      return found;
    },
  };
}

export type Logs = ReturnType<typeof createLogs>;

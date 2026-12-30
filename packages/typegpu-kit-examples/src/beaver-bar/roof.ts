// The farmhouse's roof, which the lake lifts off its walls and carries to the dam

import type { Models, Turned } from './models.ts';
import { BASIN, FARM } from './relief.ts';

/** How far its eaves float over the water, and how far short of the wall it is brought up. */
const FREEBOARD = 0.14;
const BUMPER = 0.4;
/** World units a second it drifts at. */
const DRIFT = 0.42;

export function createRoof(models: Models, height: (x: number, z: number) => number) {
  const home = models.roofHome;
  const now: Turned = { x: FARM.x, y: home, z: FARM.z, pitch: 0, yaw: 0, roll: 0 };
  let loose = false;
  let speed = 0;
  let time = 0;
  let last = '';

  return {
    now,
    /** Whether it is off its walls. */
    get afloat() {
      return loose;
    },
    /** Puts it back on the house. */
    mend() {
      loose = false;
      speed = 0;
    },

    /** Lifts and carries it, where `level` is the water's surface, and eases it home once mended. */
    update(dt: number, level: number) {
      time += dt;
      if (!loose && level > home - FREEBOARD) loose = true;
      const ease = 1 - Math.exp(-dt * 7);
      const to: Turned = { x: FARM.x, y: home, z: FARM.z, pitch: 0, yaw: 0, roll: 0 };
      if (loose) {
        const ground = height(now.x, now.z) + 0.1;
        const floats = level > ground;
        speed += ((floats ? DRIFT : 0) - speed) * (1 - Math.exp(-dt * 1.6));
        let x = now.x + speed * dt;
        if (x > BASIN - BUMPER) {
          // It knocks against the wall and comes back a little
          x = BASIN - BUMPER;
          speed = -0.3;
        }
        now.x = x;
        const way = (x - FARM.x) / (BASIN - BUMPER - FARM.x);
        to.x = x;
        to.y = Math.max(level + FREEBOARD, ground);
        to.z = FARM.z - way * 0.24;
        to.yaw = way * 0.9;
        to.pitch = Math.sin(time * 2.3) * 0.07;
        to.roll = floats ? 0.12 + Math.sin(time * 3.1) * 0.09 : -0.3;
      }
      for (const key of Object.keys(now) as (keyof typeof now)[]) {
        now[key] += (to[key] - now[key]) * ease;
        if (Math.abs(to[key] - now[key]) < 1e-4) now[key] = to[key];
      }
      const pose = Object.values(now).join();
      if (pose === last) return;
      last = pose;
      models.placeRoof(now);
    },
  };
}

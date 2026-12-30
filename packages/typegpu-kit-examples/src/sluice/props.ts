// What stands on the page and moves: the glazed pucks, the plane and the frog

import { instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Controls } from './controls.ts';
import { POND, type Gauges } from './gauges.ts';
import { AIRPLANE, ROWS, terraceOf, type Plan } from './layout.ts';
import { createShapes } from './figure.ts';
import { createFrog, FROG_PARTS } from './frog.ts';
import { createPlane, PLANE_PARTS } from './plane.ts';

const PORCELAIN = [0.8, 0.77, 0.7] as const;

/** A round pebble of porcelain: a rolled edge, and a dish on top for the thumb. */
const pebble = meshes.parametric(
  {
    at: (u, v) => {
      'use gpu';
      const angle = u * Math.PI * 2;
      const turn = std.saturate((v - 0.2) / 0.4) * (Math.PI / 2);
      const across = std.saturate((v - 0.6) / 0.4);
      const reach = (0.8 + 0.2 * std.cos(turn)) * (1 - across);
      const lift = 0.72 * std.saturate(v / 0.2) + 0.28 * std.sin(turn);
      const dish = 0.22 * std.smoothstep(0.08, 0.45, across);
      return d.vec3f(std.sin(angle) * reach, lift - dish, std.cos(angle) * reach);
    },
  },
  { cols: 48, rows: 25 },
);

export function createProps(root: TgpuRoot) {
  const pool = meshPool.create(root);
  const things = instances.create(root, pool, { capacity: ROWS + PLANE_PARTS + FROG_PARTS });
  const puck = pool.add(pebble);
  const pucks = Array.from({ length: ROWS }, () =>
    things.add(puck, { color: [...PORCELAIN], roughness: 0.14 }),
  );
  const shapes = createShapes(pool);
  const plane = createPlane(things, shapes);
  const frog = createFrog(things, shapes);

  return {
    renderer: things.renderer(),
    update(dt: number, plan: Plan, controls: Controls, gauges: Gauges, seconds: number) {
      pucks.forEach((id, k) => {
        const [x, y] = controls.puck(plan, k);
        const size = plan.tracks[k]!.radius * 1.05;
        things.write(id, {
          position: [x - plan.width / 2, terraceOf(k) - 0.16, y - plan.height / 2],
          scale: [size, 0.36, size],
        });
      });
      const flows = controls.fed(AIRPLANE) ? gauges.at(AIRPLANE) : 0;
      plane.update(dt, plan, flows, seconds);
      frog.update(dt, plan, gauges.at(POND), seconds);
    },
  };
}

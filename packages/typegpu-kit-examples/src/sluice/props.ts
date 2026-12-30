// What stands on the page and moves: the glazed pucks, the ring of a tap, the plane and its frog

import { instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Controls } from './controls.ts';
import { createShapes } from './figure.ts';
import { createFlight, FLIGHT_PARTS } from './flight.ts';
import type { Gauges } from './gauges.ts';
import { AIRPLANE, DROP, ROWS, terraceOf, TOP, type Plan, type V2 } from './layout.ts';

const TAU = Math.PI * 2;
const PORCELAIN = [0.8, 0.77, 0.7] as const;
/** The pucks' glazes while water runs past them, as their tiles'. */
const GLAZES = [
  [0.03, 0.26, 0.72],
  [0.82, 0.07, 0.04],
  [0.84, 0.08, 0.24],
  [0.2, 0.1, 0.62],
  [0.01, 0.36, 0.18],
] as const;
/** Seconds the ring of a tap spreads. */
const TAP = 0.5;

/** A round pebble of porcelain: a rolled edge, and a dish on top for the thumb. */
const pebble = meshes.parametric(
  {
    at: (u, v) => {
      'use gpu';
      const angle = u * TAU;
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
const hoop = meshes.parametric(
  {
    at: (u, v) => {
      'use gpu';
      const angle = u * TAU;
      const turn = v * TAU;
      const reach = 1 - 0.045 * std.cos(turn);
      return d.vec3f(std.sin(angle) * reach, 0.045 * std.sin(turn), std.cos(angle) * reach);
    },
  },
  { cols: 64, rows: 8 },
);

export function createProps(root: TgpuRoot) {
  const pool = meshPool.create(root);
  const things = instances.create(root, pool, { capacity: 2 * ROWS + 1 + FLIGHT_PARTS });
  const puck = pool.add(pebble);
  const pucks = Array.from({ length: ROWS }, () =>
    things.add(puck, { color: [...PORCELAIN], roughness: 0.14 }),
  );
  const board = pool.add(meshes.roundedBox({ radius: 0.12, segments: 3 }));
  const paddles = Array.from({ length: ROWS }, () =>
    things.add(board, { color: [...PORCELAIN], roughness: 0.2, scale: [0, 0, 0] }),
  );
  const glazed = pucks.map(() => 0);
  const ring = things.add(pool.add(hoop), { color: [1, 1, 1], roughness: 0.6, scale: [0, 0, 0] });
  const flight = createFlight(things, createShapes(pool));
  const tap = { at: [0, 0] as V2, row: 0, age: Infinity };

  return {
    renderer: things.renderer(),
    /** Shows a tap on row `k`, or on the header when it is below 0. */
    tap(at: V2, k: number) {
      tap.at = at;
      tap.row = k;
      tap.age = 0;
    },
    update(dt: number, plan: Plan, controls: Controls, gauges: Gauges, seconds: number) {
      tap.age += dt;
      const press = Math.max(0, 1 - tap.age / 0.22);
      pucks.forEach((id, k) => {
        const [x, y] = controls.puck(plan, k);
        const size = plan.tracks[k]!.radius * 1.05;
        const runs = controls.fed(k) && gauges.at(k) > 0.015 ? 1 : 0;
        const own = glazed[k]! + (runs - glazed[k]!) * Math.min(1, dt * 7);
        glazed[k] = own;
        const [r, g, b] = PORCELAIN.map((from, i) => from + (GLAZES[k]![i]! - from) * own);
        things.write(id, {
          position: [x - plan.width / 2, terraceOf(k) - 0.21, y - plan.height / 2],
          scale: [size, 0.37 - (tap.row === k ? 0.1 * press : 0), size],
          color: [r!, g!, b!],
        });
        const paddle = plan.paddles[k];
        if (!paddle) return;
        // Up while the toggle is off, and sunk into its slot while it is on
        const rises = 0.4 * controls.shut(k);
        things.write(paddles[k]!, {
          position: [
            paddle.at[0] - plan.width / 2,
            terraceOf(k) + DROP - 0.36 + rises,
            paddle.at[1] - plan.height / 2,
          ],
          scale: [paddle.half * 2, 0.4, 0.1],
          color: GLAZES[k]!.map((channel) => channel) as [number, number, number],
        });
      });

      const spread = Math.min(1, tap.age / TAP);
      const reach = spread < 1 ? plan.unit * (0.4 + 0.42 * (1 - (1 - spread) ** 3)) : 0;
      const height = tap.row < 0 ? TOP : terraceOf(tap.row);
      things.write(ring, {
        position: [tap.at[0] - plan.width / 2, height + 0.24, tap.at[1] - plan.height / 2],
        scale: [reach, reach * (1 - spread), reach],
      });
      flight.update(dt, plan, controls.fed(AIRPLANE) ? gauges.at(AIRPLANE) : 0, seconds);
    },
  };
}

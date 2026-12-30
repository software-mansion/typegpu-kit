import type { d } from 'typegpu';
import type { Body } from './canopy.ts';

type Bodies = readonly d.Infer<typeof Body>[];

/** What a file did since the last look, at a place in the world, with its strength from 0 to 1. */
export type Told = (file: number, at: ArrayLike<number>, strength: number) => void;

/** Share of a canopy the air fills as it snaps open. */
const SNAP = 0.5;

/** Compares each read of the bodies with the last and tells what happened between them. */
export function createReport(files: number, on: { opened: Told; landed: Told }) {
  const fill = new Float32Array(files);
  const landed = new Float32Array(files).fill(9);
  const speed = new Float32Array(files);
  return {
    read(bodies: Bodies) {
      for (const [i, body] of bodies.entries()) {
        if (body.fill >= SNAP && fill[i]! < SNAP)
          on.opened(i, body.at[0]!, Math.min(body.pull / 4, 1));
        if (body.landed > 0 && landed[i] === 0)
          on.landed(i, body.at[2]!, Math.min(speed[i]! / 18, 1));
        fill[i] = body.fill;
        landed[i] = body.landed;
        if (body.landed === 0) speed[i] = Math.max(-body.drift.y, 0);
      }
    },
  };
}

import { expect, it } from 'vitest';
import { PIECES, piecesOf, STONES, type Piece, type Point } from '../src/shadow-clock/digits.ts';
import { reachOf } from '../src/shadow-clock/arrange.ts';
import { LAYOUTS, YAW } from '../src/shadow-clock/layout.ts';
import { createScene } from '../src/shadow-clock/scene.ts';
import { carve, CORNERS, randomFrom, RING, type Vec3 } from '../src/shadow-clock/stones.ts';
import { building } from './utils/examples.ts';

/** How far `point` lies outside a convex piece, or below 0 how deep inside. */
const outside = (piece: Piece, [x, y]: Point) =>
  Math.max(
    ...piece.map(([ax, ay], i) => {
      const [bx, by] = piece[(i + 1) % piece.length]!;
      const length = Math.hypot(bx - ax, by - ay);
      return length < 1e-9 ? -Infinity : ((x - ax) * (by - ay) - (y - ay) * (bx - ax)) / length;
    }),
  );

/** Cuts a stone as the scene does, and returns its corners in the world. */
function cut(piece: Piece, sun: Vec3, share: number, seed: number, round: boolean) {
  const out = new Float32Array(CORNERS * 4);
  const center = carve(piece, sun, share, randomFrom(seed), out, 0, round);
  return { center, out };
}

it.each(['wide', 'tall'] as const)(
  'casts exactly the piece each stone is cut for on a %s screen, also as it slides',
  (name) => {
    const { face, home, reach } = LAYOUTS[name];
    const [near, far] = reach;
    for (const minutes of [12, 34, 56, 78, 90]) {
      const pieces = piecesOf(minutes, minutes, face);
      expect(pieces).toHaveLength(STONES);
      pieces.forEach((piece, slot) => {
        const round = slot >= 4 * PIECES;
        const from = cut(piece, home, near, slot, round);
        const to = cut(piece, home, near + (far - near) * (slot / STONES), slot + 99, round);
        for (const part of [0, 0.4, 1]) {
          const mix = (a: number, b: number) => a + (b - a) * part;
          for (let i = 0; i < CORNERS; i++) {
            const [x, y, z] = [0, 1, 2].map(
              (k) =>
                mix(from.center[k]!, to.center[k]!) + mix(from.out[i * 4 + k]!, to.out[i * 4 + k]!),
            ) as [number, number, number];
            const along = home[2] / (home[2] - z);
            const cast: Point = [home[0] + (x - home[0]) * along, home[1] + (y - home[1]) * along];
            const off = outside(piece, cast);
            if (i < RING) expect(Math.abs(off), 'the outline lies on the edge').toBeLessThan(1e-4);
            else expect(off, 'the faces lie inside').toBeLessThan(1e-4);
          }
        }
      });
    }
  },
);

it.each(['wide', 'tall'] as const)(
  'leaves every stone room along its ray on a %s screen',
  (name) => {
    const { face, reach } = LAYOUTS[name];
    const along = reachOf(LAYOUTS[name]);
    const rooms = piecesOf(9, 41, face).map((piece) => {
      const [near, far] = along(Math.min(...piece.map(([, y]) => y)));
      expect(near).toBe(reach[0]);
      expect(far).toBeLessThanOrEqual(reach[1]);
      return far - near;
    });
    expect(Math.min(...rooms)).toBeGreaterThan(0.04);
    // The stones of high strokes hang deep, those of low ones near the sun, clear of the time
    expect(Math.max(...rooms)).toBeGreaterThan(0.25);
  },
);

const build = building('shadow-clock', createScene, { options: { start: '09:41:05' } });

it('goes on with its round after a hand, and keeps the turn the hand gave the view', async () => {
  const { scene, end, run, warmUp } = await build();
  await warmUp();
  await run(2);
  const { goal } = scene.view;
  goal.yaw += 0.2;
  scene.pointing.drag(0.9, 0.9, true);
  scene.pointing.drag(0.7, 0.8, false);
  await run(5);
  scene.pointing.end();

  const turns: number[] = [];
  for (let i = 0; i < 500; i++) {
    await run(1);
    turns.push(goal.yaw);
  }
  expect(Math.min(...turns), 'the camera swings round').toBeLessThan(YAW + 0.2 - 0.4);
  expect(Math.max(...turns)).toBeCloseTo(YAW + 0.2, 1);

  // A long gap in the frames, as from a hidden tab, skips a round's end
  await run(3, 8);
  await run(500);
  expect(scene.settings.readouts?.time()).toBe('09:42');
  end();
});

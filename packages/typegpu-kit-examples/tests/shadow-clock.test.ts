import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { PIECES, piecesOf, STONES, type Piece, type Point } from '../src/shadow-clock/digits.ts';
import { arrange, reachOf } from '../src/shadow-clock/arrange.ts';
import { LAYOUTS, YAW } from '../src/shadow-clock/layout.ts';
import { createLight, Look } from '../src/shadow-clock/light.ts';
import { createScene } from '../src/shadow-clock/scene.ts';
import { createSculpture } from '../src/shadow-clock/sculpture.ts';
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

const open = building('shadow-clock', createScene, { options: { start: '09:41:05' } });

it('goes on with its round after a hand, and keeps the turn the hand gave the view', async () => {
  const { scene, end, run, warmUp } = await open();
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

it('takes the stone under a ray, turns it to the sun, and lets it spring back', () => {
  const { root } = recordingRoot();
  const look = root.createUniform(Look);
  const { face, home } = LAYOUTS.wide;
  const landed: number[] = [];
  const sculpture = createSculpture(root, look, createLight(root, look).print, (stone) =>
    landed.push(stone),
  );
  const pieces = piecesOf(9, 41, face);
  const build = (move: 'now' | 'fly') =>
    sculpture.build(pieces, arrange(pieces, LAYOUTS.wide, 'burst', -0.5, false), {
      home,
      across: [face.center[0], 3],
      seed: 1,
      move,
    });
  const run = (seconds: number) => {
    for (let t = 0; t < seconds; t += 0.02) sculpture.update(0.02, 0.5, 0);
  };
  build('now');
  run(0.1);

  const stone = sculpture.first();
  const place = [...sculpture.placeOf(stone)];
  const [x, y, z] = place as [number, number, number];
  // From just before the stone, so no other is nearer
  expect(sculpture.pick({ origin: [x, y, z + 0.1], direction: [0, 0, -1] })).toBe(stone);
  expect(sculpture.inHand()).toBeUndefined();

  sculpture.hold(stone);
  sculpture.pull(x - 0.4, y + 0.2, z);
  run(1.5);
  expect(sculpture.inHand()![0]).toBeCloseTo(x - 0.4, 2);
  expect(sculpture.inHand()![1]).toBeCloseTo(y + 0.2, 2);

  sculpture.hold(undefined);
  run(0.06);
  expect(sculpture.inHand(), 'it stays marked on its way back').toBeDefined();
  run(2);
  expect(sculpture.inHand()).toBeUndefined();
  sculpture.placeOf(stone).forEach((value, k) => expect(value).toBeCloseTo(place[k]!, 2));

  expect(landed).toEqual([]);
  build('fly');
  run(1.5);
  expect(landed, 'each stone lands once').toHaveLength(STONES);
  root.destroy();
});

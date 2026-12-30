import { expect, it } from 'vitest';
import { piecesOf, STONES, type Piece, type Point } from '../src/shadow-clock/digits.ts';
import { carve, CORNERS, randomFrom, RING, type Vec3 } from '../src/shadow-clock/stones.ts';

const SUN: Vec3 = [-2.5, 5, 5.8];
const FACE = { center: [1, 2], scale: 1.2, stacked: false } as const;

/** How far `point` lies outside a convex piece, or below 0 how deep inside. */
const outside = (piece: Piece, [x, y]: Point) =>
  Math.max(
    ...piece.map(([ax, ay], i) => {
      const [bx, by] = piece[(i + 1) % piece.length]!;
      const length = Math.hypot(bx - ax, by - ay);
      return length < 1e-9 ? -Infinity : ((x - ax) * (by - ay) - (y - ay) * (bx - ax)) / length;
    }),
  );

it('casts exactly the piece each stone is cut for, however deep it hangs', () => {
  const corners = new Float32Array(CORNERS * 4);
  for (const minutes of [12, 34, 56, 78, 90]) {
    const pieces = piecesOf(minutes, minutes, FACE);
    expect(pieces).toHaveLength(STONES);
    pieces.forEach((piece, slot) => {
      const center = carve(piece, SUN, 0.25 + 0.3 * (slot / STONES), randomFrom(slot), corners, 0);
      for (let i = 0; i < CORNERS; i++) {
        const [x, y, z] = center.map((value, k) => value + corners[i * 4 + k]!) as [
          number,
          number,
          number,
        ];
        const along = SUN[2] / (SUN[2] - z);
        const cast: Point = [SUN[0] + (x - SUN[0]) * along, SUN[1] + (y - SUN[1]) * along];
        const off = outside(piece, cast);
        if (i < RING) expect(Math.abs(off), 'the outline lies on the edge').toBeLessThan(1e-4);
        else expect(off, 'the faces lie inside').toBeLessThan(1e-4);
      }
    });
  }
});

import { describe, expect, it } from 'vitest';
import {
  apply,
  carry,
  inverse,
  middleAt,
  moved,
  NEIGHBOUR,
  START,
  translation,
  type Isometry,
  type Place,
  type Point,
} from '../src/group-photo/disk.ts';

const ignore = () => {};
const go = (place: Place, steps: readonly Isometry[]) =>
  steps.reduce((at, step) => moved(at, step, ignore), place);
/** The middle of the middle tile on screen, the same for any turn of its octagon. */
const middle = (place: Place) => apply(inverse(place.view), [0, 0]);
/** Whose tile it is: the images of the first tile's middle. */
const member = ({ tile }: Place) => tile.map((row) => row[2]);

describe('the group photo', () => {
  it('keeps what was under the finger under it', () => {
    const from: Point = [0.3, -0.5];
    const to: Point = [-0.62, 0.41];
    const [x, y] = apply(carry(from, to), from);
    expect(x).toBeCloseTo(to[0], 12);
    expect(y).toBeCloseTo(to[1], 12);
  });

  it('meets the same people on the way back from far away', () => {
    const angles = Array.from({ length: 400 }, (_, i) => Math.sin(i * 1.7) * 0.6 + 1);
    const out = angles.map((angle) => translation([Math.cos(angle) * 0.2, Math.sin(angle) * 0.2]));
    const far = go(START, out);
    expect(member(far)).not.toEqual(member(START));
    // Hundreds of tiles away, the numbers are as small as at the start
    expect(Math.hypot(...far.view.b)).toBeLessThan(1);

    // Retrace the last thirty steps, which stay within what doubles can undo
    const near = go(START, out.slice(0, 30));
    const back = go(near, out.slice(0, 30).toReversed().map(inverse));
    expect(member(back)).toEqual(member(START));
    expect(Math.hypot(...middle(back))).toBeLessThan(1e-6);
  });

  it('knows a member by any way round to them', () => {
    // Three tiles meet at a corner, so two half-turns round it reach the tile beside the first
    const angle = Math.PI / 4;
    const beside: Point = [Math.cos(angle) * NEIGHBOUR, Math.sin(angle) * NEIGHBOUR];
    const direct = go(START, [carry(beside, [0, 0])]);
    const first = go(START, [carry([NEIGHBOUR, 0], [0, 0])]);
    const round = go(first, [carry(apply(carry([NEIGHBOUR, 0], [0, 0]), beside), [0, 0])]);
    expect(member(direct)).not.toEqual(member(START));
    expect(member(round)).toEqual(member(direct));
  });

  it('finds the middle of the tile under a finger', () => {
    const [x, y] = middleAt(START, [NEIGHBOUR + 0.05, 0.02]);
    expect(x).toBeCloseTo(NEIGHBOUR, 10);
    expect(y).toBeCloseTo(0, 10);
  });
});

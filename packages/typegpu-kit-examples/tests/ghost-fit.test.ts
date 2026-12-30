import { describe, expect, it } from 'vitest';
import { GARMENTS, type GarmentName } from '../src/ghost-fit/garments.ts';

describe.each(Object.keys(GARMENTS) as GarmentName[])('the %s', (name) => {
  const sewn = GARMENTS[name]();
  const ints = new Uint32Array(sewn.threads);
  const floats = new Float32Array(sewn.threads);

  it('solves no two threads of a batch on one point', () => {
    let threads = 0;
    for (const { first, count } of sewn.batches) {
      const points = new Set<number>();
      for (let i = first; i < first + count; i++) {
        points.add(ints[i * 4]!);
        points.add(ints[i * 4 + 1]!);
      }
      expect(points.size).toBe(count * 2);
      threads += count;
    }
    expect(threads * 4).toBe(ints.length);
  });

  it('sews every thread between two points, with a length', () => {
    let shortest = Infinity;
    let furthest = 0;
    for (let i = 0; i < ints.length; i += 4) {
      shortest = Math.min(shortest, floats[i + 2]!);
      furthest = Math.max(furthest, ints[i]!, ints[i + 1]!);
    }
    expect(shortest).toBeGreaterThan(1e-4);
    expect(furthest).toBeLessThan(sewn.count);
  });

  it('hangs every point from bones whose weights add up to one', () => {
    for (let i = 0; i < sewn.weights.length; i += 4) {
      const [a, b, c, e] = sewn.weights.subarray(i, i + 4);
      expect(a! + b! + c! + e!).toBeCloseTo(1, 4);
    }
  });
});

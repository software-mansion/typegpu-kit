import { recordingRoot } from '@typegpu/kit/testing';
import { vec3 } from 'math';
import { describe, expect, it } from 'vitest';
import { createAudio } from '../src/ghost-fit/audio.ts';
import { createDrapes } from '../src/ghost-fit/drape.ts';
import { GARMENTS, type GarmentName } from '../src/ghost-fit/garments.ts';
import { createScene } from '../src/ghost-fit/scene.ts';
import { createShow, TICK } from '../src/ghost-fit/show.ts';
import { building } from './utils/examples.ts';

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

describe('the shop', () => {
  const build = building('ghost-fit', createScene, { gap: 1 / 60 });
  /** The page's things on a tall surface, from 0 to 1, as the pointer meets them. */
  const [W, H] = [390, 760];
  const at = (x: number, y: number) => [x / W, y / H] as const;
  const HOODIE = at(W - 90, 38);
  const XS = at(40, H - 180);
  const BAG = at(W / 2, H - 74);
  const open = async () => {
    const built = await build();
    built.surface.setSize({ width: W, height: H });
    await built.run(2);
    return { ...built, values: built.scene.settings.values };
  };

  it('changes the garment, but not while nobody has nothing on', async () => {
    const { scene, values, run, end } = await open();
    scene.pointing!.press!(...HOODIE);
    await run(30);
    expect(values.garment).toBe('hoodie');
    await run(4 * 60);

    scene.pointing!.press!(...BAG);
    await run(60);
    values.garment = 'coat';
    scene.settings!.write!('garment');
    expect(values.garment).toBe('hoodie');
    end();
  });

  it('goes back to the size chosen when a fitting is broken off', async () => {
    const { scene, values, run, end } = await open();
    scene.pointing!.press!(...XS);
    expect(values.size).toBe('XS');
    // Untouched for long enough, nobody goes out and then tries on what they were not asked to
    let tried = false;
    for (let i = 0; i < 40 && !tried; i++) {
      await run(30);
      tried = values.size !== 'XS';
    }
    expect(tried).toBe(true);
    scene.pointing!.drag!(0.02, 0.5, true);
    expect(values.size).toBe('XS');
    end();
  });
});

/** The show by itself, and a way to let it go on. */
const dressed = () => {
  const { root } = recordingRoot();
  const show = createShow(root, createDrapes(root), createAudio());
  /** Goes on for `seconds`, or until `done`. */
  const wait = (seconds: number, done = () => false) => {
    const pass = root.createCommandEncoder().beginComputePass();
    for (let t = 0; t < seconds && !done(); t += TICK * 2) {
      show.advance(pass, 2, TICK * 2, 0, false);
    }
    pass.end();
  };
  wait(0.1);
  return { show, wait };
};

describe('nobody', () => {
  it('takes the cloth back from a hand that will not let go', () => {
    const { show, wait } = dressed();
    vec3.set(show.ray.origin, 0, 0.9, 7);
    vec3.set(show.ray.direction, 0, 0, -1);
    show.hold(0.5);
    wait(2.2);
    expect(show.news).toBe('held');
    wait(0.4);
    expect(show.news).toBeUndefined();
  });

  it('is sold one garment at a time, and dresses again', () => {
    const { show, wait } = dressed();
    vec3.set(show.till.origin, 0, 1.35, 7);
    vec3.set(show.till.direction, 0.1, -0.14, -0.98);
    show.choose({ kind: 'bag' });
    show.choose({ kind: 'bag' });
    wait(2, () => show.bare);
    expect(show.bare).toBe(true);
    show.choose({ kind: 'bag' });
    wait(5, () => !show.bare);
    expect(show.bare).toBe(false);
    wait(5);
    expect(show.bag).toBe(1);
  });
});

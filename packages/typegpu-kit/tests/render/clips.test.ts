import { expect, it } from 'vitest';
import * as clips from '../../src/render/clips.ts';
import { bend, leg } from './leg.ts';

const near = (actual: ArrayLike<number>, expected: readonly number[]) =>
  expected.forEach((value, c) => expect(actual[c]).toBeCloseTo(value, 5));
const EIGHTH_Z = [0, 0, Math.sin(Math.PI / 8), Math.cos(Math.PI / 8)];

it('samples rotations along the arc and cubic keys along their spline', () => {
  near(clips.sample(bend.channels[0], 0.5), EIGHTH_Z);
  // Flat tangents ease out of the first key: a quarter of the way in, 5/32 of the way along.
  const eased: clips.ChannelData = {
    joint: 'hip',
    path: 'position',
    interpolation: 'cubic',
    times: [0, 1],
    values: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0],
  };
  const out = new Float32Array(5);
  expect(clips.sample(eased, 0.25, out, 2)).toBe(out);
  near(out, [0, 0, 0, 2 * (5 / 32), 0]);
});

/** A clip a second long that slides the hip along x, a key at each of `times`. */
const slide = (...times: number[]): clips.ClipData => ({
  name: 'Slide',
  duration: 1,
  channels: [
    {
      joint: 'hip',
      path: 'position',
      interpolation: 'linear',
      times,
      values: times.flatMap((time) => [time, 0, 0]),
    },
  ],
});

it('keeps the spacing of even keys, and takes 60 a second for uneven ones', () => {
  const even = Array.from({ length: 25 }, (_, k) => k / 24);
  expect(clips.gapsOf(slide(...even))).toBe(24);
  expect(clips.gapsOf(slide(...even), 30)).toBe(30);
  // Keys far apart are split, on themselves
  expect(clips.gapsOf(slide(0, 0.2, 0.6, 1))).toBe(20);
  expect(clips.gapsOf(slide(0, 0.45, 0.75, 1))).toBe(20);
  expect(clips.gapsOf(slide(0, 0.013, 0.613, 1))).toBe(60);
});

it('starts a clip later, mirrors it and keeps a part of it', () => {
  const [shifted] = clips.shift(slide(0, 1), 0.25).channels;
  near(clips.sample(shifted, 0.5), [0.75, 0, 0]);
  const [mirrored] = clips.mirror(slide(0, 1), () => 'knee').channels;
  expect(mirrored.joint).toBe('knee');
  near(clips.sample(mirrored, 1), [-1, 0, 0]);

  // The hip turns an eighth in half a second, and the knee kept from it turns as far
  const hip = { ...bend, channels: [{ ...bend.channels[0], joint: 'hip' }] };
  const [kept, ...rest] = clips.lean(hip, leg, 'knee').channels;
  expect([kept.joint, kept.path, rest]).toEqual(['knee', 'rotation', []]);
  near(clips.sample(kept, 0.5), EIGHTH_Z);
});

it('names the clips a file has when one is missing', () => {
  expect(clips.named({ clips: [bend] }, bend.name)).toBe(bend);
  expect(() => clips.named({ clips: [bend] }, 'Walk')).toThrow(
    `There is no clip named 'Walk'; the clips are '${bend.name}'.`,
  );
});

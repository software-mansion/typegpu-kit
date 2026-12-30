import { expect, test } from 'vitest';
import { createScene } from '../src/pour-over/scene.ts';
import { building } from './utils/examples.ts';
import { createBrew, type Cue } from '../src/pour-over/brew.ts';
import { UNTASTED, type Report } from '../src/pour-over/taste.ts';

const DT = 1 / 60;

/** A brew whose bed reports what the test says, with the story it told so far. */
const brewing = () => {
  const cues: Cue[] = [];
  const brew = createBrew({ bedAt: (x, y) => [x, y], cue: (cue) => cues.push(cue) });
  const run = (seconds: number, report: Partial<Report> = {}) => {
    for (let t = 0; t < seconds; t += DT) brew.update(DT, { ...UNTASTED, ...report });
  };
  return { ...brew, cues, run };
};

test('brews by itself, serves a note and starts again', () => {
  const { cues, now, run } = brewing();
  expect(now.shot).toBe('man');
  run(12);
  expect(cues).toEqual(['start', 'land', 'stop', 'start', 'land', 'stop', 'serve']);
  expect(now.note?.score).toBeLessThanOrEqual(64);
  run(5);
  expect(now).toMatchObject({ stage: 'waiting', note: undefined, grams: 0, shot: 'man' });
});

test('looks after the house once nothing pours, then serves', () => {
  const { now, pointing, run } = brewing();
  pointing.drag?.(0.3, -0.4, true);
  run(1);
  run(2, { houseStruck: 1 });
  expect(now.shot).toBe('wide');
  pointing.end?.();
  run(1, { houseStruck: 1 });
  expect(now.shot).toBe('house');
  run(6, { houseStruck: 1 });
  expect(now.note?.title).toBe('You aimed.');
});

test('blames nobody for the house that was already struck when they took over', () => {
  const { now, pointing, run } = brewing();
  run(8.5, { houseStruck: 0.5 });
  pointing.drag?.(-0.3, 0.3, true);
  run(1.5, { houseStruck: 0.6 });
  pointing.end?.();
  run(6, { houseStruck: 0.6 });
  expect(now.note).toBeDefined();
  expect(now.note?.title).not.toBe('You aimed.');
});

test('blames whoever aimed at the house, however little they poured', () => {
  const { now, pointing, run } = brewing();
  pointing.drag?.(0.3, -0.4, true);
  run(0.6);
  run(0.6, { houseStruck: 0.3 });
  pointing.end?.();
  run(9, { houseStruck: 0.3 });
  expect(now.grams).toBeLessThan(70);
  expect(now.note?.title).toBe('You aimed.');
});

test('takes the brew back after a touch that poured nothing', () => {
  const { now, pointing, run } = brewing();
  pointing.drag?.(0, 0, true);
  pointing.end?.();
  expect(now.playing).toBe(true);
  run(3);
  expect(now.playing).toBe(false);
});

const build = building('pour-over', createScene, { options: { grid: 64 } });

test('pours by hand without making GPU objects, and lets go off the filter', async () => {
  const { end, log, run, scene, warmUp } = await build();
  await warmUp();
  scene.pointing.drag(0.6, 0.5, true);
  await run(3);
  const counts = log.counts();
  scene.pointing.drag(0.65, 0.55, false);
  await run(3);
  scene.pointing.drag(0.02, 0.98, false);
  scene.pointing.end?.();
  await run(3);
  expect(log.counts()).toEqual(counts);
  end();
});

import { vec3d } from 'wgpu-matrix';
import { expect, test } from 'vitest';
import { createDive, DEPTH } from '../src/dot-atlas/dive.ts';
import { createSteering } from '../src/dot-atlas/steering.ts';

const TOUR = [
  { world: 0, at: [28.5, -18.5] },
  { world: 31, at: [-18, -14] },
] as const;
const VIEW = 0.42;

/** A dive in a square view, `seconds` in, a world every 4.4 seconds. */
const diving = (seconds: number, rate = 60) => {
  const dive = createDive({ tour: TOUR, start: 0 });
  const rayAt = (x: number, y: number) => {
    const { eye, eyeward, upward, right } = dive.place();
    const ray = vec3d.addScaled(vec3d.negate(eyeward), right, (x * 2 - 1) * VIEW);
    vec3d.addScaled(ray, upward, (1 - y * 2) * VIEW, ray);
    return { eye, ray: vec3d.normalize(ray) };
  };
  const { pointing, update } = createSteering(dive, {
    buttonAt: () => 0,
    rayAt,
    spread: () => [VIEW, VIEW],
    touched: () => {},
  });
  const run = (time: number) => {
    for (let k = 0; k < Math.round(time * rate); k++) update(1 / rate, 4.4);
  };
  run(seconds);
  return { dive, pointing, rayAt, run };
};

test.each([30, 60, 120])('a loop of two worlds takes 8.8 s at %i Hz', (rate) => {
  const { dive } = diving(8.8, rate);
  expect(dive.zoomed / DEPTH).toBeCloseTo(2, 3);
});

test('a tap dives on at once, whichever of its press and its end comes first', () => {
  const zoomed = [true, false].map((pressFirst) => {
    const { dive, pointing, run } = diving(1);
    const before = dive.zoomed;
    pointing.drag!(0.4, 0.6, true);
    if (pressFirst) pointing.press!(0.4, 0.6);
    pointing.end!();
    if (!pressFirst) pointing.press!(0.4, 0.6);
    run(0.5);
    return dive.zoomed - before;
  });
  expect(zoomed[0]).toBeCloseTo(zoomed[1], 9);
  expect(zoomed[0]).toBeGreaterThan(1);
});

test.each([2.8, 3.2, 3.5])('a tap at %f s dives to the ball under it, without a jump', (time) => {
  const { dive, pointing, rayAt, run } = diving(time);
  const before = dive.level.goal;
  const { eye } = dive.place();
  // Aim at a neighbour's middle
  let spot: [number, number] | undefined;
  for (let k = 0; k < 400 && !spot; k++) {
    const at: [number, number] = [0.1 + (k % 20) * 0.04, 0.1 + Math.floor(k / 20) * 0.04];
    const trial = diving(time);
    const { eye: from, ray } = trial.rayAt(...at);
    trial.dive.aim(from, ray, true);
    const { direction } = trial.dive.level.goal;
    const away = vec3d.sub(direction, from);
    const miss = vec3d.distance(away, vec3d.scale(ray, vec3d.dot(away, ray)));
    if (vec3d.distance(direction, before.direction) > 1e-6 && miss < 1 / 3200) spot = at;
  }
  const { ray } = rayAt(...spot!);
  pointing.press!(...spot!);
  const { goal } = dive.level;
  const away = vec3d.sub(goal.direction, eye);
  expect(vec3d.distance(away, vec3d.scale(ray, vec3d.dot(away, ray)))).toBeLessThan(1 / 1600);
  const height = vec3d.distance(eye, goal.direction);
  run(1 / 60);
  expect(vec3d.distance(dive.place().eye, eye)).toBeLessThan(height * 0.15);
  run(1.5);
  expect(dive.zoomed / DEPTH).toBeGreaterThan(1);
});

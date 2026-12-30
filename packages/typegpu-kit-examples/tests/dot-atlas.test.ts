import { vec3d } from 'wgpu-matrix';
import { expect, test } from 'vitest';
import { createDive, DEPTH, rayThrough, viewed } from '../src/dot-atlas/dive.ts';
import { createScene, PACE, TOUR, VIEW } from '../src/dot-atlas/scene.ts';
import { dotNear } from '../src/dot-atlas/geodesic.ts';
import { createSteering } from '../src/dot-atlas/steering.ts';
import { building } from './utils/examples.ts';

const PHI = (1 + Math.sqrt(5)) / 2;
/** Two corners of the icosahedron with an edge between them. */
const CORNERS = [
  [0, -1, -PHI],
  [-1, -PHI, 0],
] as const;

/** A point on that edge. */
const edge = (t: number) => {
  const [a, b] = [0, 1].map((k) => vec3d.normalize(vec3d.create(...CORNERS[k])));
  return vec3d.normalize(vec3d.lerp(a, b, t));
};

/** A dive in a square view, `seconds` in. */
const diving = (seconds: number, rate = 60) => {
  const dive = createDive({ tour: TOUR, start: 0 });
  const rayAt = (x: number, y: number) => {
    const place = dive.place();
    return { eye: place.eye, ray: rayThrough(place, (x * 2 - 1) * VIEW, (1 - y * 2) * VIEW) };
  };
  const { pointing, update } = createSteering(dive, {
    buttonAt: () => 0,
    rayAt,
    spread: () => [VIEW, VIEW],
    touched: () => {},
  });
  const run = (time: number) => {
    for (let k = 0; k < Math.round(time * rate); k++) update(1 / rate, PACE);
  };
  run(seconds);
  return { dive, pointing, rayAt, run };
};

test.each([30, 60, 120])('a loop of two worlds takes twice the pace at %i Hz', (rate) => {
  const { dive } = diving(PACE * 2, rate);
  expect(dive.zoomed / DEPTH).toBeCloseTo(2, 3);
  // The view comes back to where it was, to about a pixel
  const [first, second] = [0, 2].map((worlds) => diving(0.5 + PACE * worlds, rate).dive.place());
  for (const axis of ['eyeward', 'upward', 'right'] as const) {
    expect(vec3d.distance(first[axis], second[axis])).toBeLessThan(0.0015);
  }
});

test('a dive starts part of the way down', () => {
  const dive = createDive({ tour: TOUR, start: DEPTH / 2 });
  expect(dive.zoomed / DEPTH).toBeCloseTo(0.5, 9);
  expect(dive.place().eye.every(Number.isFinite)).toBe(true);
});

test('a tap dives on at once, whichever of its press and its end comes first', () => {
  const taps = [true, false].map((pressFirst) => {
    const { dive, pointing, run } = diving(1);
    const { goal } = dive.level;
    pointing.drag!(0.4, 0.6, true);
    // Held for as long as a click is
    run(0.1);
    expect(dive.level.goal).toBe(goal);
    const before = dive.zoomed;
    if (pressFirst) pointing.press!(0.4, 0.6);
    pointing.end!();
    if (!pressFirst) pointing.press!(0.4, 0.6);
    const chosen = dive.level.goal;
    run(0.5);
    expect(dive.level.goal).toBe(chosen);
    return dive.zoomed - before;
  });
  expect(taps[0]).toBeCloseTo(taps[1], 9);
  expect(taps[0]).toBeGreaterThan(1);
});

test('a stroke holds the dive, which goes on after it', () => {
  const { dive, pointing, run } = diving(1);
  pointing.drag!(0.4, 0.5, true);
  for (let k = 1; k <= 30; k++) {
    pointing.drag!(0.4 + k * 0.005, 0.5, false);
    run(1 / 60);
  }
  const held = dive.zoomed;
  run(0.5);
  expect(dive.zoomed - held).toBeLessThan(0.1);
  pointing.end!();
  run(1.5);
  expect(dive.zoomed - held).toBeGreaterThan(1);
});

test.each([0.1, 0.5, PACE - 0.2, PACE])('taps at %f s dive to where they were', (time) => {
  const goals = new Set<string>();
  for (let k = 0; k < 64; k++) {
    const { dive, pointing, run } = diving(time);
    pointing.press!(0.3 + (k % 8) * 0.05, 0.3 + Math.floor(k / 8) * 0.05);
    run(0.8);
    goals.add(dive.level.goal.direction.join());
    run(3);
    expect(dive.place().eye.every(Number.isFinite)).toBe(true);
  }
  expect(goals.size).toBeGreaterThan(50);
});

test.each([
  [0.05, 0.75],
  [0.92, 0.2],
  [0.5, 0.95],
])('a ball tapped at %f, %f stays in view on the way to the middle', (x, y) => {
  const { dive, pointing, run } = diving(3.3);
  pointing.press!(x, y);
  const { direction } = dive.level.goal;
  const far = () => Math.max(...viewed(dive.place(), direction).map((v) => Math.abs(v) / VIEW));
  const start = far();
  for (let k = 0; k < 40; k++) {
    run(1 / 60);
    expect(far()).toBeLessThan(start + 0.06);
  }
  expect(far()).toBeLessThan(0.25);
});

test('a tap on the scene dives faster than leaving it alone', async () => {
  const zoomed: number[] = [];
  for (const tapped of [false, true]) {
    const { scene, end, run, warmUp } = await building('dot-atlas', createScene)();
    await warmUp();
    await run(2);
    if (tapped) {
      scene.pointing.press!(0.6, 0.5);
      scene.pointing.end!();
    }
    await run(20);
    zoomed.push(scene.dive.zoomed);
    end();
  }
  expect(zoomed[1]).toBeGreaterThan(zoomed[0] * 1.3);
});

test('a dot on an edge holds the same world in both of its faces', () => {
  for (let k = 1; k < 16; k++) {
    const direction = edge(k / 16);
    const side = vec3d.scale(vec3d.normalize(vec3d.cross(edge(0), edge(1))), 1e-7);
    const [one, other] = [vec3d.add(direction, side), vec3d.sub(direction, side)].map((v) =>
      dotNear(vec3d.normalize(v)),
    );
    expect(vec3d.distance(one.direction, other.direction)).toBeLessThan(1e-9);
    expect(one.world).toBe(other.world);
  }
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

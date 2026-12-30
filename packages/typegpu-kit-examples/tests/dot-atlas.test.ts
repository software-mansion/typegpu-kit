import { vec3d } from 'wgpu-matrix';
import { expect, test } from 'vitest';
import { createDive, DEPTH } from '../src/dot-atlas/dive.ts';
import { PACE, TOUR, VIEW } from '../src/dot-atlas/scene.ts';
import { dotNear } from '../src/dot-atlas/geodesic.ts';
import { createSteering } from '../src/dot-atlas/steering.ts';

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
    for (let k = 0; k < Math.round(time * rate); k++) update(1 / rate, PACE);
  };
  run(seconds);
  return { dive, pointing, rayAt, run };
};

test.each([30, 60, 120])('a loop of two worlds takes twice the pace at %i Hz', (rate) => {
  const { dive } = diving(PACE * 2, rate);
  expect(dive.zoomed / DEPTH).toBeCloseTo(2, 3);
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

test('a dive goes on from anywhere', () => {
  for (let k = 0; k < 60; k++) {
    const { dive, pointing, run } = diving(0.5);
    pointing.press!(0.3 + (k % 8) * 0.06, 0.3 + Math.floor(k / 8) * 0.06);
    run(4);
    expect(dive.place().eye.every(Number.isFinite)).toBe(true);
  }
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

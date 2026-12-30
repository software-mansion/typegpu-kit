import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { scope } from '@typegpu/kit';
import { afterEach, expect, it } from 'vitest';
import { createMechanism, SHOW } from '../src/night-switch/mechanism.ts';
import { createPointing } from '../src/night-switch/pointing.ts';
import { createScene } from '../src/night-switch/scene.ts';
import { createShot } from '../src/night-switch/shot.ts';
import { building } from './utils/examples.ts';

const build = building('night-switch', createScene);

const freed: (() => void)[] = [];
afterEach(() => {
  for (const free of freed.splice(0)) free();
});

/** The switch and the hand on it, without a picture. */
function switchgear() {
  const { root } = recordingRoot();
  const owned = scope(root);
  freed.push(() => owned.destroy());
  const { view } = createShot(
    owned,
    offscreenSurface(root, { width: 1280, height: 800, format: 'bgra8unorm' }),
  );
  const hits: number[] = [];
  const mechanism = createMechanism({
    hit: (_, night, latched) => latched && hits.push(night ? 1 : 0),
  });
  const pointing = createPointing({ view, mechanism, audio: { wake: () => {} } });
  const run = (seconds: number) => {
    for (let t = 0; t < seconds; t += 1 / 60) {
      mechanism.update(1 / 60, pointing.busy);
    }
  };
  /** A tap as hosts send it, on the ball where it rests by day. */
  const tap = () => {
    pointing.drag(0.36, 0.45, true);
    pointing.press();
    pointing.end();
  };
  return { mechanism, pointing, view, hits, run, tap };
}

it('shows dusk, night and day once a loop, for whoever only watches', () => {
  const { mechanism, hits, run } = switchgear();
  run(SHOW.night - 0.1);
  expect(mechanism.place).toBeCloseTo(0.5, 1);
  expect(hits).toEqual([]);
  run(SHOW.day - SHOW.night);
  expect(hits).toEqual([1]);
  run(SHOW.loop - SHOW.day);
  expect(hits).toEqual([1, 0]);
});

it('flips on a tap anywhere, the ball included, and back on the next', () => {
  const { mechanism, hits, run, tap } = switchgear();
  tap();
  run(2);
  expect(mechanism.night).toBe(1);
  tap();
  run(2);
  expect(mechanism.night).toBe(0);
  expect(hits).toEqual([1, 0]);
});

it('flips once on a tap that slips, whether hosts press before or after its stroke ends', () => {
  for (const pressLast of [false, true]) {
    const { mechanism, pointing, run } = switchgear();
    pointing.drag(0.36, 0.45, true);
    pointing.drag(0.37, 0.45, false);
    if (pressLast) pointing.end();
    pointing.press();
    if (!pressLast) pointing.end();
    run(2);
    expect(mechanism.night).toBe(1);
  }
});

it('flips on a slipping tap at the empty end, though letting go there calls the ball', () => {
  const { mechanism, pointing, run } = switchgear();
  pointing.drag(0.65, 0.45, true);
  pointing.drag(0.67, 0.45, false);
  run(0.1);
  pointing.end();
  pointing.press();
  run(2);
  expect(mechanism.night).toBe(1);
});

it('throws the ball where a flick between two frames went', () => {
  const { mechanism, pointing, run } = switchgear();
  pointing.drag(0.36, 0.45, true);
  pointing.drag(0.62, 0.45, false);
  pointing.end();
  run(2);
  expect(mechanism.night).toBe(1);
});

it('takes over from the show mid-roll, towards the side the switch has yet to reach', () => {
  const { mechanism, run, tap } = switchgear();
  run(1.5);
  expect(mechanism.show).toBeGreaterThan(0);
  tap();
  expect(mechanism.show).toBeUndefined();
  run(2);
  expect(mechanism.night).toBe(1);
});

it('holds the ball halfway without latching, and falls to the nearer stop when let go', () => {
  const { mechanism, pointing, hits, run } = switchgear();
  pointing.drag(0.36, 0.45, true);
  pointing.drag(0.52, 0.45, false);
  run(8);
  expect(mechanism.place).toBeGreaterThan(0.3);
  expect(mechanism.place).toBeLessThan(0.8);
  expect(hits).toEqual([]);
  pointing.drag(0.6, 0.45, false);
  run(1);
  pointing.end();
  run(2);
  expect(mechanism.night).toBe(1);
});

it('flips from the panel after a stroke, whatever the stroke did', () => {
  const { mechanism, pointing, run } = switchgear();
  pointing.drag(0.36, 0.45, true);
  pointing.drag(0.66, 0.45, false);
  run(1);
  pointing.end();
  run(2);
  expect(mechanism.night).toBe(1);
  pointing.flip();
  run(2);
  expect(mechanism.night).toBe(0);
});

it('stays wide when the show goes on from a night somebody made', async () => {
  const { scene, end, run, warmUp } = await build();
  await warmUp();
  await run(30, 1 / 60);
  scene.settings.actions?.['flip']?.();
  await run(60 * 3, 1 / 60);
  const { distance } = scene.view.goal;
  let nearest = distance;
  for (let i = 0; i < 60 * 3; i++) {
    await run(1, 1 / 60);
    nearest = Math.min(nearest, scene.view.goal.distance);
  }
  expect(nearest).toBeGreaterThan(distance * 0.85);
  end();
});

it('turns the view off the switch, back at once from its limits, and home without unwinding', async () => {
  const { scene, end, run, warmUp } = await build();
  await warmUp();
  const { pointing, view, settings } = scene;
  const stroke = (dx: number, dy: number) => {
    pointing.drag(0.05, 0.5, true);
    pointing.drag(0.05 + dx, 0.5 + dy, false);
    pointing.end();
  };
  settings.actions?.['flip']?.();
  await run(1);

  for (let i = 0; i < 8; i++) {
    stroke(0, 0.9);
    await run(1);
  }
  const { pitch } = view.goal;
  stroke(0, -0.1);
  await run(1);
  expect(Math.abs(view.goal.pitch - pitch)).toBeGreaterThan(0.05);

  // Four turns around, then left alone until the view has gone home
  const turn = (Math.PI * 2) / 32;
  for (let i = 0; i < 128; i++) {
    view.goal.yaw += turn;
    await run(1);
  }
  const { yaw } = view.goal;
  await run(60 * 12);
  expect(Math.abs(view.goal.yaw - yaw)).toBeLessThan(Math.PI);

  end();
});

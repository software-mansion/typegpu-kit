import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { scope } from '@typegpu/kit';
import { expect, it } from 'vitest';
import { createMechanism } from '../src/night-switch/mechanism.ts';
import { createPointing } from '../src/night-switch/pointing.ts';
import { createShot } from '../src/night-switch/shot.ts';

/** The switch and the hand on it, without a picture. */
function switchgear() {
  const { root } = recordingRoot();
  const owned = scope(root);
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
      mechanism.update(1 / 60, { performing: !pointing.busy });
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

it('takes over from the show mid-roll, towards the side the switch has yet to reach', () => {
  const { mechanism, run, tap } = switchgear();
  run(0.5);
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

it('turns the view from a stroke off the switch, and leaves the ball alone', () => {
  const { mechanism, pointing, view, run } = switchgear();
  const { yaw } = view.goal;
  pointing.drag(0.05, 0.95, true);
  pointing.drag(0.25, 0.95, false);
  run(1);
  expect(view.goal.yaw).not.toBe(yaw);
  expect(mechanism.place).toBe(0);
});

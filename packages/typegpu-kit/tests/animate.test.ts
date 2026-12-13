import { afterEach, expect, it, vi } from 'vitest';
import { watchFrames } from '../src/animate.ts';
import * as frames from '../src/frames.ts';
import { recordingRoot, steppedSchedule } from '../src/testing.ts';

afterEach(() => {
  vi.unstubAllGlobals();
});

/** The page's animation frames, run by hand, so the default schedule is the one tested. */
function handFrames() {
  const display = steppedSchedule();
  vi.stubGlobal('requestAnimationFrame', display.request);
  vi.stubGlobal('cancelAnimationFrame', display.cancel);
  return display;
}

it('runs the loop at every frame until destroyed, even from inside a frame', () => {
  const display = handFrames();
  const { root } = recordingRoot();

  const times: number[] = [];
  const loop = frames.create(root, ({ time }) => {
    times.push(time);
    if (time >= 0.125) animation.destroy();
  });
  const animation = frames.animate(loop);

  display.step(500, 562.5, 625, 687.5);

  expect(times).toEqual([0, 0.0625, 0.125]);
  expect(display.waiting).toBe(false);
  expect(loop.run(3)).toBe(true);
});

it('stops at a destroyed loop, and keeps running a loop of its own that returns nothing', () => {
  const { root } = recordingRoot();
  const loop = frames.create(root, () => {});
  const display = steppedSchedule();
  frames.animate(loop, { schedule: display });
  const runs = vi.fn();
  const own = steppedSchedule();
  frames.animate({ run: runs }, { schedule: own });

  display.step(0);
  loop.destroy();
  display.step(16);
  own.step(0, 16, 32);

  expect(display.waiting).toBe(false);
  expect(runs).toHaveBeenCalledTimes(3);
  expect(own.waiting).toBe(true);
});

it('adds at most maxDt a frame, a tenth of a second by default', () => {
  const display = handFrames();
  const { root } = recordingRoot();

  const seen: number[] = [];
  const loop = frames.create(root, ({ dt }) => seen.push(dt));
  const animation = frames.animate(loop);
  display.step(0, 62.5, 60_000);
  animation.destroy();

  const capped: number[] = [];
  const other = frames.create(root, ({ dt }) => capped.push(dt));
  frames.animate(other, { maxDt: 0.25 });
  display.step(1000, 1125, 5000);

  expect(seen.slice(0, 2)).toEqual([0, 0.0625]);
  expect(seen[2]).toBeCloseTo(0.1);
  expect(capped).toEqual([0, 0.125, 0.25]);
});

it('runs no frames while the surface is paused, and leaves the pause out of the time', () => {
  const display = handFrames();
  const { root } = recordingRoot();
  const surface = { paused: false };

  const seen: [number, number][] = [];
  const loop = frames.create(root, ({ time, dt }) => seen.push([time, dt]));
  const animation = frames.animate(loop, { surface });

  display.step(1000, 1062.5);
  surface.paused = true;
  display.step(2000, 60_000);
  surface.paused = false;
  display.step(61_000, 61_062.5);

  expect(seen).toEqual([
    [0, 0],
    [0.0625, 0.0625],
    [0.0625, 0],
    [0.125, 0.0625],
  ]);

  animation.destroy();
  expect(display.waiting).toBe(false);
});

it('keeps time nondecreasing for a loop animated again', () => {
  const display = handFrames();
  const { root } = recordingRoot();

  const times: number[] = [];
  const loop = frames.create(root, ({ time }) => times.push(time));
  const first = frames.animate(loop, { maxDt: 0.25 });
  display.step(1000, 1062.5, 9000);
  first.destroy();

  frames.animate(loop);
  display.step(20_000);

  // The second animation starts where the loop stopped, without the gap between them.
  expect(times).toEqual([0, 0.0625, 0.3125, 0.3125]);
});

/** The times, in milliseconds to a tenth, of the frames a loop of its own ran. */
function ran(run: ReturnType<typeof vi.fn>) {
  return run.mock.calls.map(([seconds]) => Math.round((seconds as number) * 10_000) / 10);
}

it('caps the rate on a steady beat through jitter, and restarts the beat after a stall', () => {
  const display = steppedSchedule();
  const run = vi.fn();
  frames.animate({ run }, { schedule: display, maxRate: () => 60, maxDt: Infinity });

  // 120 Hz, 1.5 ms late, on time, 1.5 ms early, on time, starting late
  display.step(1001.5, 1008.3, 1015.2, 1025, 1034.8, 1041.7, 1048.5, 1058.3, 1068.2, 1075);
  // A stall that ends off the old beat
  display.step(1507, 1516.7, 1523.7);

  expect(ran(run)).toEqual([1001.5, 1015.2, 1034.8, 1048.5, 1068.2, 1507, 1523.7]);
});

it('runs every refresh of a jittery display at its own rate', () => {
  const display = steppedSchedule();
  const run = vi.fn();
  frames.animate({ run }, { schedule: display, maxRate: () => 60, maxDt: Infinity });

  const refreshes = [1001.5, 1016.7, 1031.8, 1050, 1068.2, 1083.3, 1098.5];
  display.step(...refreshes);

  expect(ran(run)).toEqual(refreshes);
});

it('reads maxRate at each refresh, and runs every refresh for a rate of 0', () => {
  const display = steppedSchedule();
  const run = vi.fn();
  let rate = 60;
  frames.animate({ run }, { schedule: display, maxRate: () => rate, maxDt: Infinity });

  display.step(1000, 1008.3, 1016.7);
  rate = 120;
  display.step(1025, 1033.3, 1041.7);
  rate = 30;
  display.step(1050, 1058.3, 1066.7, 1075);
  rate = 0;
  display.step(1083.3, 1091.7);

  expect(ran(run)).toEqual([1000, 1016.7, 1025, 1033.3, 1041.7, 1075, 1083.3, 1091.7]);
});

it('ends the animation at a frame that throws, rethrowing without onError', () => {
  const display = handFrames();
  const { root } = recordingRoot();

  const failure = new Error('lost');
  const loop = frames.create(root, () => {
    throw failure;
  });

  const onError = vi.fn();
  frames.animate(loop, { onError });
  display.step(0);

  expect(onError).toHaveBeenCalledExactlyOnceWith(failure);
  expect(display.waiting).toBe(false);

  frames.animate(loop);
  expect(() => display.step(16)).toThrow(failure);
  expect(display.waiting).toBe(false);
});

it('takes frames from the schedule it is given', () => {
  let requested: ((milliseconds: number) => void) | undefined;
  const schedule = {
    request: vi.fn((callback: (milliseconds: number) => void) => {
      requested = callback;
      return 7;
    }),
    cancel: vi.fn(),
  };
  vi.stubGlobal('requestAnimationFrame', () => {
    throw new Error('The default schedule ran.');
  });

  const { root } = recordingRoot();
  const times: number[] = [];
  const loop = frames.create(root, ({ time }) => times.push(time));
  const animation = frames.animate(loop, { schedule });

  requested?.(1000);
  requested?.(1062.5);
  animation.destroy();

  expect(times).toEqual([0, 0.0625]);
  expect(schedule.cancel).toHaveBeenCalledWith(7);
});

it('runs each unpaused frame through a profiler’s watch, which still lets errors stop it', () => {
  const display = steppedSchedule();
  const { root } = recordingRoot();
  const watched: number[] = [];
  watchFrames((milliseconds, run) => {
    watched.push(milliseconds);
    run(milliseconds);
  });

  try {
    const times: number[] = [];
    const surface = { paused: false };
    const errors: unknown[] = [];
    const loop = frames.create(root, ({ time }) => {
      if (time > 0.1) throw new Error('broken frame');
      times.push(time);
    });
    frames.animate(loop, { schedule: display, surface, onError: (error) => errors.push(error) });

    display.step(100, 150);
    surface.paused = true;
    display.step(200);
    surface.paused = false;
    display.step(300, 400);

    expect(watched).toEqual([100, 150, 300, 400]);
    expect(times.map((time) => Math.round(time * 100) / 100)).toEqual([0, 0.05, 0.05]);
    expect(errors).toEqual([new Error('broken frame')]);
  } finally {
    watchFrames(undefined);
  }
});

it('lets a watch run several frames in one, and adds no time when the display falls behind', () => {
  const display = steppedSchedule();
  const { root } = recordingRoot();
  // As a measurement does, run three frames 10 ms apart in the first display frame
  watchFrames((milliseconds, run) => {
    for (let i = 0; i < 3; i++) run(milliseconds + i * 10);
    watchFrames(undefined);
  });

  try {
    const times: number[] = [];
    const loop = frames.create(root, ({ time }) => times.push(Math.round(time * 1000)));
    frames.animate(loop, { schedule: display });

    // The display's next frame comes before the last frame run ahead, so it adds no time
    display.step(100, 110, 126);
    expect(times).toEqual([0, 10, 20, 20, 36]);
  } finally {
    watchFrames(undefined);
  }
});

it('stops after a view callback fails and keeps the completed tick', () => {
  const schedule = steppedSchedule();
  const failure = new Error('callback');
  const onError = vi.fn();
  const loop = frames.create(recordingRoot().root, (frame) => {
    frame.with({ dt: 0 }).afterSubmit(() => {
      throw failure;
    });
  });
  frames.animate(loop, { schedule, onError });
  schedule.step(1000);
  expect(loop.seconds).toBe(1);
  expect(onError).toHaveBeenCalledExactlyOnceWith(failure);
  expect(schedule.waiting).toBe(false);
});

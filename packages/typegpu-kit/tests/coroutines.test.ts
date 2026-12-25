import { describe, expect, it } from 'vitest';
import * as coroutines from '../src/coroutines.ts';
import { nextFrame, seconds, until, when } from '../src/coroutines.ts';

/** Starts `routine` and returns the seconds after which it wrote each of `log`'s lines. */
function timed(
  fps: number,
  length: number,
  routine: (note: (line: string) => void) => coroutines.Routine,
) {
  const scheduler = coroutines.create();
  const log: [string, number][] = [];
  let now = 0;
  scheduler.start(routine((line) => log.push([line, now])));
  scheduler.run(0);
  for (let frame = 1; frame <= length * fps; frame++) {
    now = frame / fps;
    scheduler.run(1 / fps);
  }
  return log;
}

function* beats(note: (line: string) => void) {
  for (let beat = 1; beat <= 20; beat++) {
    yield* seconds(0.1);
    note(`${beat}`);
  }
}

function* pick() {
  return yield* until(Promise.resolve(7));
}

function* broken() {
  yield* nextFrame();
  throw new Error('broken');
}

describe('coroutines', () => {
  it('keep time through waits in a row at any frame rate, several in a slow frame', () => {
    for (const fps of [7, 24, 30, 60, 144]) {
      const log = timed(fps, 2.2, beats);
      expect(log).toHaveLength(20);
      log.forEach(([, at], i) => {
        expect(at).toBeGreaterThan((i + 1) * 0.1 - 1e-5);
        expect(at).toBeLessThan((i + 1) * 0.1 + 1 / fps);
      });
    }
  });

  it('ramps from the time left over to exactly 1, and waits a run for 0 seconds', () => {
    const seen: number[] = [];
    const scheduler = coroutines.create();
    function* ramps() {
      yield* seconds(0.25);
      yield* seconds(0.5, (t) => seen.push(t));
      for (;;) {
        yield* seconds(0);
        seen.push(2);
      }
    }
    scheduler.start(ramps());
    scheduler.run(0);
    for (let i = 0; i < 6; i++) scheduler.run(0.2);
    [0.3, 0.7, 1, 2, 2].forEach((t, i) => expect(seen[i]).toBeCloseTo(t));
    expect(seen).toHaveLength(5);

    // Frame times that sum to a hair under the wait before it
    seen.length = 0;
    scheduler.start(ramps());
    for (let i = 0; i < 40; i++) scheduler.run(1 / 120);
    expect(Math.min(...seen)).toBe(0);
  });

  it('waits on conditions, promises and other coroutines, and hands results back', async () => {
    const scheduler = coroutines.create();
    const log: unknown[] = [];
    let open = false;
    function* game() {
      log.push(yield* nextFrame());
      yield* when(() => open);
      log.push(yield* pick());
      const beside = scheduler.start(seconds(0.5));
      yield* when(() => beside.done);
      log.push('beside');
      try {
        yield* until(Promise.reject(new Error('lost')));
      } catch (error) {
        log.push((error as Error).message);
      }
    }
    const main = scheduler.start(game());
    const step = async (dt = 0.25) => {
      scheduler.run(dt);
      await Promise.resolve();
      await Promise.resolve();
    };
    await step();
    expect(log).toEqual([]);
    await step(0.125);
    await step();
    expect(log).toEqual([0.125]);
    open = true;
    for (let i = 0; i < 8; i++) await step();
    expect(log).toEqual([0.125, 7, 'beside', 'lost']);
    expect([main.done, scheduler.size]).toEqual([true, 0]);
  });

  it('cancels with its finally blocks, from outside, from itself and with the scheduler', () => {
    const scheduler = coroutines.create();
    const log: string[] = [];
    let self: coroutines.Coroutine | undefined;
    function* held(name: string) {
      const inner = scheduler.start(seconds(9));
      try {
        yield* nextFrame();
        if (name === 'self') self!.cancel();
        yield* seconds(9);
        log.push('never');
      } finally {
        inner.cancel();
        self?.cancel();
        log.push(name);
      }
    }
    const outside = scheduler.start(held('outside'));
    scheduler.run(0);
    scheduler.run(0);
    outside.cancel();
    outside.cancel();
    expect(log).toEqual(['outside']);
    self = scheduler.start(held('self'));
    scheduler.run(0);
    scheduler.run(0);
    expect(log).toEqual(['outside', 'self']);
    expect([self.done, scheduler.size]).toEqual([true, 0]);
    scheduler.start(held('all'));
    scheduler.run(0);
    scheduler.destroy();
    expect([log.at(-1), scheduler.size]).toEqual(['all', 0]);
  });

  it('lets an error out of run, dropping the coroutine that threw', () => {
    const scheduler = coroutines.create();
    scheduler.start(broken());
    scheduler.start(seconds(9));
    scheduler.run(0);
    expect(() => scheduler.run(0)).toThrow('broken');
    expect(scheduler.size).toBe(1);
    expect(() => scheduler.run(0)).not.toThrow();
    scheduler.start(seconds(NaN));
    expect(() => scheduler.run(0)).toThrow(/finite duration/);
  });
});

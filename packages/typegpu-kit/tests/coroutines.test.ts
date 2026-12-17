import { describe, expect, expectTypeOf, it } from 'vitest';
import { type Frame } from '../src/frames.ts';
import * as coroutines from '../src/coroutines.ts';
import type { Coroutine, Wait } from '../src/coroutines.ts';
import { frames } from '../src/index.ts';
import { recordingRoot } from '../src/testing.ts';

function setup(options?: coroutines.Options, times?: number[]) {
  const { root, log } = recordingRoot();
  const errors: unknown[] = [];
  const scheduler = coroutines.create({ onError: (e) => errors.push(e), ...options });
  const timeline: string[] = [];
  let index = -1;
  const loop = frames.create(root, (frame) => {
    index = frame.index;
    scheduler.run(frame);
    frame.encoder.beginComputePass().end();
  });
  let next = 0;
  return {
    scheduler,
    log,
    errors,
    timeline,
    note: (text: string) => timeline.push(`${index}: ${text}`),
    caught: (error: unknown) => timeline.push(`${index}: ${(error as Error).message}`),
    step(count = 1) {
      for (let i = 0; i < count; i++) loop.run(times?.[next++] ?? next++ / 60);
    },
  };
}

function* broken(atOnce = false) {
  if (!atOnce) yield* coroutines.nextFrame;
  throw new Error('broken');
}

function* held(note: (text: string) => void, name: string) {
  try {
    yield* coroutines.deferred<never>();
  } finally {
    note(`${name} stopped`);
  }
}

/** A wait that throws in `begin`, or in `ready` after the first frame, from frozen members. */
const failing = (where: 'begin' | 'ready'): Wait<number> =>
  coroutines.wait(
    Object.freeze({
      begin() {
        if (where === 'begin') throw new Error('begin failed');
      },
      ready(frame: Frame) {
        if (frame.index > 0) throw new Error('ready failed');
        return false;
      },
      value: () => 1,
    }),
  );

describe('coroutines.create', () => {
  it('resumes waits at the right frames, joins children and settled promises', async () => {
    const { scheduler, timeline, note, caught, step } = setup();
    let resolve!: (value: number) => void;
    const answer = new Promise<number>((settle) => (resolve = settle));
    function* child() {
      note('child started');
      yield* coroutines.frames(2);
      return 42;
    }
    function* timed() {
      note(`next frame ${(yield* coroutines.nextFrame).index}`);
      const value = yield* scheduler.start(child());
      expectTypeOf(value).toEqualTypeOf<number>();
      note(`joined ${value}`);
      yield* coroutines.seconds(0.05);
      note('0.05 s later');
      note(`got ${yield* coroutines.until(answer)}`);
      try {
        yield* coroutines.until(Promise.reject(new Error('refused')));
      } catch (error) {
        caught(error);
      }
      return 'done';
    }
    const coroutine = scheduler.start(timed());
    expectTypeOf(coroutine).toEqualTypeOf<Coroutine<string>>();
    step(8);
    resolve(7);
    for (let i = 0; i < 2; i++) {
      await Promise.resolve();
      step();
    }
    expect(timeline).toEqual([
      '1: next frame 1',
      '1: child started',
      '3: joined 42',
      '6: 0.05 s later',
      '8: got 7',
      '9: refused',
    ]);
    expect([coroutine.status, coroutine.result, scheduler.size]).toEqual(['done', 'done', 0]);
  });

  it('counts seconds on the clock it is given, resuming when the time lands on the end', () => {
    let simulated = 0;
    const paused = setup({ time: () => simulated });
    paused.scheduler.start(
      (function* () {
        yield* coroutines.seconds(1);
        paused.note('rang');
      })(),
    );
    paused.step();
    simulated = 0.5;
    paused.step(100); // frame time runs on while the simulation stays paused
    simulated = 1;
    paused.step();
    expect(paused.timeline).toEqual(['101: rang']);

    const exact = setup({}, [0, 0.1, 0.2, 0.3, 0.4]);
    exact.scheduler.start(
      (function* () {
        yield* coroutines.nextFrame;
        exact.note(`${(yield* coroutines.seconds(0.2)).time}`);
      })(),
    );
    exact.step(5);
    expect(exact.timeline).toEqual(['3: 0.3']); // 0.3 - 0.1 rounds just below 0.2
  });

  it('fails a throwing coroutine alone, or at its joiner, and keeps rendering', () => {
    const { scheduler, log, errors, timeline, note, caught, step } = setup();
    const request = coroutines.deferred<number>();
    function* joiner() {
      for (const joined of [
        () => scheduler.start(broken(true)),
        () =>
          scheduler.start(
            (function* () {
              yield* request;
            })(),
          ),
        () => scheduler.start(broken()),
      ]) {
        try {
          yield* joined();
        } catch (error) {
          caught(error);
        }
      }
    }
    function* catching(where: 'begin' | 'ready') {
      try {
        yield* failing(where);
      } catch (error) {
        caught(error);
      }
    }
    function* healthy() {
      for (let i = 0; i < 3; i++) {
        yield* coroutines.nextFrame;
        note('healthy');
      }
    }
    const failed = scheduler.start(broken());
    scheduler.start(joiner());
    scheduler.start(catching('begin'));
    scheduler.start(catching('ready'));
    scheduler.start(healthy());
    const bad = scheduler.start(
      // @ts-expect-error bare yields are not waits
      (function* () {
        yield 1;
      })(),
    );
    step();
    request.reject(new Error('device lost'));
    step(3);
    expect(timeline).toEqual([
      '0: broken',
      '0: begin failed',
      '1: ready failed',
      '1: healthy',
      '1: device lost',
      '2: healthy',
      '2: broken',
      '3: healthy',
    ]);
    expect([failed.status, bad.status, log.submissions]).toEqual(['failed', 'failed', 4]);
    expect(errors).toEqual([bad.error, new Error('broken')]);
    expect(bad.error).toBeInstanceOf(TypeError);
  });

  it('cancels with finally blocks, using disposals, leaving its wait and joiner errors', () => {
    const { scheduler, timeline, note, caught, step } = setup();
    const request = coroutines.wait({ ready: () => false, leave: () => note('left') });
    function* scoped() {
      using scope = new DisposableStack();
      scope.defer(() => note('resource freed'));
      try {
        expectTypeOf(yield* request).toEqualTypeOf<Frame>();
      } finally {
        note('finally');
      }
    }
    const coroutine = scheduler.start(scoped());
    scheduler.start(
      (function* () {
        try {
          yield* coroutine;
        } catch (error) {
          caught(error);
        }
      })(),
    );
    step();
    coroutine.cancel();
    step();
    expect(timeline).toEqual([
      '0: left',
      '0: finally',
      '0: resource freed',
      '1: The coroutine being waited on was cancelled.',
    ]);
  });

  it('cancels children after their owner returns or fails, and before it on cancel or destroy', () => {
    const { scheduler, errors, timeline, note, step } = setup();
    function* owner(name: string, end: 'return' | 'fail' | 'hold', nested = false) {
      try {
        scheduler.child(nested ? owner(`${name} child`, 'hold') : held(note, `${name} child`));
        if (end === 'hold') yield* coroutines.deferred<never>();
        else yield* end === 'fail' ? broken() : coroutines.nextFrame;
      } finally {
        note(`${name} stopped`);
      }
    }
    expect(() => scheduler.child(held(note, 'orphan'))).toThrow('use start()');
    const background = scheduler.start(held(note, 'background'));
    scheduler.start(owner('scene', 'return'));
    scheduler.start(owner('crashing', 'fail'));
    const menu = scheduler.start(owner('menu', 'hold'));
    scheduler.start(owner('game', 'hold', true));
    step(3);
    expect([errors.length, background.status]).toEqual([1, 'running']);
    menu.cancel();
    scheduler.destroy();
    const late = scheduler.start(held(note, 'late'));
    step();
    expect(timeline).toEqual([
      '1: scene stopped',
      '1: scene child stopped',
      '1: crashing stopped',
      '1: crashing child stopped',
      '2: menu child stopped',
      '2: menu stopped',
      '2: background stopped',
      '2: game child child stopped',
      '2: game child stopped',
      '2: game stopped',
    ]);
    expect([late.status, scheduler.size]).toEqual(['cancelled', 0]);
  });

  it('leaves joined coroutines it did not own running when a waiter is cancelled', () => {
    const { scheduler, timeline, note, step } = setup();
    const compiled = coroutines.deferred<string>();
    let warm: Coroutine<string> | undefined;
    const reveal = scheduler.start(
      (function* () {
        yield* warm!;
        note('revealed');
      })(),
    );
    warm = scheduler.start(
      (function* () {
        return yield* compiled;
      })(),
    );
    scheduler.start(
      (function* () {
        note(`ready: ${yield* warm!}`);
      })(),
    );
    step();
    reveal.cancel();
    compiled.resolve('pipelines');
    step();
    expect(warm.status).toBe('done');
    expect(timeline).toEqual(['1: ready: pipelines']);
  });

  it('reports a yield* in a finally block while cancelling, and runs the cleanup around it', () => {
    const { scheduler, errors, timeline, note, step } = setup();
    function* tidy() {
      using scope = new DisposableStack();
      scope.defer(() => note('resource freed'));
      try {
        try {
          yield* coroutines.nextFrame;
        } finally {
          yield* coroutines.nextFrame;
          note('not reached');
        }
      } finally {
        note('outer finally');
      }
    }
    const coroutine = scheduler.start(tidy());
    step();
    coroutine.cancel();
    expect(timeline).toEqual(['0: outer finally', '0: resource freed']);
    expect(errors).toEqual([
      expect.objectContaining({ message: expect.stringContaining('yielded in a finally block') }),
    ]);
  });

  it('rejects waits that would never resume', () => {
    for (const make of [
      () => coroutines.seconds(Number.NaN),
      () => coroutines.seconds(Infinity),
      () => coroutines.frames(-1),
      () => coroutines.frames(1.5),
      () => coroutines.budget(Number.NaN),
    ])
      expect(make).toThrow(RangeError);
  });

  it.each([
    ['ready', 0, 'ready,left,finally'],
    ['ready', 1, 'ready,left,finally'],
    ['value', 0, 'ready,value,finally'],
    ['value', 1, 'ready,value,finally'],
  ] as const)(
    "stops at a cancel from its wait's %s in frame %i, leaving the wait only before it completes",
    (from, at, expected) => {
      const { scheduler, step } = setup();
      const events: string[] = [];
      const cancelling = coroutines.wait({
        ready(frame) {
          if (frame.index < at) return false;
          events.push('ready');
          if (from === 'ready') coroutine.cancel();
          return true;
        },
        value(frame) {
          events.push('value');
          if (from === 'value') coroutine.cancel();
          return frame;
        },
        leave: () => events.push('left'),
      });
      const coroutine = scheduler.start(
        (function* () {
          try {
            yield* cancelling;
            events.push('resumed');
          } finally {
            events.push('finally');
          }
        })(),
      );
      step(2);
      expect([events.join(), coroutine.status]).toEqual([expected, 'cancelled']);
    },
  );

  it('throws at a join that closes a cycle, so its coroutines can still finish', () => {
    const { scheduler, timeline, note, caught, step } = setup();
    function* first(): Generator<Wait<unknown>, void> {
      yield* second;
      note('first done');
    }
    function* waitsOnFirst(): Generator<Wait<unknown>, void> {
      yield* coroutines.nextFrame;
      try {
        yield* one;
      } catch (error) {
        caught(error);
      }
    }
    function* selfish(): Generator<Wait<unknown>, void> {
      try {
        yield* alone;
      } catch (error) {
        caught(error);
      }
    }
    const one = scheduler.start(first());
    const second = scheduler.start(waitsOnFirst());
    const alone = scheduler.start(selfish());
    step(2);
    expect(timeline).toEqual([
      '0: A coroutine yielded itself, so it would wait forever.',
      '1: A coroutine joined one that waits on it through a cycle of 2 coroutines, so none of them could finish.',
      '1: first done',
    ]);
    expect(scheduler.size).toBe(0);
  });

  it('spreads work over frames with a budget measured by the clock it is given', () => {
    let clock = 0;
    const { scheduler, timeline, note, step } = setup({ now: () => clock });
    const resumedAt: number[] = [];
    function* work(name: string, ms: number) {
      const slice = coroutines.budget(ms);
      for (let i = 0; i < 5; i++) {
        note(`${name} ${i}`);
        if (ms === 2) clock += 0.75;
        yield* slice;
      }
      yield* coroutines.wait({
        ready(_frame, since) {
          resumedAt.push(since.resumedAt);
          return false;
        },
      });
    }
    scheduler.start(work('sliced', 0));
    scheduler.start(work('measured', 2));
    step(2);
    expect(timeline).toEqual([
      '0: sliced 0',
      '0: measured 0',
      '0: measured 1',
      '0: measured 2',
      '1: sliced 1',
      '1: measured 3',
      '1: measured 4',
    ]);
    expect(resumedAt).toEqual([2.25]);
  });
});

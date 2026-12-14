import type { TgpuCommandEncoder } from 'typegpu';
import { describe, expect, it, vi } from 'vitest';
import * as frames from '../src/frames.ts';
import type { Frame, LoopFrame } from '../src/frames.ts';
import { recordingRoot } from '../src/testing.ts';

const refuses = (frame: LoopFrame) => {
  const uses = [
    () => frame.encoder,
    () => frame.submit(),
    () => frame.onSettle(() => {}),
    () => frame.afterSubmit(() => {}),
  ];
  for (const use of uses) expect(use).toThrow('while its frame is recording');
};

describe('frames.create', () => {
  it('submits one encoder per frame that reads it, and advances the clock on idle ones too', () => {
    const { root, log } = recordingRoot();
    const seen: Pick<Frame, 'time' | 'dt' | 'index'>[] = [];
    const loop = frames.create(root, (frame) => {
      seen.push({ time: frame.time, dt: frame.dt, index: frame.index });
      if (frame.index !== 1) frame.encoder.beginComputePass().end();
    });

    for (const time of [10, 10.5, 11.25]) expect(loop.run(time)).toBe(true);

    expect(log.submissions).toBe(2);
    expect(seen).toEqual([
      { time: 0, dt: 0, index: 0 },
      { time: 0.5, dt: 0.5, index: 1 },
      { time: 1.25, dt: 0.75, index: 2 },
    ]);
  });

  it('rejects nested frames and time running backwards', () => {
    const { root } = recordingRoot();
    const loop = frames.create(root, () => {
      expect(() => loop.run(3)).toThrow('inside another frame');
    });
    loop.run(2);
    expect(() => loop.run(1)).toThrow(RangeError);
    expect(() => loop.run(Number.NaN)).toThrow(RangeError);
  });

  it.each<[string, (encoder: TgpuCommandEncoder) => unknown]>([
    ['synchronous', () => Promise.resolve()],
    [
      'record failed',
      () => {
        throw new Error('record failed');
      },
    ],
    [
      'submit failed',
      (encoder) => {
        vi.spyOn(encoder, 'submit').mockImplementation(() => {
          throw new Error('submit failed');
        });
      },
    ],
  ])('discards a frame that throws “%s”, then counts the next one', (message, fail) => {
    const { root, log } = recordingRoot();
    const calls: string[] = [];
    let failing = true;
    const loop = frames.create(root, (frame) => {
      frame.onSettle((outcome) => calls.push(`${frame.index} ${outcome}`));
      frame.afterSubmit(() => calls.push('finished'));
      const { encoder } = frame;
      if (failing) return fail(encoder) as void;
    });

    expect(() => loop.run(0)).toThrow(message);
    expect([calls, loop.seconds, log.submissions]).toEqual([['0 discarded'], undefined, 0]);
    failing = false;
    expect(loop.run(1)).toBe(true);
    expect(calls).toEqual(['0 discarded', '0 submitted', 'finished']);
  });

  it('submits nothing once destroyed in a recorder, but counts a frame whose hook destroys it', () => {
    const { root, log } = recordingRoot();
    const settled = vi.fn();
    const recorded = frames.create(root, (frame) => {
      frame.onSettle(settled);
      void frame.encoder;
      recorded.destroy();
    });
    expect([recorded.run(0), recorded.run(1), log.submissions]).toEqual([false, false, 0]);
    expect(settled.mock.calls).toEqual([['discarded']]);

    const sent = frames.create(root, (frame) => frame.onSettle(() => sent.destroy()));
    expect([sent.run(0), sent.seconds, sent.run(1)]).toEqual([true, 0, false]);
  });

  it('throws what a settling hook throws, beside the recorder’s own error', () => {
    const loop = frames.create(recordingRoot().root, (frame) => {
      frame.onSettle(() => {
        throw new Error('hook');
      });
      throw new Error('recorder');
    });
    expect(() => loop.run(0)).toThrow(
      expect.objectContaining({ errors: [new Error('recorder'), new Error('hook')] }),
    );
  });

  it('runs every after-submit callback after the last submit before rethrowing, and still counts', () => {
    const { root, log } = recordingRoot();
    const calls: string[] = [];
    const loop = frames.create(root, (frame) => {
      if (frame.index > 0) return;
      for (const name of ['first', 'second']) {
        frame.afterSubmit(() => {
          calls.push(`${name} ${log.submissions}`);
          throw new Error(name);
        });
      }
      frame.encoder.beginComputePass().end();
      frame.submit();
      frame.encoder.beginComputePass().end();
    });

    expect(() => loop.run(0)).toThrow(AggregateError);
    expect(loop.run(1)).toBe(true);
    expect(calls).toEqual(['first 2', 'second 2']);
  });
});

describe('frame.submit', () => {
  it('sends what is recorded so far into a fresh encoder, and keeps it when the frame fails', () => {
    const { root, log } = recordingRoot();
    const calls: string[] = [];
    let fail = true;
    const loop = frames.create(root, (frame) => {
      const first = frame.encoder;
      first.beginComputePass().end();
      frame.onSettle((outcome) => calls.push(`first ${outcome}`));
      frame.submit();
      if (!fail) return; // no empty command buffer follows
      expect(frame.encoder).not.toBe(first);
      frame.onSettle((outcome) => calls.push(`second ${outcome}`));
      throw new Error('recording failed');
    });

    expect(() => loop.run(0)).toThrow('recording failed');
    expect(calls).toEqual(['first submitted', 'second discarded']);
    fail = false;
    loop.run(0);
    expect(log.events).toEqual([0, 1].flatMap(() => ['begin-compute', 'end-compute', 'submit']));
  });

  it('refuses a kept frame and calls from a settling hook', () => {
    const { root, log } = recordingRoot();
    const kept: LoopFrame[] = [];
    const loop = frames.create(root, (frame) => {
      kept.forEach(refuses);
      kept.push(frame);
      frame.onSettle(() => refuses(frame));
    });
    loop.run(0);
    loop.run(1);
    expect(log.submissions).toBe(0);
  });
});

it('settles a bare encoder immediately and delegates a frame to its batch', () => {
  const { root } = recordingRoot();
  const encoder = root.createCommandEncoder();
  const settled = vi.fn();
  expect(frames.encoderOf(encoder)).toBe(encoder);
  frames.onSettle(encoder, settled);
  frames
    .create(root, (frame) => {
      frames.onSettle(frame, settled);
      expect(settled.mock.calls).toEqual([['submitted']]);
      frame.afterSubmit(() => settled('idle'));
    })
    .run(0);
  expect(settled.mock.calls).toEqual([['submitted'], ['discarded'], ['idle']]);
});

describe('frames.manual', () => {
  it('counts only successful ticks and never submits the borrowed encoder', () => {
    const { root, log } = recordingRoot();
    const host = frames.manual();
    const seen: string[] = [];
    const run = (now: number, outcome: frames.Outcome) => {
      const encoder = root.createCommandEncoder();
      const f = host.begin(encoder, now);
      expect('submit' in f).toBe(false);
      const view = f.with({ dt: 1 }).with({ dt: 2 });
      expect(frames.identityOf(view)).toBe(f);
      expect(frames.encoderOf(view)).toBe(encoder);
      expect(view.dt).toBe(2);
      view.onSettle((result) => seen.push(result));
      f.afterSubmit(() => seen.push('finished'));
      host.settle(f, outcome);
      return [f.time, f.dt, f.index];
    };
    expect(run(2, 'discarded')).toEqual([0, 0, 0]);
    expect(run(3, 'submitted')).toEqual([0, 0, 0]);
    expect(run(4, 'discarded')).toEqual([1, 1, 1]);
    expect(run(5, 'submitted')).toEqual([2, 2, 1]);
    expect(seen).toEqual([
      'discarded',
      'submitted',
      'finished',
      'discarded',
      'submitted',
      'finished',
    ]);
    expect(log.submissions).toBe(0);
    for (const time of [4, Infinity, NaN]) expect(() => run(time, 'submitted')).toThrow(RangeError);
  });

  it('rejects overlap, foreign frames, views, reentry and stale frames', () => {
    const { root } = recordingRoot();
    const host = frames.manual();
    const begin = () => host.begin(root.createCommandEncoder(), 0);
    const frame = begin();
    const view = frame.with({ dt: 0 });
    for (const dt of [-1, NaN, Infinity]) expect(() => view.with({ dt })).toThrow(RangeError);
    expect(begin).toThrow('overlap');
    expect(() => host.settle(view, 'submitted')).toThrow('closed');
    frames
      .create(root, (other) => {
        expect(() => host.settle(other, 'submitted')).toThrow('foreign');
      })
      .run(0);
    const closed = () => {
      expect(() => host.settle(frame, 'submitted')).toThrow('closed');
      for (const f of [frame, view]) {
        expect(() => f.encoder).toThrow('closed');
        expect(() => f.onSettle(vi.fn())).toThrow('closed');
        expect(() => f.afterSubmit(vi.fn())).toThrow('closed');
        expect(() => f.with({ dt: 1 })).toThrow('closed');
      }
    };
    const reenter = vi.fn(() => {
      closed();
      expect(begin).toThrow('overlap');
    });
    frame.onSettle(reenter);
    view.afterSubmit(reenter);
    host.settle(frame, 'submitted');
    expect(reenter).toHaveBeenCalledTimes(2);
    closed();
    const next = begin();
    closed();
    host.settle(next, 'discarded');
  });

  it('drains both queues in order, advances time and aggregates multiple errors', () => {
    const { root } = recordingRoot();
    const host = frames.manual();
    const f = host.begin(root.createCommandEncoder(), 10);
    const first = new Error('first');
    const last = new Error('last');
    const seen: number[] = [];
    f.afterSubmit(() => {
      seen.push(3);
      throw last;
    });
    f.onSettle(() => {
      seen.push(1);
      throw first;
    });
    f.with({ dt: 0 }).onSettle(() => seen.push(2));
    f.afterSubmit(() => seen.push(4));
    let thrown: unknown;
    try {
      host.settle(f, 'submitted');
    } catch (error) {
      thrown = error;
    }
    expect(thrown).toBeInstanceOf(AggregateError);
    expect((thrown as AggregateError).errors).toEqual([first, last]);
    expect(seen).toEqual([1, 2, 3, 4]);
    const next = host.begin(root.createCommandEncoder(), 11);
    expect([next.time, next.dt, next.index]).toEqual([1, 1, 1]);
    next.onSettle(() => {
      throw first;
    });
    expect(() => host.settle(next, 'discarded')).toThrow(first);
  });
});

it('guards uploads across passes and views until the encoder changes', () => {
  const { root, log } = recordingRoot();
  const guard = frames.uploadGuard('duplicate');
  const host = frames.manual();
  const manual = host.begin(root.createCommandEncoder(), 0);
  const a = manual.encoder.beginComputePass();
  guard(true, a, manual.encoder);
  a.end();
  const b = manual.encoder.beginComputePass();
  expect(() => guard(true, b, manual.with({ dt: 0 }).encoder)).toThrow('duplicate');
  b.end();
  host.settle(manual, 'discarded');
  const seen: string[] = [];
  frames
    .create(root, (f) => {
      const v = f.with({ dt: 0 });
      expect(frames.identityOf(v)).toBe(f);
      const before = v.encoder;
      const pass = before.beginComputePass();
      guard(true, pass);
      pass.end();
      frames
        .create(root, (inner) => {
          expect(() => guard(true, undefined, inner.encoder)).not.toThrow();
        })
        .run(0);
      expect(() => guard(true)).toThrow('duplicate');
      v.onSettle((outcome) => seen.push(outcome));
      v.afterSubmit(() => seen.push('tick'));
      v.submit();
      expect(f.encoder).not.toBe(before);
      expect(() => guard(true)).not.toThrow();
      f.onSettle((outcome) => seen.push(outcome));
    })
    .run(0);
  expect(seen).toEqual(['submitted', 'submitted', 'tick']);
  expect(log.submissions).toBe(3);
});

it('keeps the original submission failure first when cleanup also fails', () => {
  const { root } = recordingRoot();
  const original = new Error('submit');
  const cleanup = new Error('cleanup');
  const after = vi.fn();
  const settled = vi.fn();
  const loop = frames.create(root, (frame) => {
    vi.spyOn(frame.encoder, 'submit').mockImplementation(() => {
      throw original;
    });
    frame.onSettle(() => {
      throw cleanup;
    });
    frame.onSettle(settled);
    frame.afterSubmit(after);
  });
  expect(() => loop.run(0)).toThrow(expect.objectContaining({ errors: [original, cleanup] }));
  expect(settled.mock.calls).toEqual([['discarded']]);
  expect(after).not.toHaveBeenCalled();
  expect(loop.seconds).toBeUndefined();
});

import type { TgpuCommandEncoder } from 'typegpu';
import { describe, expect, it, vi } from 'vitest';
import * as frames from '../src/frames.ts';
import type { LoopFrame } from '../src/frames.ts';
import { recordingRoot } from '../src/testing.ts';

const refuses = (frame: LoopFrame) => {
  for (const use of [() => frame.encoder, () => frame.submit(), () => frame.onSettle(() => {})])
    expect(use).toThrow('while its frame is recording');
};

describe('frames.create', () => {
  it('submits one encoder per frame that reads it, and advances the clock on idle ones too', () => {
    const { root, log } = recordingRoot();
    const seen: string[] = [];
    const loop = frames.create(root, (frame) => {
      seen.push(`${frame.time} ${frame.dt} ${frame.index}`);
      if (frame.index !== 1) frame.encoder.beginComputePass().end();
      expect(() => loop.run(30)).toThrow('inside another frame');
    });
    for (const time of [10, 10.5, 11.25]) expect(loop.run(time)).toBe(true);
    expect([log.submissions, seen]).toEqual([2, ['0 0 0', '0.5 0.5 1', '1.25 0.75 2']]);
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

  it('keeps the original failure first when a settling hook also throws', () => {
    const original = new Error('submit');
    const cleanup = new Error('cleanup');
    const after = vi.fn();
    const loop = frames.create(recordingRoot().root, (frame) => {
      vi.spyOn(frame.encoder, 'submit').mockImplementation(() => {
        throw original;
      });
      frame.onSettle(() => {
        throw cleanup;
      });
      frame.afterSubmit(after);
    });
    expect(() => loop.run(0)).toThrow(expect.objectContaining({ errors: [original, cleanup] }));
    expect(after).not.toHaveBeenCalled();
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

  it('runs every after-submit callback after the last submit before rethrowing', () => {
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

  it('submits mid-frame into a fresh encoder, and refuses kept frames and settling hooks', () => {
    const { root, log } = recordingRoot();
    const calls: string[] = [];
    const kept: LoopFrame[] = [];
    const loop = frames.create(root, (frame) => {
      kept.forEach(refuses);
      kept.push(frame);
      const first = frame.encoder;
      first.beginComputePass().end();
      frame.onSettle((outcome) => {
        calls.push(`first ${outcome}`);
        refuses(frame);
      });
      frame.submit();
      if (kept.length > 1) return;
      expect(frame.encoder).not.toBe(first);
      frame.onSettle((outcome) => calls.push(`second ${outcome}`));
      throw new Error('recording failed');
    });
    expect(() => loop.run(0)).toThrow('recording failed');
    expect(calls).toEqual(['first submitted', 'second discarded']);
    loop.run(0);
    loop.run(1);
    expect(log.submissions).toBe(3);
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
      const view = f.with({ dt: 1 }).with({ dt: 2 });
      expect([frames.identityOf(view), frames.encoderOf(view), view.dt]).toEqual([f, encoder, 2]);
      view.onSettle((result) => seen.push(result));
      f.afterSubmit(() => seen.push('finished'));
      host.settle(f, outcome);
      return `${f.time} ${f.dt} ${f.index}`;
    };
    const ticks = [
      run(2, 'discarded'),
      run(3, 'submitted'),
      run(4, 'discarded'),
      run(5, 'submitted'),
    ];
    expect(ticks).toEqual(['0 0 0', '0 0 0', '1 1 1', '2 2 1']);
    expect(seen.join()).toBe('discarded,submitted,finished,discarded,submitted,finished');
    expect(log.submissions).toBe(0);
    for (const time of [4, Infinity, NaN]) expect(() => run(time, 'submitted')).toThrow(RangeError);
  });

  it('rejects overlap, foreign frames, views and settled frames', () => {
    const { root } = recordingRoot();
    const host = frames.manual();
    const begin = () => host.begin(root.createCommandEncoder(), 0);
    const frame = begin();
    const view = frame.with({ dt: 0 });
    expect(() => view.with({ dt: -1 })).toThrow(RangeError);
    expect(begin).toThrow('overlap');
    expect(() => host.settle(view, 'submitted')).toThrow('closed');
    frames
      .create(root, (other) => {
        expect(() => host.settle(other, 'submitted')).toThrow('foreign');
      })
      .run(0);
    const reenter = vi.fn(() => expect(begin).toThrow('overlap'));
    frame.onSettle(reenter);
    host.settle(frame, 'submitted');
    expect(reenter).toHaveBeenCalledOnce();
    expect(() => host.settle(frame, 'submitted')).toThrow('closed');
    expect(() => view.encoder).toThrow('closed');
    host.settle(begin(), 'discarded');
  });

  it('drains both queues in order and aggregates their errors', () => {
    const host = frames.manual();
    const f = host.begin(recordingRoot().root.createCommandEncoder(), 10);
    const [first, last] = [new Error('first'), new Error('last')];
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
    expect(() => host.settle(f, 'submitted')).toThrow(
      expect.objectContaining({ errors: [first, last] }),
    );
    expect(seen).toEqual([1, 2, 3, 4]);
  });
});

it('guards uploads across passes and views until the encoder changes', () => {
  const { root } = recordingRoot();
  const guard = frames.uploadGuard('duplicate');
  frames
    .create(root, (f) => {
      const v = f.with({ dt: 0 });
      const pass = v.encoder.beginComputePass();
      guard(pass, v.encoder);
      pass.end();
      const next = v.encoder.beginComputePass();
      expect(() => guard(next, v.encoder)).toThrow('duplicate');
      next.end();
      v.submit();
      const later = v.encoder.beginComputePass();
      expect(() => guard(later, v.encoder)).not.toThrow();
      later.end();
    })
    .run(0);
});

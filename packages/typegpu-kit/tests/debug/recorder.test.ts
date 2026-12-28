import { afterEach, describe, expect, it, vi } from 'vitest';
import type { GpuCommand } from '../../src/debug/commands.ts';
import type { Access, GpuResource } from '../../src/debug/metadata.ts';
import { createRecorder, perFrame } from '../../src/debug/recorder.ts';

const resource = (id: number, label: string): GpuResource => ({ id, kind: 'buffer', label });

function command(name: string, uses: [GpuResource, Access][] = [], ms?: number): GpuCommand {
  return {
    kind: 'compute',
    name,
    label: undefined,
    group: undefined,
    groups: [],
    pass: undefined,
    split: false,
    pipelines: [name],
    pipelineIds: [],
    sequence: `${name.replaceAll(' + ', ' ')} `,
    wgsl: [],
    moduleIds: [],
    calls: 1,
    uses: uses.map(([used, access]) => ({ resource: used, access })),
    timestamps: 'written',
    ...(ms === undefined ? {} : { start: 1_000_000n, end: 1_000_000n + BigInt(ms * 1e6) }),
  };
}

/** A command the profiler wrote no timestamps for. */
function untimed(submitted: GpuCommand): GpuCommand {
  const copy = { ...submitted };
  delete copy.timestamps;
  return copy;
}

/** Fills in a submitted command's timestamps, in milliseconds, as the instrument does. */
function stamp(submitted: GpuCommand, start: number, end: number): GpuCommand[] {
  submitted.start = BigInt(start * 1e6);
  submitted.end = BigInt(end * 1e6);
  return [submitted];
}

afterEach(() => {
  vi.useRealTimers();
});

describe('recorder', () => {
  it('averages frames in bars and summarizes their busiest commands first', () => {
    const recorder = createRecorder();

    for (let frame = 0; frame < 4; frame++) {
      recorder.frameStarted(frame * 20);
      const draw = command('draw');
      const blur = command('blur');
      const again = command('blur');
      recorder.submitted([draw, blur, again]);
      recorder.timed([...stamp(draw, 0, 1), ...stamp(blur, 1, 2), ...stamp(again, 2, 4)]);
      recorder.callbackTimed('tick', 0.5);
    }
    recorder.frameStarted(100);

    // Frames at 0, 20, 40 and 60 ms share the first 100 ms bar.
    const bars = recorder.bars();
    expect(bars[0]?.frames).toEqual({ gpu: 4, cpu: 4 });
    expect(perFrame(bars, 'gpu')).toEqual([
      { name: 'draw', ms: 1, calls: 1 },
      { name: 'blur', ms: 3, calls: 2 },
    ]);
    expect(perFrame(bars, 'cpu')).toEqual([{ name: 'tick', ms: 0.5, calls: 1 }]);
    expect(recorder.fps()).toBe(40);

    expect(recorder.summary()).toBe(
      [
        '40 fps · gpu 4.00ms over 4 frames · cpu 0.50ms over 4 frames',
        'gpu   3.00ms  blur ×2',
        'gpu   1.00ms  draw',
        'cpu   0.50ms  tick',
      ].join('\n'),
    );
  });

  it('charges each pass only for the time no earlier pass of the frame covers', async () => {
    const recorder = createRecorder();
    // A capture under a finer detail splits its frame, which then stays out of the graph
    recorder.setDetail('pass');
    const capture = recorder.capture();
    recorder.frameStarted(0);

    // Bloom on a tile-based GPU: each pass begins with its vertex work, then waits for the
    // previous pass's fragments. An independent pass after a gap counts whole.
    const [scene, down, up, ui] = ['scene', 'down', 'up', 'ui'].map((name) => command(name));
    recorder.submitted([scene!, down!, up!, ui!]);
    recorder.timed([
      ...stamp(scene!, 0, 2),
      ...stamp(down!, 0.1, 2.5),
      ...stamp(up!, 0.2, 2.6),
      ...stamp(ui!, 3, 4),
    ]);
    recorder.frameStarted(100);
    recorder.frameStarted(200);

    const own = [
      { name: 'scene', ms: 2, calls: 1 },
      { name: 'down', ms: 0.5, calls: 1 },
      { name: 'up', ms: 0.1, calls: 1 },
      { name: 'ui', ms: 1, calls: 1 },
    ];
    expect(recorder.bars()[0]?.segments.gpu).toEqual(own);
    expect(recorder.bars()[0]?.peak.gpu).toBe(3.6);

    const { commands } = await capture;
    expect(commands.map(({ ms }) => ms)).toEqual(own.map(({ ms }) => ms));
  });

  it('captures the next frame, with the command that last wrote each read', async () => {
    const recorder = createRecorder();
    const [field, sums, input] = [resource(0, 'field'), resource(1, 'sums'), resource(2, 'input')];

    recorder.frameStarted(0);
    expect(recorder.capturing()).toBe(false);

    const capture = recorder.capture();
    recorder.frameStarted(16);
    expect(recorder.capturing()).toBe(true);

    const reduce = command('reduce', [
      [field, 'read'],
      [sums, 'readwrite'],
    ]);
    recorder.submitted([
      untimed(
        command('advect', [
          [input, 'read'],
          [field, 'write'],
        ]),
      ),
      reduce,
      untimed(command('draw', [[sums, 'read']])),
    ]);

    recorder.frameStarted(32);
    expect(recorder.capturing()).toBe(false);

    // The capture waits for the frame's timestamps.
    recorder.timed(stamp(reduce, 2, 2.25));
    const { frame, timings, commands } = await capture;

    expect(frame).toBe(2);
    expect(timings).toBe('complete');
    expect(commands.map(({ displayName, after }) => [displayName, after])).toEqual([
      ['advect', [{ from: undefined, resource: input }]],
      [
        'reduce',
        [
          { from: 0, resource: field },
          { from: undefined, resource: sums },
        ],
      ],
      ['draw', [{ from: 1, resource: sums }]],
    ]);
    expect(commands.map(({ ms }) => ms)).toEqual([undefined, 0.25, undefined]);
    expect(commands[1]).toMatchObject({ start: 0, end: 0.25 });
    expect(JSON.parse(JSON.stringify(commands[1]))).toMatchObject({ start: 0, end: 0.25 });
  });

  it('times whole frames, dividing their passes as the frames split per dispatch do', () => {
    const recorder = createRecorder();
    let passes = 0;
    // Each split frame's dispatches take longer than the whole pass: splitting drains the GPU
    // between them. The last is too short to time. Whole frames start with a pass split ones lack
    const frame = (time: number) => {
      recorder.frameStarted(time);
      const pass = ++passes;
      if (recorder.splitComputePasses()) {
        const dispatches = ['fill', 'blur', 'clear'].map((name) => ({
          ...command(name),
          pass,
          split: true,
        }));
        recorder.submitted(dispatches);
        recorder.timed([
          ...stamp(dispatches[0], 0, 1),
          ...stamp(dispatches[1], 1, 4),
          ...stamp(dispatches[2], 4, 4),
        ]);
      } else {
        const whole = { ...command('fill + blur + clear'), pass };
        const extra = { ...command('blur + fill + clear'), pass: ++passes };
        recorder.submitted([extra, whole]);
        recorder.timed([...stamp(extra, 0, 1), ...stamp(whole, 1, 3)]);
      }
    };

    // Frames 8 and 16 split, and stay out of the GPU's columns. The first seven name the pass
    // whole, as no split frame has come yet; the second bar holds frames 11 to 16
    for (let i = 0; i < 16; i++) frame(i * 10);
    recorder.frameStarted(200);

    const [before, after] = recorder.bars();
    expect(before?.frames).toEqual({ gpu: 9, cpu: 10 });
    expect(before?.segments.gpu[1]).toEqual({ name: 'fill + blur + clear', ms: 14, calls: 7 });
    expect(after?.frames).toEqual({ gpu: 5, cpu: 6 });
    expect(perFrame([after!], 'gpu')).toEqual([
      { name: 'blur + fill + clear', ms: 1, calls: 1 },
      { name: 'fill', ms: 0.5, calls: 1 },
      { name: 'blur', ms: 1.5, calls: 1 },
    ]);

    recorder.setDetail('pass');
    expect(recorder.detail()).toBe('pass');
    recorder.frameStarted(210);
    expect(recorder.splitComputePasses()).toBe(false);
  });
});

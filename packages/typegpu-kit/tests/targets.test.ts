import { tgpu, d, std, type SampledFlag, type StorageFlag } from 'typegpu';
import { afterEach, expect, expectTypeOf, it, vi } from 'vitest';
import * as targets from '../src/targets.ts';
import * as bindings from '../src/bindings.ts';
import type { Frame } from '../src/frames.ts';
import type { Timing } from '../src/profiler.ts';
import { recordingRoot } from '../src/testing.ts';

const specs = {
  scene: { format: 'rgba16float', samples: 4 },
  hdr: { format: 'rgba16float', sampled: true },
  depth: { format: 'depth24plus', samples: 4 },
  bloom: { format: 'rgba16float', scale: 1 / 2, mips: 3, sampled: true },
  kept: { format: 'rgba16float', samples: 4, transient: false },
  read: { format: 'rgba16float', samples: 4, sampled: true },
  tile: { format: 'rgba16float', transient: true },
} as const;

afterEach(() => {
  vi.unstubAllGlobals();
});

function setup(transientUsage = true) {
  const { root } = recordingRoot();
  if (!transientUsage) {
    const { TRANSIENT_ATTACHMENT: _, ...usages } = GPUTextureUsage;
    vi.stubGlobal('GPUTextureUsage', usages);
  }

  const size = { width: 101, height: 50 };
  const screen = targets.create(root, size, specs);
  screen.fit();

  const raw = (name: keyof typeof specs) =>
    root.unwrap(screen[name].output) as GPUTexture & { destroyed: boolean };

  return { root, size, screen, raw };
}

it('sizes each target from the source and its scale', () => {
  const { screen, raw } = setup();

  expect([screen.width, screen.height]).toEqual([101, 50]);
  expect([raw('hdr').width, raw('hdr').height]).toEqual([101, 50]);
  expect([raw('bloom').width, raw('bloom').height, raw('bloom').mipLevelCount]).toEqual([
    51, 25, 3,
  ]);
  expect(raw('scene').sampleCount).toBe(4);
});

it('makes multisampled targets transient unless sampled or kept, and others only when asked', () => {
  const { screen } = setup();

  expect(
    Object.fromEntries(
      targets
        .entries(screen)
        .map(([name, target]) => [name, 'transient' in target && target.transient]),
    ),
  ).toEqual({
    scene: true,
    hdr: false,
    depth: true,
    bloom: false,
    kept: false,
    read: false,
    tile: true,
  });
});

it('makes transient targets memoryless where the browser has the usage', () => {
  const memoryless = setup();

  expect(memoryless.screen.memoryless).toBe(true);
  expect(memoryless.raw('depth').usage).toBe(
    GPUTextureUsage.TRANSIENT_ATTACHMENT | GPUTextureUsage.RENDER_ATTACHMENT,
  );
  expect(memoryless.raw('hdr').usage & GPUTextureUsage.TEXTURE_BINDING).not.toBe(0);
  expect(memoryless.raw('kept').usage & GPUTextureUsage.TRANSIENT_ATTACHMENT).toBe(0);
});

it('falls back to plain attachments without the usage', () => {
  const plain = setup(false);

  expect(plain.screen.memoryless).toBe(false);
  const { RENDER_ATTACHMENT, COPY_SRC, COPY_DST } = GPUTextureUsage;
  expect(plain.raw('scene').usage).toBe(RENDER_ATTACHMENT | COPY_SRC | COPY_DST);
});

it('creates attachment views once per rebuild, one per mip', () => {
  const { screen } = setup();
  const view = screen.hdr.view;

  expect(screen.bloom.levels).toHaveLength(3);
  expect(screen.bloom.levels[2]).toEqual({ baseMipLevel: 2, mipLevelCount: 1 });
  expect(screen.hdr.view).toBe(view);
});

it('makes no more mips than the size has', () => {
  const { root } = recordingRoot();
  const size = { width: 16, height: 9 };
  const screen = targets.create(root, size, { chain: { format: 'rgba16float', mips: 8 } });
  screen.fit();
  const raw = () => root.unwrap(screen.chain.output);

  expect(raw().mipLevelCount).toBe(5);
  expect(screen.chain.levels).toHaveLength(5);

  size.width = 1024;
  screen.fit();
  expect(raw().mipLevelCount).toBe(8);
  expect(screen.chain.levels).toHaveLength(8);
});

it('rebuilds the whole set when the size changes, and only then', () => {
  const { size, screen, raw } = setup();
  const old = raw('hdr');

  expect(screen.fit()).toBe(false);

  size.width = 200;
  expect(screen.fit()).toBe(true);
  expect(old.destroyed).toBe(true);
  expect(raw('hdr').width).toBe(200);
  expect(raw('hdr').destroyed).toBe(false);
});

it('refuses transient targets that would be read', () => {
  const { root } = recordingRoot();
  const size = { width: 1, height: 1 };

  expect(() =>
    // @ts-expect-error a transient target can't be sampled
    targets.create(root, size, { bad: { format: 'rgba8unorm', transient: true, sampled: true } }),
  ).toThrow("Target 'bad' is transient");
});

it('refuses multisampled targets that would be mipped or stored, at any size', () => {
  const { root } = recordingRoot();
  const size = { width: 1, height: 1 };

  expect(() =>
    targets.create(root, size, { bad: { format: 'rgba8unorm', samples: 4, mips: 3 } }),
  ).toThrow("Target 'bad' is multisampled");
  expect(() =>
    targets.create(root, size, { bad: { format: 'rgba8unorm', samples: 4, storage: true } }),
  ).toThrow("Target 'bad' is multisampled");
});

it('binds storage only in formats that TypeGPU binds as storage', () => {
  const { root } = recordingRoot();
  const size = { width: 1, height: 1 };
  const screen = targets.create(root, size, { field: { format: 'rgba16float', storage: true } });
  screen.fit();

  expectTypeOf(screen.field.output).toExtend<StorageFlag>();
  // A parameter typed by the bare name takes any set
  expectTypeOf(screen).toExtend<targets.Targets>();
  expect(root.unwrap(screen.field.output).usage & GPUTextureUsage.STORAGE_BINDING).not.toBe(0);

  const rejected = () => {
    // @ts-expect-error a depth format has no storage binding
    targets.create(root, size, { depth: { format: 'depth24plus', storage: true } });
    // @ts-expect-error a transient target can't be stored
    targets.create(root, size, { scene: { format: 'rgba8unorm', transient: true, storage: true } });
  };
  void rejected;
});

it('reports a mistake in a spec at the spec, and keeps the other targets typed', () => {
  const { root } = recordingRoot();
  const size = { width: 1, height: 1 };

  const rejected = () => {
    const misspelt = targets.create(root, size, {
      hdr: { format: 'rgba16float', sampled: true },
      // @ts-expect-error not a field of a spec
      depth: { format: 'depth24plus', smapled: true },
    });
    expectTypeOf(misspelt.hdr.output).toExtend<SampledFlag>();

    const mistyped = targets.create(root, size, {
      hdr: { format: 'rgba16float', sampled: true },
      // @ts-expect-error mips is a number
      bloom: { format: 'rgba16float', mips: 'three' },
    });
    expectTypeOf(mistyped.hdr.output).toExtend<SampledFlag>();
  };
  void rejected;
});

it('follows a scaled source when its scale changes', () => {
  const { root } = recordingRoot();
  const surface = { width: 200, height: 100 };
  let resolution = 1;

  const screen = targets.create(
    root,
    targets.scaled(surface, () => resolution),
    {
      color: { format: 'rgba8unorm' },
      half: { format: 'rgba8unorm', scale: 1 / 2 },
    },
  );
  screen.fit();

  expect(screen.fit()).toBe(false);

  resolution = 0.5;
  expect(screen.fit()).toBe(true);
  expect([screen.width, screen.height]).toEqual([100, 50]);
  expect(screen.half.output.props.size).toEqual([50, 25]);

  surface.width = 300;
  expect(screen.fit()).toBe(true);
  expect(screen.width).toBe(150);
});

it('draws a region at a new resolution without making textures', () => {
  const { root } = recordingRoot();
  const surface = { width: 200, height: 101 };
  let resolution = 1;

  const screen = targets.create(
    root,
    surface,
    {
      color: { format: 'rgba8unorm', sampled: true },
      half: { format: 'rgba8unorm', scale: 1 / 2 },
    },
    { resolution: () => resolution },
  );
  screen.fit();
  const {
    color: { region: color },
    half: { region: half },
  } = screen;
  const texture = screen.color.output;

  expect([color.width, color.height]).toEqual([200, 101]);
  expect([half.width, half.height]).toEqual([100, 51]);

  resolution = 0.5;
  expect([color.width, color.height]).toEqual([200, 101]);
  expect(screen.fit()).toBe(false);
  expect(screen.color.output).toBe(texture);
  expect([color.width, color.height]).toEqual([100, 51]);
  expect([half.width, half.height]).toEqual([50, 26]);

  resolution = 2;
  screen.fit();
  expect([color.width, color.height]).toEqual([200, 101]);

  resolution = 0.5;
  surface.width = 300;
  expect(screen.fit()).toBe(true);
  expect(screen.color.region).toBe(color);
  expect([color.width, color.height]).toEqual([150, 51]);
});

it('measures nothing in a fit that keeps the size and the resolution', () => {
  const { root } = recordingRoot();
  let resolution = 0.5;

  const screen = targets.create(
    root,
    { width: 200, height: 100 },
    { color: { format: 'rgba8unorm' } },
    { resolution: () => resolution },
  );
  screen.fit();
  const measured = vi.spyOn(screen.color.output, 'props', 'get');

  screen.fit();
  expect(measured).not.toHaveBeenCalled();

  resolution = 0.25;
  screen.fit();
  expect(measured).toHaveBeenCalled();
  expect([screen.color.region.width, screen.color.region.height]).toEqual([50, 25]);
});

it('rounds a scaled set up, as a spec scale does', () => {
  const { root } = recordingRoot();
  const size = { width: 101, height: 49 };
  const color = { format: 'rgba8unorm' } as const;

  const scaled = targets.create(root, targets.scaled(size, 1 / 4), { color });
  scaled.fit();
  const spec = targets.create(root, size, { color: { ...color, scale: 1 / 4 } });
  spec.fit();

  expect(scaled.color.output.props.size).toEqual([26, 13]);
  expect(spec.color.output.props.size).toEqual([26, 13]);

  const floats = targets.create(root, targets.scaled({ width: 100, height: 50 }, 1.1), { color });
  floats.fit();
  expect([floats.width, floats.height]).toEqual([110, 55]);
});

it('scales by a constant', () => {
  const size = targets.scaled({ width: 101, height: 50 }, 0.25);

  expect([size.width, size.height]).toEqual([25.25, 12.5]);
});

it('makes a layered target one 2D array, with an attachment view per layer', () => {
  const { root } = recordingRoot();
  const screen = targets.create(
    root,
    { width: 8, height: 4 },
    {
      cascades: { format: 'depth16unorm', layers: 3, sampled: true },
      flat: { format: 'depth16unorm' },
    },
  );
  screen.fit();

  expect(screen.cascades.output.props.size).toEqual([8, 4, 3]);
  expect(screen.cascades.layers).toHaveLength(3);
  expect(screen.cascades.layers[2]).toEqual({
    dimension: '2d',
    arrayLayerCount: 1,
    baseArrayLayer: 2,
  });
  expect(screen.cascades.layers[0]).toBe(screen.cascades.view);
  expect(screen.flat.layers).toEqual([screen.flat.view]);
});

it('rejects layers it cannot make', () => {
  const { root } = recordingRoot();
  const size = { width: 8, height: 4 };
  const make = (spec: object) => () =>
    targets.create(root, size, { each: { format: 'depth16unorm', ...spec } });

  expect(make({ layers: 0 })).toThrow('needs 1 to 256 layers, got 0');
  expect(make({ layers: 257 })).toThrow(RangeError);
  expect(make({ layers: 2, samples: 4 })).toThrow(
    'Omit `layers` to set `samples` or `mips` above 1.',
  );
  expect(make({ layers: 2, mips: 2 })).toThrow('Omit `layers` to set `samples` or `mips` above 1.');
});

it('leaves a set whose rebuild threw unfitted, so a retry at the same size rebuilds it', () => {
  const { root, size, screen } = setup();
  const createTexture = root.createTexture.bind(root);
  let made = 0;
  root.createTexture = ((descriptor: never) => {
    if (++made === 2) throw new Error('out of memory');
    return createTexture(descriptor);
  }) as never;

  size.width = 200;
  expect(() => screen.fit()).toThrow('out of memory');
  expect(screen.fitted).toBe(false);
  expect(screen.fit()).toBe(true);
  expect(screen.fitted).toBe(true);
  expect(screen.hdr.output.props.size).toEqual([200, 50]);
});

it('keeps a target named like a property of every object', () => {
  const { root } = recordingRoot();
  const named = targets.create(root, { width: 4, height: 4 }, {
    ['__proto__']: { format: 'rgba8unorm' },
  } as Record<string, targets.Spec>);
  named.fit();

  expect(targets.entries(named).map(([name]) => name)).toEqual(['__proto__']);
  expect(named.__proto__.region).toEqual({ width: 4, height: 4, pixelRatio: 1 });
});

/** A timing the test feeds, as a profiler's would fill as samples come back. */
const fake = () => {
  const timing = {
    name: 'frame',
    ms: undefined,
    count: 0,
    last: undefined as number | undefined,
    lastFrame: -1,
  };
  const add = (ms: number, frame: number) => {
    timing.count += 1;
    timing.last = ms;
    timing.lastFrame = frame;
  };
  return { timing: timing as Timing, add };
};

/** Frame `index` of a program whose time runs at 60 frames a second. */
const at = (index: number) => ({ index, time: index / 60 }) as Frame;

/**
 * Runs `frames` frames of a GPU whose frame at a scale costs `cost(scale, i)` milliseconds, each
 * sample coming back `latency` frames after the frame drew it. `arrive` runs as each frame comes,
 * to advance a clock. Returns the scale of every frame.
 */
const run = (
  detail: targets.Resolution,
  add: (ms: number, frame: number) => void,
  frames: number,
  cost: (scale: number, i: number) => number,
  { latency = 2, start = 0, arrive = (_i: number): void => {} } = {},
) => {
  const flying: [number, number][] = [];
  const scales: number[] = [];
  for (let i = start; i < start + frames; i++) {
    arrive(i);
    detail.update(at(i));
    scales.push(detail.scale);
    flying.push([cost(detail.scale, i), i]);
    if (flying.length > latency) add(...flying.shift()!);
  }
  return scales;
};

/** The frames at which the scale changed. */
const moves = (scales: number[]) =>
  scales.flatMap((s, i) => (i > 0 && s !== scales[i - 1] ? [i] : []));

it('steps down at once to near the budget when over it, then up a step while under the aim', () => {
  const { timing, add } = fake();
  const detail = targets.resolution(timing, { budget: 6, range: [0.3, 1] });
  // All of this frame's time goes with pixels: 12 ms at full scale
  const scales = run(detail, add, 1200, (s) => 12 * s * s);

  // Aiming for 85% of the budget: 12 s² = 5.1 at s ≈ 0.65, which is 5.07 ms, so a second later it
  // tries 0.7, which is 5.88 ms, under budget
  expect(moves(scales)).toEqual([11, 71]);
  expect(scales.at(-1)).toBe(0.7);
});

it('takes a second step down when time that does not scale makes the first too small', () => {
  const { timing, add } = fake();
  const detail = targets.resolution(timing, { budget: 6, range: [0.3, 1] });
  const scales = run(detail, add, 1200, (s) => 3 + 9 * s * s);

  // 12 ms at 1 guesses 0.65, which costs 6.8 ms. The next median, of 9 samples of frames drawn at
  // 0.65, steps again
  expect(moves(scales)).toEqual([11, 22]);
  expect(3 + 9 * scales.at(-1)! ** 2).toBeLessThan(6);
});

it('climbs from a low scale set after create, a second at each, never past the budget', () => {
  for (const [start, cost, climbed] of [
    // 1 ms that doesn't scale
    [0.5, (s: number) => 1 + 8 * s * s, [0.65, 0.7, 0.75]],
    // 4.5 ms that doesn't, as on a GPU that lowers its clock: pixels alone show no room at 0.3
    [0.3, (s: number) => 4.5 + s * s, [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]],
  ] as const) {
    const { timing, add } = fake();
    const detail = targets.resolution(timing, { budget: 6, range: [0.3, 1] });
    detail.scale = start;
    const scales = run(detail, add, 1000, cost);

    const steps = moves(scales);
    expect(steps.map((i) => scales[i])).toEqual(climbed);
    expect(steps[1] - steps[0]).toBeGreaterThanOrEqual(60);
    expect(cost(scales.at(-1)!)).toBeLessThan(6);
  }
});

it('rides out noise and spikes, trying the step above less and less often', () => {
  const { timing, add } = fake();
  const detail = targets.resolution(timing, { budget: 6, range: [0.3, 1] });
  const noise = [1, 1.2, 0.85, 1.1, 0.9, 1.25, 0.8];
  // A 100 µs grain, as Chrome rounds timestamps, and a stall of three times the cost every 50
  const scales = run(detail, add, 8000, (s, i) => {
    const ms = 10 * s * s * noise[i % noise.length] * (i % 50 === 0 ? 3 : 1);
    return Math.round(ms * 10) / 10;
  });

  // 0.75 runs over on noise; each try comes after twice the hold of the last, up to 40 seconds
  const tries = moves(scales).filter((i) => scales[i] === 0.75);
  const gaps = tries.slice(1).map((i, k) => i - tries[k]);
  expect(gaps.length).toBe(3);
  expect(gaps[0]).toBeGreaterThan(1200);
  for (const gap of gaps.slice(1)) {
    expect(gap).toBeGreaterThan(2400);
    expect(gap).toBeLessThan(2600);
  }
  expect(scales.at(-1)).toBe(0.7);
});

/** The scale after updates `intervals` milliseconds apart, without a sample. */
const scaleAfter = (available: boolean, options: object, ...intervals: number[]) => {
  let clock = 0;
  const timing = { ...fake().timing, available };
  const detail = targets.resolution(timing, { budget: 12, now: () => clock, ...options });
  intervals.forEach((ms, i) => {
    clock += ms;
    detail.update(at(i));
  });
  return detail.scale;
};

const every = (ms: number, count = 10) => Array<number>(count).fill(ms);

it('judges the frame interval only with a fallback and without timestamps', () => {
  const fallback = { fallback: 'frameInterval' };
  expect(scaleAfter(true, fallback, ...every(33))).toBe(1);
  expect(scaleAfter(false, {}, ...every(33))).toBe(1);
  expect(scaleAfter(false, fallback, ...every(33))).toBeLessThan(1);
  // A budget below the display's interval, spikes and pauses cost nothing, and it climbs back
  const spiky = every(1000 / 60, 180).map((ms, i) => (i % 20 === 0 ? 80 : ms));
  expect(scaleAfter(false, fallback, ...spiky, ...every(1000))).toBe(1);
  expect(scaleAfter(false, fallback, ...every(33), ...every(1000 / 60, 700))).toBe(1);

  // A policy judges nine samples at its scale, clamped to the range
  const choose = vi.fn(() => 0.2);
  expect(scaleAfter(false, { ...fallback, choose }, ...every(16, 18))).toBe(0.5);
  const sample = { scale: 1, ms: 16, budget: 20, interval: 16, source: 'frameInterval' };
  expect(choose.mock.calls).toEqual([[sample]]);
  choose.mockReturnValue(Number.NaN);
  expect(() => scaleAfter(false, { ...fallback, choose }, ...every(16))).toThrow('must be finite');
});

it('ignores samples of frames drawn before a scale is set', () => {
  const { timing, add } = fake();
  const detail = targets.resolution(timing, { budget: 6, range: [0.3, 1] });

  // Eight slow samples at full scale fall short of a median, then the scale is set by hand
  for (let i = 0; i < 8; i++) {
    detail.update(at(i));
    add(20, i);
  }
  detail.update(at(8));
  detail.scale = 0.5;
  expect(detail.scale).toBe(0.5);

  // Slow samples of frames drawn before the change still arrive, then fast ones
  for (let i = 9; i < 12; i++) {
    add(20, i - 3);
    detail.update(at(i));
  }
  for (let i = 12; i < 68; i++) {
    add(2, i);
    detail.update(at(i));
  }
  expect(detail.scale).toBe(0.5);

  // A second after the change, 2 ms at 0.5 guesses 0.8 for 5.1 ms, kept on the step below
  for (let i = 68; i < 70; i++) {
    add(2, i);
    detail.update(at(i));
  }
  expect(detail.scale).toBe(0.75);
});

it('judges by the newest of the samples that arrive between two updates', () => {
  const { timing, add } = fake();
  const detail = targets.resolution(timing, { budget: 6, range: [0.3, 1] });

  for (let i = 0; i < 4; i++) add(i === 3 ? 20 : 1, i);
  detail.update(at(4));
  for (let i = 5; i < 13; i++) {
    add(20, i);
    detail.update(at(i));
  }
  // 20 ms at full scale guesses 0.5 for 5.1 ms
  expect(detail.scale).toBe(0.5);
});

it('keeps away from a scale that ran over budget for a while', () => {
  const { timing, add } = fake();
  const detail = targets.resolution(timing, { budget: 6, range: [0.3, 1] });
  detail.scale = 0.7;
  // A cliff the model can't see: past 0.7, the frame costs more than twice as much
  const scales = run(detail, add, 4000, (s) => (s > 0.7 ? 7 : 3));

  // Up to 0.9, back down twice, up again to the step below the scale that ran over, then held
  // before it tries above it again, twice as long the second time
  const steps = moves(scales);
  const cycle = [0.9, 0.75, 0.6, 0.7];
  expect(steps.map((i) => scales[i])).toEqual([...cycle, ...cycle, ...cycle]);
  expect(steps[4] - steps[0]).toBeGreaterThan(1200);
  expect(steps[8] - steps[4]).toBeGreaterThan(2400);
});

it('computes a budget from the display interval at every judgement', () => {
  const { timing, add } = fake();
  let share = 0.72;
  let clock = 0;
  const detail = targets.resolution(timing, {
    budget: (interval) => share * interval,
    range: [0.3, 1],
    now: () => clock,
  });
  // 10 ms at full scale fits the 12 ms of a 60 Hz display, then one twice as fast leaves 6 ms.
  // The frames' own time runs at 60 a second throughout
  const scales = run(detail, add, 2000, (s) => 10 * s * s, {
    arrive: (i) => void (clock += i < 1000 ? 1000 / 60 : 1000 / 120),
  });

  expect(scales[999]).toBe(1);
  expect(scales.at(-1)).toBeLessThan(0.8);

  share = Number.NaN;
  expect(() => run(detail, add, 20, () => 1, { start: 2000 })).toThrow('budget must be');
});

it('measures the display interval from the shortest recent frames', () => {
  const { timing, add } = fake();
  let clock = 0;
  let measured = 0;
  const detail = targets.resolution(timing, {
    budget: (interval) => (measured = interval),
    now: () => clock,
  });
  let index = 0;
  /** The interval a judgement gets once frames have come `elapsed` milliseconds apart. */
  const after = (...elapsed: number[]) => {
    for (const ms of elapsed) {
      clock += ms;
      add(1, index);
      detail.update(at(index++));
    }
    return measured;
  };
  const [slow, fast] = [1000 / 60, 1000 / 120];

  expect(after(...Array.from({ length: 12 }, () => slow))).toBeCloseTo(slow, 9);
  // One short frame alone does not move it, a second does
  expect(after(fast)).toBeCloseTo(slow, 9);
  expect(after(fast)).toBeCloseTo(fast, 9);
  // One early frame in a burst, then frames that miss every other refresh
  expect(after(fast, 1, fast)).toBeCloseTo(fast, 9);
  const missing = after(slow, slow, slow);
  expect(missing).toBeGreaterThan(fast);
  expect(missing).toBeLessThan(1000 / 119);
});

it('clamps a scale set by hand to its range', () => {
  const { timing } = fake();
  const detail = targets.resolution(timing, { budget: 6, range: [0.4, 0.9] });

  expect(detail.scale).toBe(0.9);
  detail.scale = 2;
  expect(detail.scale).toBe(0.9);
  detail.scale = 0.1;
  expect(detail.scale).toBe(0.4);
  expect(() => (detail.scale = Number.NaN)).toThrow(RangeError);
  expect(() => (detail.scale = Infinity)).toThrow('scale must be finite');
  expect(detail.scale).toBe(0.4);
});

it('rejects a budget or range it cannot follow', () => {
  const { timing } = fake();
  for (const budget of [0, Infinity]) {
    expect(() => targets.resolution(timing, { budget })).toThrow('budget must be');
  }
  // A target set's resolution caps at 1
  for (const range of [
    [0, 1],
    [0.8, 0.5],
    [0.5, 1.5],
  ] as const) {
    expect(() => targets.resolution(timing, { budget: 6, range })).toThrow('range must');
  }
});

it('reserves exactly the seven set names at the literal and at runtime', () => {
  const { root } = recordingRoot();
  const size = { width: 3, height: 3 };
  for (const key of ['width', 'height', 'pixelRatio', 'fitted', 'memoryless', 'fit', 'destroy']) {
    expect(() => targets.create(root, size, { [key]: targets.HDR })).toThrow(
      `'${key}' is a member`,
    );
  }
  const rejected = () => {
    targets.create(root, size, {
      // @ts-expect-error reserved set member
      width: targets.HDR,
      // @ts-expect-error reserved set member
      height: targets.HDR,
      // @ts-expect-error reserved set member
      pixelRatio: targets.HDR,
      // @ts-expect-error reserved set member
      fitted: targets.HDR,
      // @ts-expect-error reserved set member
      memoryless: targets.HDR,
      // @ts-expect-error reserved set member
      fit: targets.HDR,
      // @ts-expect-error reserved set member
      destroy: targets.HDR,
    });
    const screen = targets.create(root, size, {
      output: targets.HDR,
      // @ts-expect-error a target named output must not hide an unknown key
      hdr: { ...targets.HDR, smapled: true },
    });
    expectTypeOf(screen.output).toExtend<targets.Rendered>();
  };
  void rejected;
});

it('creates flat, stable handles before allocating and throws by name without a backing', () => {
  const { root } = recordingRoot();
  const create = vi.spyOn(root, 'createTexture');
  const size = { width: 5, height: 4 };
  const screen = targets.create(root, size, {
    output: targets.HDR,
    view: targets.DEPTH,
    schema: { format: 'rgba8unorm' },
  });
  const { output, view, schema } = screen;
  expect(create).not.toHaveBeenCalled();
  expect(screen.fitted).toBe(false);
  expect(Object.getPrototypeOf(screen)).toBeNull();
  expect(targets.entries(screen).map(([name]) => name)).toEqual(['output', 'view', 'schema']);
  expect(targets.entries(screen)[0][1]).toBe(output);
  expect('part' in schema).toBe(false);
  expect('$' in schema).toBe(false);
  expect('fitted' in output).toBe(false);
  expect(() => output.output).toThrow("Target 'output'");
  expect(() => view.view).toThrow("Target 'view'");
  const part = output.part;
  expect(screen.fit()).toBe(true);
  const revision = output.revision;
  const old = output.output;
  size.width++;
  screen.fit();
  expect(screen.output).toBe(output);
  expect(output.part).toBe(part);
  expect(output.revision).toBeGreaterThan(revision);
  expect(output.output).not.toBe(old);
  screen[Symbol.dispose]();
  expect(screen.fitted).toBe(false);
  expect(() => output.output).toThrow("Target 'output'");
  expect(() => view.view).toThrow("Target 'view'");
});

it('keeps storage-only targets free of attachment usage and attachment members', () => {
  const { root } = recordingRoot();
  const size = { width: 8, height: 8 };
  const screen = targets.create(root, size, {
    field: {
      format: 'rgba16float',
      storage: true,
      render: false,
      sampled: true,
      mips: 2,
      layers: 2,
    },
  });
  screen.fit();
  const { field } = screen;
  expectTypeOf(field.output).toExtend<StorageFlag & SampledFlag>();
  expectTypeOf(field).not.toHaveProperty('view');
  for (const key of ['view', 'levels', 'layers', 'transient']) expect(key in field).toBe(false);
  expect(Object.keys(field.part.entries)).toEqual(['field']);
  const raw = root.unwrap(field.output);
  expect(raw.usage & GPUTextureUsage.RENDER_ATTACHMENT).toBe(0);
  expect(raw.usage & GPUTextureUsage.STORAGE_BINDING).toBeTruthy();
  expect(raw.mipLevelCount).toBe(2);
  expect(() =>
    targets.create(root, size, {
      // @ts-expect-error depth has no storage binding
      field: { format: 'depth24plus', storage: true, render: false },
    }),
  ).toThrow('for storage');
});

it('infers sampled schemas and names missing fills before fit', () => {
  const { root } = recordingRoot();
  const screen = targets.create(
    root,
    { width: 2, height: 2 },
    {
      hdr: targets.HDR,
      id: { format: 'r32uint', sampled: true },
      signed: { format: 'r32sint', sampled: true, layers: 2 },
      depth: targets.DEPTH,
      shadow: { ...targets.DEPTH, layers: 2 },
      one: { ...targets.HDR, layers: 1 },
      ms: { ...targets.HDR, samples: 4 },
      z: { ...targets.DEPTH, samples: 4 },
    },
  );
  const { hdr } = screen;
  expectTypeOf<typeof hdr.$>().toEqualTypeOf<d.texture2d<d.F32>>();
  expectTypeOf<typeof screen.id.$>().toEqualTypeOf<d.texture2d<d.U32>>();
  expectTypeOf<typeof screen.signed.$>().toEqualTypeOf<d.texture2dArray<d.I32>>();
  expectTypeOf<typeof screen.depth.$>().toEqualTypeOf<d.textureDepth2d>();
  expectTypeOf<typeof screen.shadow.$>().toEqualTypeOf<d.textureDepth2dArray>();
  expectTypeOf<typeof screen.one.$>().toEqualTypeOf<d.texture2d<d.F32>>();
  expectTypeOf<typeof screen.ms.$>().toEqualTypeOf<d.textureMultisampled2d<d.F32>>();
  expectTypeOf<typeof screen.z.$>().toEqualTypeOf<d.textureDepthMultisampled2d>();
  const out = root.createMutable(d.vec4f);
  const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    out.$ = std.textureLoad(hdr.$, d.vec2i(0), 0);
  });
  expect(() => tgpu.resolve([root.createComputePipeline({ compute })])).toThrow(
    "target 'hdr' is read but not shared",
  );
  const shared = bindings.share(root, [hdr]);
  expect(tgpu.resolve([root.pipe(shared.inject()).createComputePipeline({ compute })])).toContain(
    'part0_hdr',
  );
});

it.each([true, false])('selects float sample types with float32-filterable = %s', (enabled) => {
  const { root } = recordingRoot({ features: enabled ? ['float32-filterable'] : [] });
  const size = { width: 2, height: 2 };
  const screen = targets.create(root, size, {
    ms: { ...targets.HDR, samples: 4 },
    r: { format: 'r32float', sampled: true },
    rg: { format: 'rg32float', sampled: true },
    rgba: { format: 'rgba32float', sampled: true },
    depth: { format: 'depth24plus-stencil8', sampled: true },
  });
  expect(screen.ms.part.entries.ms).toMatchObject({ sampleType: 'unfilterable-float' });
  for (const key of ['r', 'rg', 'rgba'] as const) {
    expect(Reflect.get(screen[key].part.entries[key], 'sampleType')).toBe(
      enabled ? undefined : 'unfilterable-float',
    );
  }
  screen.fit();
  const shared = bindings.share(root, [screen.depth]);
  const depth = shared.resolve()[0];
  expect(depth).toMatchObject({ aspect: 'depth-only', format: 'depth24plus' });
  expect(shared.resolve()[0]).toBe(depth);
  size.width++;
  screen.fit();
  expect(shared.resolve()[0]).not.toBe(depth);
});

it('forwards stable pair sides across settlement, explicit swaps and refits', () => {
  const { root } = recordingRoot();
  const size = { width: 4, height: 4 };
  const screen = targets.create(root, size, { a: targets.HDR, b: targets.HDR });
  const wet = targets.pair(screen.a, screen.b);
  const { read, write, swap } = wet;
  const region = read.region;
  const shared = bindings.share(root, [read, write]);
  screen.fit();
  const first = shared.group();
  const revisions = [read.revision, write.revision];
  swap('discarded');
  expect(read.output).toBe(screen.a.output);
  expect([read.revision, write.revision]).toEqual(revisions);
  swap('submitted');
  expect(wet.read).toBe(read);
  expect(wet.write).toBe(write);
  expect(read.output).toBe(screen.b.output);
  expect(write.view).toBe(screen.a.view);
  expect(read.layers).toBe(screen.b.layers);
  expect(write.levels).toBe(screen.a.levels);
  expect(shared.resolve()).toEqual([screen.b.output, screen.a.output]);
  expect(read.revision).toBeGreaterThan(revisions[0]);
  expect(write.revision).toBeGreaterThan(revisions[1]);
  expect(shared.group()).not.toBe(first);
  swap();
  expect(shared.group()).toBe(first);
  const before = read.revision;
  size.width++;
  screen.fit();
  expect(read.region).toBe(region);
  expect(region.width).toBe(5);
  expect(read.revision).toBeGreaterThan(before);
  expect(shared.group()).not.toBe(first);
});

it('rejects aliasing, transient targets, different roots, specs and active or full extents', () => {
  const { root } = recordingRoot();
  const size = { width: 4, height: 4 };
  const first = targets.create(root, size, {
    a: targets.HDR,
    b: targets.HDR,
    ms: specs.scene,
    ms2: specs.scene,
    tile: specs.tile,
    tile2: specs.tile,
  });
  const { a, b, ms, tile } = first;
  expect(() => targets.pair(a, a)).toThrow('distinct');
  expect(() => targets.pair(ms, first.ms2)).toThrow('persistent');
  // @ts-expect-error transient targets are not persistent
  expect(() => targets.pair(tile, first.tile2)).toThrow('persistent');
  const other = targets.create(recordingRoot().root, size, { a: targets.HDR });
  expect(() => targets.pair(a, other.a)).toThrow('same root');
  const second = targets.create(root, { width: 8, height: 4 }, { a: targets.HDR });
  const active = targets.create(root, size, { a: targets.HDR }, { resolution: 0.5 });
  const different = targets.create(root, size, { a: { ...targets.HDR, scale: 0.5 } });
  expect(() => targets.pair<targets.PersistentSpec>(a, different.a)).toThrow(
    'matching target specs',
  );
  first.fit();
  second.fit();
  active.fit();
  expect(() => targets.pair(a, second.a).read.output).toThrow('extents');
  expect(() => targets.pair(a, active.a).write.view).toThrow('extents');
  const wet = targets.pair(a, b);
  expect(() => targets.pair(a, wet.read).read.output).toThrow('distinct backing');
});

it('accepts explicit defaults on one pair side and follows a resolution controller without reallocating', () => {
  const { root } = recordingRoot();
  const detail = targets.resolution(fake().timing, { budget: 8 });
  const screen = targets.create(
    root,
    { width: 8, height: 8 },
    {
      a: targets.HDR,
      b: {
        ...targets.HDR,
        render: true,
        layers: 1,
        samples: 1,
        scale: 1,
        mips: 1,
        storage: false,
        transient: false,
      },
    },
    { resolution: detail },
  );
  const wet = targets.pair(screen.a, screen.b);
  screen.fit();
  const output = wet.read.output;
  detail.scale = 0.5;
  expect(screen.fitted).toBe(false);
  expect(screen.fit()).toBe(false);
  expect(wet.read.region.width).toBe(4);
  expect(wet.read.output).toBe(output);
});

it('rejects non-finite or non-positive target scale and resolution', () => {
  const { root } = recordingRoot();
  const size = { width: 16, height: 16 };

  for (const bad of [0, -0.5, Number.NaN, Number.POSITIVE_INFINITY]) {
    expect(() => targets.create(root, size, { hdr: { ...targets.HDR, scale: bad } })).toThrow(
      RangeError,
    );
    expect(() => targets.create(root, size, { hdr: targets.HDR }, { resolution: bad })).toThrow(
      RangeError,
    );
  }

  let scale = 1;
  const dynamic = targets.create(root, size, { hdr: targets.HDR }, { resolution: () => scale });
  dynamic.fit();
  scale = 0;
  expect(() => dynamic.fit()).toThrow(RangeError);
});

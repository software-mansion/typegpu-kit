import { tgpu, d, std, type SampledFlag, type StorageFlag } from 'typegpu';
import { afterEach, describe, expect, expectTypeOf, it, vi } from 'vitest';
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

describe('target sets', () => {
  it('sizes, mips and samples each target, transient and memoryless where it can be', () => {
    const { screen, raw } = setup();
    expect([screen.width, screen.height, raw('hdr').width, raw('hdr').height]).toEqual([
      101, 50, 101, 50,
    ]);
    expect([raw('bloom').width, raw('bloom').height, raw('bloom').mipLevelCount]).toEqual([
      51, 25, 3,
    ]);
    expect(raw('scene').sampleCount).toBe(4);
    expect(raw('hdr').label).toBe('hdr');
    const transient = targets
      .entries(screen)
      .map(([, each]) => 'transient' in each && each.transient);
    expect(transient).toEqual([true, false, true, false, false, false, true]);
    expect(screen.memoryless).toBe(true);
    const { TRANSIENT_ATTACHMENT, RENDER_ATTACHMENT, TEXTURE_BINDING } = GPUTextureUsage;
    expect(raw('depth').usage).toBe(TRANSIENT_ATTACHMENT | RENDER_ATTACHMENT);
    expect(raw('hdr').usage & TEXTURE_BINDING).not.toBe(0);
    expect(raw('kept').usage & TRANSIENT_ATTACHMENT).toBe(0);
    expect(screen.bloom.levels[2]).toEqual({ baseMipLevel: 2, mipLevelCount: 1 });

    const plain = setup(false);
    expect(plain.screen.memoryless).toBe(false);
    const { COPY_SRC, COPY_DST } = GPUTextureUsage;
    expect(plain.raw('scene').usage).toBe(RENDER_ATTACHMENT | COPY_SRC | COPY_DST);
  });

  it('rebuilds the whole set when the size changes, and only then, retrying after a throw', () => {
    const { root, size, screen, raw } = setup();
    const old = raw('hdr');
    const view = screen.hdr.view;
    expect(screen.fit()).toBe(false);
    expect(screen.hdr.view).toBe(view);
    size.width = 200;
    expect(screen.fit()).toBe(true);
    expect([old.destroyed, raw('hdr').destroyed, raw('hdr').width]).toEqual([true, false, 200]);

    const createTexture = root.createTexture.bind(root);
    let made = 0;
    root.createTexture = ((descriptor: never) => {
      if (++made === 2) throw new Error('out of memory');
      return createTexture(descriptor);
    }) as never;
    size.width = 300;
    expect(() => screen.fit()).toThrow('out of memory');
    expect(screen.fitted).toBe(false);
    expect(screen.fit()).toBe(true);
    expect(screen.hdr.output.props.size).toEqual([300, 50]);

    // No more mips than the size has
    const small = { width: 16, height: 9 };
    const chain = targets.create(root, small, { chain: { format: 'rgba16float', mips: 8 } });
    chain.fit();
    expect(chain.chain.levels).toHaveLength(5);
    small.width = 1024;
    chain.fit();
    expect(root.unwrap(chain.chain.output).mipLevelCount).toBe(8);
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
    expect([create.mock.calls.length, screen.fitted, Object.getPrototypeOf(screen)]).toEqual([
      0,
      false,
      null,
    ]);
    expect(targets.entries(screen).map(([name]) => name)).toEqual(['output', 'view', 'schema']);
    expect(['part' in schema, '$' in schema, 'fitted' in output]).toEqual([false, false, false]);
    expect(() => output.output).toThrow("Target 'output'");
    expect(() => view.view).toThrow("Target 'view'");
    const part = output.part;
    expect(screen.fit()).toBe(true);
    const [revision, old] = [output.revision, output.output];
    size.width++;
    screen.fit();
    expect([screen.output, output.part]).toEqual([output, part]);
    expect(output.revision).toBeGreaterThan(revision);
    expect(output.output).not.toBe(old);
    screen[Symbol.dispose]();
    expect(screen.fitted).toBe(false);
    expect(() => output.output).toThrow("Target 'output'");

    const named = targets.create(root, { width: 4, height: 4 }, {
      ['__proto__']: { format: 'rgba8unorm' },
    } as Record<string, targets.Spec>);
    named.fit();
    expect(targets.entries(named).map(([name]) => name)).toEqual(['__proto__']);
    expect(named.__proto__.region).toEqual({ width: 4, height: 4, pixelRatio: 1 });
  });

  it('refuses specs it cannot make, at the spec, keeping the other targets typed', () => {
    const { root } = recordingRoot();
    const size = { width: 1, height: 1 };
    const make = (spec: object) => () =>
      targets.create(root, size, { bad: { format: 'rgba8unorm', ...spec } });
    expect(make({ transient: true, sampled: true })).toThrow("Target 'bad' is transient");
    expect(make({ samples: 4, mips: 3 })).toThrow("Target 'bad' is multisampled");
    expect(make({ samples: 4, storage: true })).toThrow("Target 'bad' is multisampled");
    expect(make({ layers: 0 })).toThrow('needs 1 to 256 layers, got 0');
    expect(make({ layers: 257 })).toThrow(RangeError);
    expect(make({ layers: 2, mips: 2 })).toThrow(
      'Omit `layers` to set `samples` or `mips` above 1.',
    );
    for (const bad of [0, -0.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(make({ scale: bad })).toThrow(RangeError);
      expect(() => targets.create(root, size, { hdr: targets.HDR }, { resolution: bad })).toThrow(
        RangeError,
      );
    }
    for (const key of ['width', 'height', 'pixelRatio', 'fitted', 'memoryless', 'fit', 'destroy']) {
      expect(() => targets.create(root, size, { [key]: targets.HDR })).toThrow(
        `'${key}' is a member`,
      );
    }

    const rejected = () => {
      // @ts-expect-error a transient target can't be sampled
      targets.create(root, size, { bad: { format: 'rgba8unorm', transient: true, sampled: true } });
      // @ts-expect-error a depth format has no storage binding
      targets.create(root, size, { depth: { format: 'depth24plus', storage: true } });
      // @ts-expect-error reserved set member
      targets.create(root, size, { width: targets.HDR });
      const misspelt = targets.create(root, size, {
        hdr: { format: 'rgba16float', sampled: true },
        // @ts-expect-error not a field of a spec
        depth: { format: 'depth24plus', smapled: true },
      });
      expectTypeOf(misspelt.hdr.output).toExtend<SampledFlag>();
      const screen = targets.create(root, size, {
        output: targets.HDR,
        // @ts-expect-error a target named output must not hide an unknown key
        hdr: { ...targets.HDR, smapled: true },
      });
      expectTypeOf(screen.output).toExtend<targets.Rendered>();
    };
    void rejected;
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
    expect(screen.cascades.layers[2]).toEqual({
      dimension: '2d',
      arrayLayerCount: 1,
      baseArrayLayer: 2,
    });
    expect(screen.cascades.layers[0]).toBe(screen.cascades.view);
    expect(screen.flat.layers).toEqual([screen.flat.view]);
  });

  it('keeps storage-only targets free of attachment usage and attachment members', () => {
    const { root } = recordingRoot();
    const size = { width: 8, height: 8 };
    const field = {
      format: 'rgba16float',
      storage: true,
      render: false,
      sampled: true,
      mips: 2,
      layers: 2,
    } as const;
    const screen = targets.create(root, size, {
      field,
      stored: { format: 'rgba16float', storage: true },
    });
    screen.fit();
    expectTypeOf(screen.field.output).toExtend<StorageFlag & SampledFlag>();
    expectTypeOf(screen.field).not.toHaveProperty('view');
    expectTypeOf(screen).toExtend<targets.Targets>();
    for (const key of ['view', 'levels', 'layers', 'transient'])
      expect(key in screen.field).toBe(false);
    expect(Object.keys(screen.field.part.entries)).toEqual(['field']);
    const raw = root.unwrap(screen.field.output);
    expect(raw.usage & GPUTextureUsage.RENDER_ATTACHMENT).toBe(0);
    expect(raw.usage & GPUTextureUsage.STORAGE_BINDING).toBeTruthy();
    expect(raw.mipLevelCount).toBe(2);
    expect(root.unwrap(screen.stored.output).usage & GPUTextureUsage.STORAGE_BINDING).not.toBe(0);
  });

  it('infers sampled schemas and names missing fills', () => {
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
    const wgsl = tgpu.resolve([root.pipe(shared.inject()).createComputePipeline({ compute })]);
    expect(wgsl).toContain('part0_hdr');
  });

  it.each([true, false])('selects float sample types with float32-filterable = %s', (enabled) => {
    const { root } = recordingRoot({ features: enabled ? ['float32-filterable'] : [] });
    const size = { width: 2, height: 2 };
    const screen = targets.create(root, size, {
      ms: { ...targets.HDR, samples: 4 },
      r: { format: 'r32float', sampled: true },
      rgba: { format: 'rgba32float', sampled: true },
      depth: { format: 'depth24plus-stencil8', sampled: true },
    });
    expect(screen.ms.part.entries.ms).toMatchObject({ sampleType: 'unfilterable-float' });
    for (const key of ['r', 'rgba'] as const) {
      const sampleType = Reflect.get(screen[key].part.entries[key], 'sampleType');
      expect(sampleType).toBe(enabled ? undefined : 'unfilterable-float');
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
});

describe('scaled sizes and regions', () => {
  it('follows a scaled source, rounding up as a spec scale does', () => {
    const { root } = recordingRoot();
    const surface = { width: 200, height: 100 };
    let resolution = 1;
    const color = { format: 'rgba8unorm' } as const;
    const screen = targets.create(
      root,
      targets.scaled(surface, () => resolution),
      {
        color,
        half: { ...color, scale: 1 / 2 },
      },
    );
    screen.fit();
    expect(screen.fit()).toBe(false);
    resolution = 0.5;
    expect(screen.fit()).toBe(true);
    expect([screen.width, screen.height, screen.half.output.props.size]).toEqual([
      100,
      50,
      [50, 25],
    ]);
    surface.width = 300;
    expect(screen.fit()).toBe(true);
    expect(screen.width).toBe(150);

    const odd = { width: 101, height: 49 };
    const scaled = targets.create(root, targets.scaled(odd, 1 / 4), { color });
    const spec = targets.create(root, odd, { color: { ...color, scale: 1 / 4 } });
    const floats = targets.create(root, targets.scaled({ width: 100, height: 50 }, 1.1), { color });
    for (const each of [scaled, spec, floats]) each.fit();
    expect([scaled.color.output.props.size, spec.color.output.props.size]).toEqual([
      [26, 13],
      [26, 13],
    ]);
    expect([floats.width, floats.height]).toEqual([110, 55]);
    expect(targets.scaled({ width: 101, height: 50 }, 0.25)).toMatchObject({
      width: 25.25,
      height: 12.5,
    });
  });

  it('draws a region at a new resolution without making textures or measuring a kept size', () => {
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
    const { region: color } = screen.color;
    const { region: half } = screen.half;
    const texture = screen.color.output;
    const sizes = () => [color.width, color.height, half.width, half.height];
    expect(sizes()).toEqual([200, 101, 100, 51]);
    resolution = 0.5;
    expect(sizes()).toEqual([200, 101, 100, 51]);
    expect(screen.fit()).toBe(false);
    expect(screen.color.output).toBe(texture);
    expect(sizes()).toEqual([100, 51, 50, 26]);

    const measured = vi.spyOn(screen.color.output, 'props', 'get');
    screen.fit();
    expect(measured).not.toHaveBeenCalled();
    resolution = 2;
    screen.fit();
    expect(measured).toHaveBeenCalled();
    expect(sizes()).toEqual([200, 101, 100, 51]);
    resolution = 0.5;
    surface.width = 300;
    expect(screen.fit()).toBe(true);
    expect(screen.color.region).toBe(color);
    expect([color.width, color.height]).toEqual([150, 51]);
    resolution = 0;
    expect(() => screen.fit()).toThrow(RangeError);
  });
});

describe('target pairs', () => {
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
    expect([wet.read, wet.write]).toEqual([read, write]);
    expect([read.output, write.view, read.layers, write.levels]).toEqual([
      screen.b.output,
      screen.a.view,
      screen.b.layers,
      screen.a.levels,
    ]);
    expect(shared.resolve()).toEqual([screen.b.output, screen.a.output]);
    expect(read.revision).toBeGreaterThan(revisions[0]!);
    expect(shared.group()).not.toBe(first);
    swap();
    expect(shared.group()).toBe(first);
    const before = read.revision;
    size.width++;
    screen.fit();
    expect([read.region, region.width]).toEqual([region, 5]);
    expect(read.revision).toBeGreaterThan(before);
    expect(shared.group()).not.toBe(first);
  });

  it('rejects aliasing, transient targets, different roots, specs and extents', () => {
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
    for (const each of [first, second, active]) each.fit();
    expect(() => targets.pair(a, second.a).read.output).toThrow('extents');
    expect(() => targets.pair(a, active.a).write.view).toThrow('extents');
    expect(() => targets.pair(a, targets.pair(a, b).read).read.output).toThrow('distinct backing');
  });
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

const controller = () => {
  const { timing, add } = fake();
  return { add, detail: targets.resolution(timing, { budget: 6, range: [0.3, 1] }) };
};

describe('resolution', () => {
  it('steps down to near the budget, again if time that does not scale needs it, then up', () => {
    const pixels = controller();
    // Aiming for 85% of the budget: 12 s² = 5.1 at s ≈ 0.65, then a second later 0.7 fits too
    const scales = run(pixels.detail, pixels.add, 1200, (s) => 12 * s * s);
    expect([moves(scales), scales.at(-1)]).toEqual([[11, 71], 0.7]);

    // 12 ms at 1 guesses 0.65, which costs 6.8 ms; the next median, of frames drawn at 0.65, steps again
    const fixed = controller();
    const steps = run(fixed.detail, fixed.add, 1200, (s) => 3 + 9 * s * s);
    expect(moves(steps)).toEqual([11, 22]);
    expect(3 + 9 * steps.at(-1)! ** 2).toBeLessThan(6);
  });

  it('climbs from a low scale set after create, a second at each, never past the budget', () => {
    for (const [start, cost, climbed] of [
      // 1 ms that doesn't scale
      [0.5, (s: number) => 1 + 8 * s * s, [0.65, 0.7, 0.75]],
      // 4.5 ms that doesn't, as on a GPU that lowers its clock: pixels alone show no room at 0.3
      [0.3, (s: number) => 4.5 + s * s, [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]],
    ] as const) {
      const { detail, add } = controller();
      detail.scale = start;
      const scales = run(detail, add, 1000, cost);
      const steps = moves(scales);
      expect(steps.map((i) => scales[i])).toEqual(climbed);
      expect(steps[1]! - steps[0]!).toBeGreaterThanOrEqual(60);
      expect(cost(scales.at(-1)!)).toBeLessThan(6);
    }
  });

  it('rides out noise and spikes, trying the step above less and less often', () => {
    const { detail, add } = controller();
    const noise = [1, 1.2, 0.85, 1.1, 0.9, 1.25, 0.8];
    // A 100 µs grain, as Chrome rounds timestamps, and a stall of three times the cost every 50
    const scales = run(detail, add, 8000, (s, i) => {
      const ms = 10 * s * s * noise[i % noise.length]! * (i % 50 === 0 ? 3 : 1);
      return Math.round(ms * 10) / 10;
    });
    // 0.75 runs over on noise; each try comes after twice the hold of the last, up to 40 seconds
    const tries = moves(scales).filter((i) => scales[i] === 0.75);
    const gaps = tries.slice(1).map((i, k) => i - tries[k]!);
    expect(gaps.length).toBe(3);
    expect(gaps[0]).toBeGreaterThan(1200);
    for (const gap of gaps.slice(1)) {
      expect(gap).toBeGreaterThan(2400);
      expect(gap).toBeLessThan(2600);
    }
    expect(scales.at(-1)).toBe(0.7);
  });

  it('keeps away from a scale that ran over budget for a while', () => {
    const { detail, add } = controller();
    detail.scale = 0.7;
    // A cliff the model can't see: past 0.7, the frame costs more than twice as much
    const scales = run(detail, add, 4000, (s) => (s > 0.7 ? 7 : 3));
    // Up, back down twice, up to the step below the scale that ran over, then held twice as long
    const steps = moves(scales);
    const cycle = [0.9, 0.75, 0.6, 0.7];
    expect(steps.map((i) => scales[i])).toEqual([...cycle, ...cycle, ...cycle]);
    expect(steps[4]! - steps[0]!).toBeGreaterThan(1200);
    expect(steps[8]! - steps[4]!).toBeGreaterThan(2400);
  });

  it('ignores samples of frames drawn before a scale is set, judging the newest', () => {
    const { detail, add } = controller();
    // Eight slow samples at full scale fall short of a median, then the scale is set by hand
    for (let i = 0; i < 8; i++) {
      detail.update(at(i));
      add(20, i);
    }
    detail.update(at(8));
    detail.scale = 0.5;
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

    const newest = controller();
    for (let i = 0; i < 4; i++) newest.add(i === 3 ? 20 : 1, i);
    newest.detail.update(at(4));
    for (let i = 5; i < 13; i++) {
      newest.add(20, i);
      newest.detail.update(at(i));
    }
    // 20 ms at full scale guesses 0.5 for 5.1 ms
    expect(newest.detail.scale).toBe(0.5);
  });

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
    expect(() => scaleAfter(false, { ...fallback, choose }, ...every(16))).toThrow(
      'must be finite',
    );
  });

  it('budgets from the display interval it measures from the shortest recent frames', () => {
    const { timing, add } = fake();
    let share = 0.72;
    let clock = 0;
    const detail = targets.resolution(timing, {
      budget: (interval) => share * interval,
      range: [0.3, 1],
      now: () => clock,
    });
    // 10 ms at full scale fits the 12 ms of a 60 Hz display, then one twice as fast leaves 6 ms
    const scales = run(detail, add, 2000, (s) => 10 * s * s, {
      arrive: (i) => void (clock += i < 1000 ? 1000 / 60 : 1000 / 120),
    });
    expect(scales[999]).toBe(1);
    expect(scales.at(-1)).toBeLessThan(0.8);
    share = Number.NaN;
    expect(() => run(detail, add, 20, () => 1, { start: 2000 })).toThrow('budget must be');

    const measuring = fake();
    let measured = 0;
    let now = 0;
    const display = targets.resolution(measuring.timing, {
      budget: (interval) => (measured = interval),
      now: () => now,
    });
    let index = 0;
    const after = (...elapsed: number[]) => {
      for (const ms of elapsed) {
        now += ms;
        measuring.add(1, index);
        display.update(at(index++));
      }
      return measured;
    };
    const [slow, fast] = [1000 / 60, 1000 / 120];
    expect(after(...Array<number>(12).fill(slow))).toBeCloseTo(slow, 9);
    // One short frame alone does not move it, a second does
    expect(after(fast)).toBeCloseTo(slow, 9);
    expect(after(fast)).toBeCloseTo(fast, 9);
    // One early frame in a burst, then frames that miss every other refresh
    expect(after(fast, 1, fast)).toBeCloseTo(fast, 9);
    const missing = after(slow, slow, slow);
    expect(missing).toBeGreaterThan(fast);
    expect(missing).toBeLessThan(1000 / 119);
  });

  it('clamps a scale set by hand, rejects what it cannot follow and keeps targets on refit', () => {
    const { timing } = fake();
    const detail = targets.resolution(timing, { budget: 6, range: [0.4, 0.9] });
    expect(detail.scale).toBe(0.9);
    detail.scale = 2;
    expect(detail.scale).toBe(0.9);
    detail.scale = 0.1;
    expect(detail.scale).toBe(0.4);
    expect(() => (detail.scale = Infinity)).toThrow('scale must be finite');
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

    const { root } = recordingRoot();
    const following = targets.resolution(fake().timing, { budget: 8 });
    const explicit = {
      render: true,
      layers: 1,
      samples: 1,
      scale: 1,
      mips: 1,
      storage: false,
      transient: false,
    } as const;
    const screen = targets.create(
      root,
      { width: 8, height: 8 },
      { a: targets.HDR, b: { ...targets.HDR, ...explicit } },
      { resolution: following },
    );
    const wet = targets.pair(screen.a, screen.b);
    screen.fit();
    const output = wet.read.output;
    following.scale = 0.5;
    expect([screen.fitted, screen.fit(), wet.read.region.width]).toEqual([false, false, 4]);
    expect(wet.read.output).toBe(output);
  });
});

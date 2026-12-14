import { randf } from '@typegpu/noise';
import { d, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as grid from '../src/grid.ts';
import { recordingRoot } from '../src/testing.ts';

const Item = d.struct({ position: d.vec3f });

function setup(
  options: Partial<
    Extract<grid.Options<typeof Item>, { capacity: number; item: typeof Item }>
  > = {},
  workgroups?: number,
) {
  const recording = recordingRoot({
    limits: workgroups ? { maxComputeWorkgroupsPerDimension: workgroups } : {},
  });
  const { root } = recording;
  const places = root.createReadonly(d.arrayOf(d.vec3f, 256));

  const cells = grid.create(root, {
    capacity: 256,
    low: d.vec3f(-4, 0, -4),
    size: d.vec3f(8, 2, 8),
    sight: 1,
    item: Item,
    alive: (i) => {
      'use gpu';
      return i % 2 === 0;
    },
    position: (i) => {
      'use gpu';
      return d.vec3f(places.$[i]);
    },
    itemOf: (i) => {
      'use gpu';
      return Item({ position: places.$[i] });
    },
    ...options,
  });

  return { recording, root, cells };
}

/** One step that sorts the grid in a compute pass of its own encoder, and submits. */
function step(root: TgpuRoot, cells: Pick<grid.Grid<never>, 'sort'>) {
  const encoder = root.createCommandEncoder();
  const pass = encoder.beginComputePass();
  cells.sort(pass);
  pass.end();
  encoder.submit();
}

// Emptying the last sort's ranges first, then finding the new ones and copying the items
const around = (...binning: string[]) => [
  'begin-compute',
  'dispatch-indirect',
  ...binning,
  'dispatch',
  'dispatch-indirect',
  'end-compute',
  'submit',
];

describe('grid', () => {
  it("sorts in the caller's pass, submits nothing of its own and creates nothing once warm", () => {
    // Counting, sizing, reserving per line and scattering
    const counted = setup();
    const dispatcher = { dispatchWorkgroupsIndirect: () => {} };
    expect(() => counted.cells.dispatch(dispatcher)).toThrow('Record sort(pass)');
    step(counted.root, counted.cells);
    counted.cells.dispatch(dispatcher);
    expect(counted.recording.log.events).toEqual(
      around('dispatch', 'dispatch', 'dispatch-indirect', 'dispatch'),
    );

    step(counted.root, counted.cells);
    const warm = counted.recording.log.counts();
    step(counted.root, counted.cells);
    expect(counted.recording.log.counts()).toEqual(warm);

    // Keys, then one 8-bit pass for 128 keys: count, scan, scatter
    const sorted = setup({ binning: grid.radix });
    step(sorted.root, sorted.cells);
    expect(sorted.recording.log.events).toEqual(around(...Array<string>(4).fill('dispatch')));
  });

  it('allocates the four block buffers only on request', () => {
    const plain = setup();
    const blocked = setup({ blocks: true });
    step(plain.root, plain.cells);
    step(blocked.root, blocked.cells);
    expect(blocked.recording.log.counts().buffers - plain.recording.log.counts().buffers).toBe(4);
    expect(() => plain.cells.dispatchBlocks({ dispatchWorkgroupsIndirect() {} })).toThrow('blocks');
    expect(plain.cells.sorted.capacity).toBe(256);
    expect(plain.cells.sorted.workgroupSize).toBe(64);
  });

  it('accepts one live source or dense list and rejects mixed inputs', () => {
    const { root } = recordingRoot();
    const common = { low: d.vec3f(), size: d.vec3f(2), sight: 1, position: () => d.vec3f() };
    const list = { capacity: 2, count: () => 1, slot: () => 99 };
    const live = { capacity: 100, alive: () => true };
    expect(() => {
      // @ts-expect-error -- a list supplies its own capacity and slots
      grid.create(root, { ...common, list, ...live });
    }).toThrow('either list or a live source');
    expect(() => {
      // @ts-expect-error -- dense inputs use list
      grid.create(root, { ...common, rows: list });
    }).toThrow('spread `...table.live()`');
  });

  it('lets a kernel walk it with nothing piped', () => {
    const { root, cells } = setup();
    const probe = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      randf.seed(0.5);
      const range = cells.range(cells.walk(d.vec3f()), 0);
      if (range.count > 0) cells.neighbour(range, 0);
    });

    expect(() => root.createComputePipeline({ compute: probe }).initSync()).not.toThrow();
  });

  it('keeps no copies without `item`, and still finds slots', () => {
    const kept = setup();
    step(kept.root, kept.cells);

    const { root, log } = recordingRoot();
    const places = root.createReadonly(d.arrayOf(d.vec3f, 256));
    const cells = grid.create(root, {
      capacity: 256,
      alive: () => {
        'use gpu';
        return true;
      },
      low: d.vec3f(-4, 0, -4),
      size: d.vec3f(8, 2, 8),
      sight: 1,
      position: (i) => {
        'use gpu';
        return d.vec3f(places.$[i]);
      },
    });
    step(root, cells);
    expect(log.counts().buffers).toBe(kept.recording.log.counts().buffers - 1);

    const kernel = (read: (index: number) => unknown) =>
      tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        const range = cells.range(cells.around(d.vec3f()), 0);
        if (range.count > 0) read(range.first);
      });
    const build = (read: (index: number) => unknown) => () =>
      root.createComputePipeline({ compute: kernel(read) }).initSync();
    expect(build(cells.slotAt)).not.toThrow();
    expect(build(cells.neighbourAt)).toThrow('This grid keeps no items to read.');
  });

  it('binds two storage buffers for a walk, and a third for slot', async () => {
    const { recording, root, cells } = setup();
    const storage = () => recording.log.shaders.at(-1)!.match(/var<storage/g)!.length;
    const walked = root.createMutable(d.u32);

    const walk = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      randf.seed(0.5);
      const range = cells.range(cells.walk(d.vec3f()), 0);
      if (range.count > 0) walked.$ = d.u32(cells.neighbour(range, 0).position.x);
    });
    const slotted = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      randf.seed(0.5);
      const range = cells.range(cells.walk(d.vec3f()), 0);
      if (range.count > 0)
        walked.$ = cells.slot(range, 0) + d.u32(cells.neighbour(range, 0).position.x);
    });

    const injected = root.pipe(cells.inject());
    await injected.createComputePipeline({ compute: walk }).initAsync();
    expect(storage()).toBe(3); // and `walked`
    await injected.createComputePipeline({ compute: slotted }).initAsync();
    expect(storage()).toBe(4);
  });

  it('counts, scatters and bounds only up to the span, with one group to empty the last keys', () => {
    let span = 64;
    const { cells } = setup({ span: () => span });
    const sizes: number[] = [];
    const pass = {
      setPipeline: () => {},
      dispatchWorkgroups: (x: number) => sizes.push(x),
      dispatchWorkgroupsIndirect: () => {},
    } as unknown as TgpuComputePass;
    const sorted = () => {
      sizes.length = 0;
      cells.sort(pass);
      return [...sizes];
    };

    // Count, size, scatter, then bound one key past the span. Scatter loops to empty the rest
    expect([sorted(), sorted()]).toEqual([
      [1, 1, 1, 2],
      [1, 1, 1, 2],
    ]);
    span = 200;
    expect(sorted()).toEqual([4, 1, 4, 4]);
    span = 0;
    expect([sorted(), sorted()]).toEqual([
      [1, 1, 1],
      [1, 1, 1],
    ]);
  });

  it('refuses a sight of 0 and a capacity past the device, but sorts a box of more cells', () => {
    expect(() => setup({ sight: 0 })).toThrow('grid.create: `sight` must be above 0, got 0.');
    expect(() => setup({ capacity: 257 }, 4)).toThrow('The largest capacity it allows is 256.');
    const size = d.vec3f(16, 2, 16);
    expect(() => setup({ size }, 4)).toThrow('occupied lines');
    expect(() => setup({ size, blocks: true, binning: grid.radix }, 4)).toThrow('listed blocks');
    // At most four lines can hold items, even in a box of many more cells.
    const { root, cells } = setup({ size, capacity: 4 }, 4);
    step(root, cells);
  });
});

it('checks cell storage and the aligned item copies before allocating buffers', () => {
  const { root, log } = recordingRoot({ limits: { maxStorageBufferBindingSize: 100 } });
  const options = {
    capacity: 8,
    low: d.vec3f(),
    sight: 1,
    position: () => d.vec3f(),
    alive: () => true,
  };
  expect(() => grid.create(root, { ...options, size: d.vec3f(3) })).toThrow(
    'cell ranges takes 216 bytes',
  );
  expect(() =>
    grid.create(root, { ...options, size: d.vec3f(1), item: d.vec3f, itemOf: options.position }),
  ).toThrow('item copies takes 128 bytes');
  expect(log.counts().buffers).toBe(0);
});

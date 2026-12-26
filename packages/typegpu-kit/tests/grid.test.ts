import { randf } from '@typegpu/noise';
import { d, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import * as grid from '../src/grid.ts';
import * as rows from '../src/rows.ts';
import { recordingRoot } from '../src/testing.ts';

const Item = d.struct({ position: d.vec3f });
const BOX = { low: d.vec3f(-4, 0, -4), size: d.vec3f(8, 2, 8), sight: 1 };

const origin = () => {
  'use gpu';
  return d.vec3f();
};

function setup(live: Partial<rows.Live> = {}, box: Partial<typeof BOX> = {}, workgroups?: number) {
  const recording = recordingRoot({
    limits: workgroups ? { maxComputeWorkgroupsPerDimension: workgroups } : {},
  });
  const { root } = recording;
  const places = root.createReadonly(d.arrayOf(d.vec3f, 256));
  const position = (i: number) => {
    'use gpu';
    return d.vec3f(places.$[i]);
  };
  const source: rows.Live = { capacity: 256, ...live };
  const cells = grid.create(root, source, {
    ...BOX,
    ...box,
    item: Item,
    position,
    itemOf: (i) => {
      'use gpu';
      return Item({ position: places.$[i] });
    },
  });
  return { recording, root, cells, source, position };
}

/** One step that sorts the grid in a compute pass of its own encoder, and submits. */
function step(root: TgpuRoot, cells: Pick<grid.Grid<never>, 'sort'>) {
  const encoder = root.createCommandEncoder();
  const pass = encoder.beginComputePass();
  cells.sort(pass);
  pass.end();
  encoder.submit();
}

it("sorts in the caller's pass over the span, and creates nothing once warm", () => {
  let span = 200;
  const { root, recording, cells } = setup({ span: () => span });
  const sizes: number[] = [];
  const pass = {
    setPipeline: () => {},
    dispatchWorkgroups: (x: number) => sizes.push(x),
    dispatchWorkgroupsIndirect: () => {},
  } as unknown as TgpuComputePass;
  expect(() => cells.sorted.dispatch(pass)).toThrow('Record sort(pass)');
  cells.sort(pass);
  cells.sorted.dispatch(pass);
  span = 0;
  cells.sort(pass);
  // Twice over the box's 16 lines, and twice over the span
  expect(sizes).toEqual([16, 4, 1, 16, 4, 16, 1, 16]);

  step(root, cells);
  const warm = recording.log.counts();
  step(root, cells);
  expect(recording.log.counts()).toEqual(warm);
});

it('binds two storage buffers for a walk, a third for its slots, and needs nothing piped', async () => {
  const { recording, root, cells } = setup();
  const storage = () => recording.log.shaders.at(-1)!.match(/var<storage/g)!.length;
  const walked = root.createMutable(d.u32);
  const probe = (read: (near: d.ref<grid.Walk>) => number) =>
    root
      .createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
          'use gpu';
          randf.seed(0.5);
          const near = d.ref(cells.walk(d.vec3f()));
          if (cells.next(near)) walked.$ = read(near);
        }),
      })
      .initAsync();
  await probe((near) => {
    'use gpu';
    return d.u32(cells.neighbour(near).position.x);
  });
  expect(storage()).toBe(3); // and `walked`
  await probe((near) => {
    'use gpu';
    return cells.slot(near) + d.u32(cells.neighbour(near).position.x);
  });
  expect(storage()).toBe(4);
});

it('keeps no copies without `item`, and says so to a shader that reads one', () => {
  const kept = setup();
  const { log, root } = recordingRoot();
  const bare = grid.create(root, { capacity: 256 }, { ...BOX, position: origin });
  step(kept.root, kept.cells);
  step(root, bare);
  // Besides its places, the first grid holds the copies
  expect(kept.recording.log.counts().buffers - log.counts().buffers).toBe(2);
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const near = d.ref(bare.around(d.vec3f()));
    if (bare.next(near)) bare.neighbour(near);
  });
  expect(() => root.createComputePipeline({ compute: kernel }).initSync()).toThrow(
    'This grid keeps no items to read.',
  );
});

it('refuses a sight of 0 and sizes past the device before it allocates', () => {
  expect(() => setup({}, { sight: 0 })).toThrow('grid.create: `sight` must be above 0, got 0.');
  expect(() => setup({ capacity: 257 }, {}, 4)).toThrow('The largest capacity it allows is 256.');
  const size = d.vec3f(16, 2, 16);
  expect(() => setup({}, { size }, 4)).toThrow('occupied lines');
  // At most four lines can hold items, even in a box of many more cells
  setup({ capacity: 4 }, { size }, 4);

  const { root, log } = recordingRoot({ limits: { maxStorageBufferBindingSize: 100 } });
  const options = { low: d.vec3f(), sight: 1, position: () => d.vec3f() };
  expect(() => grid.create(root, { capacity: 8 }, { ...options, size: d.vec3f(3) })).toThrow(
    'cell ranges takes 216 bytes',
  );
  expect(log.counts().buffers).toBe(0);
});

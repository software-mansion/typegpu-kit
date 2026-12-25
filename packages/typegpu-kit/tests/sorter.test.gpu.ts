import { gpuRoot, type GpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import * as sorter from '../src/sorter.ts';

const COUNT = 5000;

/** Sorts `keys` with their indices as the payload and compares with a stable sort on the CPU. */
async function expectSorted(
  root: GpuRoot,
  schema: sorter.Key,
  keys: number[],
  options: sorter.Options,
  order: (a: number, b: number) => number,
) {
  const keyBuffer = root.createBuffer(d.arrayOf(schema, COUNT), keys).$usage('storage');
  const indices = Array.from({ length: COUNT }, (_, i) => i);
  const values = root.createBuffer(d.arrayOf(d.u32, COUNT), indices).$usage('storage');
  const out = options.out ?? { keys: keyBuffer, values };
  const sort = sorter.create(root, keyBuffer, { ...options, values });

  const encoder = root.createCommandEncoder();
  const pass = encoder.beginComputePass();
  sort.sort(pass);
  pass.end();
  encoder.submit();

  const expected = indices.toSorted((a, b) => order(keys[a], keys[b]));
  expect(await out.values!.read()).toEqual(expected);
  expect(await out.keys.read()).toEqual(expected.map((i) => keys[i]));
  sort.destroy();
}

it('sorts u32 keys in place with their payload, keeping ties in order', async () =>
  // Three passes of eight bits end in the scratch copy, which copies back
  expectSorted(
    await gpuRoot({ optionalFeatures: ['subgroups'] }),
    d.u32,
    Array.from({ length: COUNT }, (_, i) => ((i * 7919) % 613) * 6007),
    { keyBits: 24 },
    (a, b) => a - b,
  ));

it('sorts f32 keys descending into other buffers', async () => {
  const root = await gpuRoot();
  const keys = Array.from({ length: COUNT }, (_, i) => Math.round(Math.sin(i) * 64) / 4);
  await expectSorted(
    root,
    d.f32,
    keys,
    {
      direction: 'descending',
      out: {
        keys: root.createBuffer(d.arrayOf(d.f32, COUNT)).$usage('storage'),
        values: root.createBuffer(d.arrayOf(d.u32, COUNT)).$usage('storage'),
      },
    },
    (a, b) => b - a,
  );
});

it('sorts f32 keys within a range in fewer bits, keeping ties in order', async () =>
  expectSorted(
    await gpuRoot(),
    d.f32,
    Array.from({ length: COUNT }, (_, i) => Math.round(Math.cos(i) * 64) / 4),
    { range: [-16, 16], keyBits: 16 },
    (a, b) => a - b,
  ));

it.each([
  ['some', (i: number) => i % 3 === 0 || (i > 1900 && i < 4200)],
  ['none', () => false],
  ['all', () => true],
])('leaves out skipped keys and counts the others when it skips %s', async (_name, culled) => {
  const root = await gpuRoot();
  const keys = Array.from({ length: COUNT }, (_, i) => (culled(i) ? 0xffff : (i * 7919) % 65_000));
  const indices = Array.from({ length: COUNT }, (_, i) => i);
  const keyBuffer = root.createBuffer(d.arrayOf(d.u32, COUNT)).$usage('storage');
  const values = root.createBuffer(d.arrayOf(d.u32, COUNT)).$usage('storage');
  using sort = sorter.create(root, keyBuffer, { values, keyBits: 16, skip: 0xffff });
  const count = root.createBuffer(d.u32).$usage('storage');
  const countMut = count.as('mutable');
  const read = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      countMut.$ = sort.kept();
    }),
  });

  const expected = indices.filter((i) => !culled(i)).toSorted((a, b) => keys[a]! - keys[b]!);
  // The second sort starts from what the first left behind, as every frame does
  for (let frame = 0; frame < 2; frame++) {
    keyBuffer.write(keys);
    values.write(indices);
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    sort.sort(pass);
    pass.setPipeline(read);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.submit();
    expect(await count.read()).toBe(expected.length);
    expect((await values.read()).slice(0, expected.length)).toEqual(expected);
  }
});

it('orders keys into the indices they came from, also when a packed index equals the skipped key', async () => {
  const root = await gpuRoot();
  const inputs = Array.from({ length: COUNT }, (_, i) =>
    i % 7 === 0 ? 0xffff : 0x50000 | ((i * 13) % 521),
  );
  // Index 255 packs with this key's high byte into 0xffff
  inputs[255] = 0xfffe;
  const keys = root.createBuffer(d.arrayOf(d.u32, COUNT), inputs).$usage('storage');
  using sort = sorter.order(root, keys, { skip: 0xffff });
  const encoder = root.createCommandEncoder();
  const pass = encoder.beginComputePass();
  sort.sort(pass);
  pass.end();
  encoder.submit();

  const expected = inputs
    .map((_, i) => i)
    .filter((i) => inputs[i] !== 0xffff)
    .toSorted((a, b) => (inputs[a]! & 0xffff) - (inputs[b]! & 0xffff));
  expect((await keys.read()).slice(0, expected.length)).toEqual(expected);
});

it.each([
  ['alone', {}],
  ['with `skip`', { skip: 9 }],
])('sorts as many elements from the front as `count` says, %s', async (_name, options) => {
  const root = await gpuRoot();
  const wanted = root.createUniform(d.u32);
  const inputs = Array.from({ length: COUNT }, (_, i) => (i % 5 === 0 ? 9 : COUNT + 9 - i));
  const keys = root.createBuffer(d.arrayOf(d.u32, COUNT)).$usage('storage');
  using sort = sorter.order(root, keys, {
    ...options,
    count: () => {
      'use gpu';
      return wanted.$;
    },
  });
  for (const count of [COUNT + 9, 1500, 1, 0, COUNT]) {
    wanted.write(count);
    keys.write(inputs);
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    sort.sort(pass);
    pass.end();
    encoder.submit();
    if (count === 0) expect(await keys.read()).toEqual(inputs);
    const expected = inputs
      .slice(0, count)
      .map((_, i) => i)
      .filter((i) => !('skip' in options) || inputs[i] !== 9)
      .toSorted((a, b) => inputs[a]! - inputs[b]!);
    expect((await keys.read()).slice(0, expected.length)).toEqual(expected);
  }
});

it('sorts values by a count that a kernel wrote', async () => {
  const root = await gpuRoot();
  const wanted = root.createBuffer(d.u32, 1500).$usage('storage');
  const inputs = Array.from({ length: COUNT }, (_, i) => COUNT - i);
  const keys = root.createBuffer(d.arrayOf(d.u32, COUNT), inputs).$usage('storage');
  const indices = inputs.map((_, i) => i);
  const values = root.createBuffer(d.arrayOf(d.u32, COUNT), indices).$usage('storage');
  const read = wanted.as('readonly');
  using sort = sorter.create(root, keys, {
    values,
    count: () => {
      'use gpu';
      return read.$;
    },
  });
  const encoder = root.createCommandEncoder();
  const pass = encoder.beginComputePass();
  sort.sort(pass);
  pass.end();
  encoder.submit();
  expect((await values.read()).slice(0, 1500)).toEqual(indices.slice(0, 1500).toReversed());
});

it('keeps the keys when it sorts 0 of them in an odd number of passes', async () => {
  const root = await gpuRoot();
  const inputs = [5, 3, 9, 1, 7, 2];
  const wanted = root.createUniform(d.u32, 0);
  const keys = root.createBuffer(d.arrayOf(d.u32, inputs.length), inputs).$usage('storage');
  using sort = sorter.create(root, keys, {
    keyBits: 8,
    count: () => {
      'use gpu';
      return wanted.$;
    },
  });
  for (const [count, expected] of [
    [0, inputs],
    [inputs.length, inputs.toSorted((a, b) => a - b)],
  ] as const) {
    wanted.write(count);
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    sort.sort(pass);
    pass.end();
    encoder.submit();
    expect(await keys.read()).toEqual(expected);
  }
});

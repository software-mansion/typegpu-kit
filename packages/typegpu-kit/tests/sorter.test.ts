import { d } from 'typegpu';
import { expect, it, vi } from 'vitest';
import * as sorter from '../src/sorter.ts';
import { recordingRoot } from '../src/testing.ts';

it('gives the scoped compiler the count, scatter, copy and scan pipelines', async () => {
  const { root } = recordingRoot();
  const keys = root.createBuffer(d.arrayOf(d.u32, 256)).$usage('storage');
  using byKey = sorter.create(root, keys, { keyBits: 8 });
  const compile = vi.fn(async () => {});
  await byKey.initAsync(compile);
  expect(compile).toHaveBeenCalledExactlyOnceWith(
    Array.from({ length: 4 }, () => expect.objectContaining({ resourceType: 'compute-pipeline' })),
  );
});

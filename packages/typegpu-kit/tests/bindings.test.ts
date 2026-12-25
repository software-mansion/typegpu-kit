import { d, tgpu } from 'typegpu';
import { expect, it, vi } from 'vitest';
import * as bindings from '../src/bindings.ts';
import { recordingRoot } from '../src/testing.ts';

const layout = bindings.layout({ count: { uniform: d.u32 } });

it('fills two binds independently and reuses a part at another offset', () => {
  const { root } = recordingRoot();
  const a = layout.bind({ count: root.createUniform(d.u32, 1) });
  const b = layout.bind({ count: root.createUniform(d.u32, 2) });
  const out = root.createMutable(d.u32);
  const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    out.$ = a.$.count - b.$.count;
  });
  const forward = bindings.share(root, [a, b]);
  const reverse = bindings.share(root, [b, { part: a }]);
  const resolve = (shared: bindings.Shared) =>
    tgpu.resolve([root.pipe(shared.inject()).createComputePipeline({ compute })]);
  expect(resolve(forward)).toMatch(/part0_count.*-.*part1_count/);
  expect(resolve(reverse)).toMatch(/part1_count.*-.*part0_count/);
  expect(resolve(forward)).toMatch(/part0_count.*-.*part1_count/);
});

it('names the binding or its target when the pipeline lacks a fill', () => {
  const { root } = recordingRoot();
  const count = root.createUniform(d.u32, 1);
  const out = root.createMutable(d.u32);
  function resolve(message?: string) {
    const part = layout.bind({ count }, message);
    const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      out.$ = part.$.count;
    });
    return tgpu.resolve([root.createComputePipeline({ compute })]);
  }
  expect(() => resolve()).toThrow(
    "binding 'count' is read but not shared. Pipe the shared layout into the pipeline, such as `root.pipe(shared.inject())`.",
  );
  expect(() => resolve("target 'hdr' is read but not shared")).toThrow(
    "target 'hdr' is read but not shared",
  );
});

it('caches all four tuples and adds only two groups when one backing changes', () => {
  const { root, log } = recordingRoot();
  const create = vi.spyOn(root, 'createBindGroup');
  const buffers = Array.from({ length: 5 }, (_, i) => root.createUniform(d.u32, i));
  const a = { output: buffers[0] };
  const b = { output: buffers[2] };
  const shared = bindings.share(root, [layout.bind({ count: a }), layout.bind({ count: b })]);
  const cycle = () =>
    [0, 1, 2, 3].map((i) => {
      a.output = buffers[i >> 1];
      b.output = buffers[2 + (i & 1)];
      return root.unwrap(shared.group());
    });
  const groups = cycle();
  expect(new Set(groups).size).toBe(4);
  const warm = log.counts();
  expect(warm.bindGroups).toBe(4);
  cycle().forEach((group, i) => expect(group).toBe(groups[i]));
  expect(log.counts()).toEqual(warm);
  expect(create).toHaveBeenCalledTimes(4);
  buffers[0] = buffers[4];
  cycle();
  expect(create).toHaveBeenCalledTimes(6);
  expect(log.bindGroups).toBe(6);
});

it('follows a handle that swaps, reusing the group each combination had', () => {
  const { root } = recordingRoot();
  const first = root.createUniform(d.u32, 1);
  const handle = { output: first };
  const shared = bindings.share(root, [layout.bind({ count: handle })]);
  const group = shared.group();
  handle.output = root.createUniform(d.u32, 2);
  expect(shared.group()).not.toBe(group);
  handle.output = first;
  expect(shared.group()).toBe(group);
});

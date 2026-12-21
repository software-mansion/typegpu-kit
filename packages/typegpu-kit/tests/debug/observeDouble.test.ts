import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { census } from '../../src/debug/index.ts';
import type { FrameCapture, ModuleEvent, PipelineEvent } from '../../src/debug/recording.ts';
import { recordingRoot } from '../../src/testing.ts';

function setup() {
  const modules: ModuleEvent[] = [];
  const pipelines: PipelineEvent[] = [];
  const resources: string[] = [];
  const frames: FrameCapture[] = [];
  const recording = recordingRoot({
    sink: {
      module: (event) => modules.push(event),
      pipeline: (event) => pipelines.push(event),
      resource: ({ action, kind, label }) => resources.push(`${action} ${kind} ${label}`),
      frame: (capture) => frames.push(capture),
    },
  });
  return { ...recording, modules, pipelines, resources, frames };
}

const Values = d.arrayOf(d.u32, 4);
const layout = tgpu.bindGroupLayout({ values: { storage: Values, access: 'mutable' } });

it('lists each dispatch with its counts and the groups bound as it runs', async () => {
  const { root, modules, pipelines, frames } = setup();
  const buffer = (name: string) => root.createBuffer(Values).$usage('storage').$name(name);
  const group = (name: string) => root.createBindGroup(layout, { values: buffer(name) });
  const [replaced, first, second] = ['replaced', 'first', 'second'].map(group);
  const bump = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    layout.$.values[0] += 1;
  });
  const pipeline = root.createComputePipeline({ compute: bump }).$name('bump');
  await pipeline.initAsync();
  const counts = root.device.createBuffer({ size: 32, usage: GPUBufferUsage.INDIRECT });
  counts.label = 'counts';

  const encoder = root.device.createCommandEncoder();
  const pass = encoder.beginComputePass({ label: 'simulate' });
  pass.setPipeline(root.unwrap(pipeline));
  pass.setBindGroup(0, root.unwrap(replaced));
  pass.setBindGroup(0, root.unwrap(first));
  pass.dispatchWorkgroups(3, 2);
  pass.setBindGroup(0, root.unwrap(second));
  pass.dispatchWorkgroupsIndirect(counts, 16);
  pass.end();
  root.device.queue.submit([encoder.finish()]);

  expect(pipelines.map(({ label, status }) => [label, status])).toEqual([
    ['bump', 'pending'],
    ['bump', 'created'],
  ]);
  expect(pipelines[1]).toMatchObject({ groups: 1, moduleIds: [modules[0].id] });

  const dispatches = frames.at(-1)!.commands.filter(({ kind }) => kind === 'compute');
  expect(
    dispatches.map(({ displayName, uses, workgroups, indirect }) => ({
      displayName,
      uses: uses.map(({ resource, access }) => `${access} ${resource.label}`),
      workgroups,
      indirect,
    })),
  ).toEqual([
    { displayName: 'simulate › bump', uses: ['readwrite first'], workgroups: [3, 2, 1] },
    {
      displayName: 'simulate › bump',
      uses: ['readwrite second', 'read counts'],
      indirect: { buffer: 'counts', offset: 16 },
    },
  ]);
  for (const { moduleIds, pipelineIds } of dispatches) {
    expect(moduleIds).toEqual([modules[0].id]);
    expect(pipelineIds).toEqual([pipelines[0].id]);
  }
});

it('reports the uploads before a submit and the range each buffer copy takes', () => {
  const { root, resources, frames } = setup();
  const { COPY_SRC, COPY_DST } = GPUBufferUsage;
  const { device } = root;
  const from = device.createBuffer({ label: 'from', size: 64, usage: COPY_SRC | COPY_DST });
  const to = device.createBuffer({ label: 'to', size: 64, usage: COPY_DST });

  device.queue.writeBuffer(from, 0, new Uint32Array(4));
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(from, 16, to, 32, 8);
  encoder.copyBufferToBuffer(from, to);
  device.queue.submit([encoder.finish()]);
  to.destroy();

  expect(frames[0].commands.map(({ name, copy }) => [name, copy])).toEqual([
    ['writeBuffer', undefined],
    [
      'copyBufferToBuffer',
      { from: 'from', to: 'to', sourceOffset: 16, destinationOffset: 32, bytes: 8 },
    ],
    [
      'copyBufferToBuffer',
      { from: 'from', to: 'to', sourceOffset: 0, destinationOffset: 0, bytes: 64 },
    ],
  ]);
  expect(frames[0].commands[1].after).toMatchObject([{ from: 0, resource: { label: 'from' } }]);
  expect(resources).toEqual(['created buffer from', 'created buffer to', 'destroyed buffer to']);
});

it('shares its patches with a census', () => {
  const { root, modules } = setup();
  const patched = root.device.createShaderModule;
  const counted = census.create(root);
  expect(root.device.createShaderModule).toBe(patched);

  root.device.createShaderModule({ code: '' });
  counted.destroy();
  root.device.createShaderModule({ code: '' });

  expect(counted.modules).toBe(1);
  expect(modules).toHaveLength(2);
  expect(root.device.createShaderModule).toBe(patched);
});

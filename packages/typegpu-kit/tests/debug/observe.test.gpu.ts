import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { animate } from '../../src/animate.ts';
import {
  createRecorder,
  type DeviceErrorEvent,
  type FrameCapture,
  instrument,
  observe,
  type PipelineEvent,
} from '../../src/debug/recording.ts';
import { create as createFrames } from '../../src/frames.ts';
import * as targets from '../../src/targets.ts';
import { steppedSchedule } from '../../src/testing.ts';
import { gpuRoot } from '../../src/testing/dawn.ts';
import { timestampsRead } from './timestamps.ts';

const patchable = () =>
  [
    [GPUDevice, ['createBuffer', 'createShaderModule', 'createCommandEncoder', 'destroy']],
    [GPUTexture, ['createView', 'destroy']],
    [GPUCommandEncoder, ['beginComputePass', 'finish']],
    [GPUComputePassEncoder, ['setBindGroup', 'dispatchWorkgroups']],
    [GPUQueue, ['submit']],
  ] as const;
const methods = () =>
  patchable().flatMap(([{ prototype }, names]) =>
    names.map((name) => Reflect.get(prototype, name) as unknown),
  );

const dispatches = ({ commands }: FrameCapture) =>
  commands.filter(({ kind }) => kind === 'compute').map(({ workgroups }) => workgroups);

it.each(['panel', 'observer'])(
  'keeps recording for the other when the %s stops first',
  async (first) => {
    await gpuRoot();
    const original = methods();

    const panel = instrument();
    const recorder = createRecorder();
    panel.start(recorder);
    const patched = methods();
    const captures: FrameCapture[] = [];
    const observer = observe({ frame: (capture) => captures.push(capture) });
    expect(methods()).toEqual(patched);

    const root = await gpuRoot();
    const values = root.createMutable(d.arrayOf(d.u32, 4));
    const pipeline = root.createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        values.$[0] += 1;
      }),
    });
    const loop = createFrames(root, (frame) => {
      const pass = frame.encoder.beginComputePass({ label: 'step' });
      pass.setPipeline(pipeline);
      pass.dispatchWorkgroups(2);
      pass.end();
    });
    const schedule = steppedSchedule();
    const animation = animate(loop, { schedule });
    let time = 0;
    const captured = async () => {
      schedule.step((time += 16), (time += 16));
      await timestampsRead(root.device);
      schedule.step((time += 16));
      await timestampsRead(root.device);
    };

    const both = recorder.capture();
    await captured();
    expect(dispatches(await both)).toEqual([[2, 1, 1]]);
    expect(captures.map(dispatches)[0]).toEqual([[2, 1, 1]]);

    if (first === 'panel') {
      panel[Symbol.dispose]();
      const before = captures.length;
      await captured();
      expect(captures.length).toBeGreaterThan(before);
      observer[Symbol.dispose]();
    } else {
      observer[Symbol.dispose]();
      const alone = recorder.capture();
      await captured();
      expect(dispatches(await alone)).toEqual([[2, 1, 1]]);
      panel[Symbol.dispose]();
    }

    expect(methods()).toEqual(original);
    animation.destroy();
  },
);

it('finds live targets and buffers by name and lets a tool copy them out', async () => {
  await gpuRoot();
  using observer = observe({}, { injectCopySrc: true });
  const root = await gpuRoot();
  const set = targets.create(
    root,
    { width: 8, height: 8 },
    {
      hdr: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth24plus', samples: 4 },
    },
  );
  void [set.hdr.output, set.depth.output];
  const { MAP_READ, COPY_DST, COPY_SRC, UNIFORM } = GPUBufferUsage;
  root.device.createBuffer({ label: 'staging', size: 4, usage: MAP_READ | COPY_DST });
  const camera = root.device.createBuffer({ label: 'camera', size: 16, usage: UNIFORM });

  const live = new Map(observer.liveResources().map((each) => [each.label, each]));
  expect(live.get('hdr')).toMatchObject({
    kind: 'texture',
    handle: root.unwrap(set.hdr.output),
    width: 8,
    format: 'rgba16float',
  });
  expect(live.get('hdr')!.usage! & GPUTextureUsage.COPY_SRC).not.toBe(0);
  expect(live.get('depth')).toMatchObject({ sampleCount: 4 });
  expect(live.get('staging')!.usage).toBe(MAP_READ | COPY_DST);
  expect(live.get('camera')!.usage).toBe(UNIFORM | COPY_SRC);

  set.destroy();
  camera.destroy();
  expect(observer.liveResources().map(({ label }) => label)).toEqual(['staging']);
});

it('traces a validation error to the call that made it, and leaves others uncaptured', async () => {
  await gpuRoot();
  const errors: DeviceErrorEvent[] = [];
  const pipelines: PipelineEvent[] = [];
  const observer = observe(
    { error: (event) => errors.push(event), pipeline: (event) => pipelines.push(event) },
    { traceErrors: true },
  );
  const root = await gpuRoot();
  const { device } = root;

  const code = '@compute @workgroup_size(1) fn main() { missing(); }';
  const module = device.createShaderModule({ code });
  device.createComputePipeline({ label: 'broken', layout: 'auto', compute: { module } });
  const encoder = device.createCommandEncoder();
  encoder.beginComputePass({ label: 'open' });
  encoder.finish();
  expect(await root.takeErrors()).toEqual([]);

  expect(errors.map(({ operation, kind }) => [operation, kind])).toEqual([
    ['createShaderModule', 'validation'],
    ['createComputePipeline', 'validation'],
    ['finish', 'validation'],
  ]);
  for (const { callsite } of errors) expect(callsite).toContain('observe.test.gpu.ts');
  expect(errors[0]).toMatchObject({ wgsl: code, message: expect.stringContaining('missing') });
  expect(errors[1]).toMatchObject({ pipeline: 'broken', wgsl: code });
  expect(pipelines.map(({ status }) => status)).toEqual(['created', 'failed']);

  observer[Symbol.dispose]();
  device.createShaderModule({ code });
  expect(await root.takeErrors()).toHaveLength(1);
  expect(errors).toHaveLength(3);
});

it('lists pipelines and resources used inside GPURenderBundle executeBundles', async () => {
  await gpuRoot();
  const captures: FrameCapture[] = [];
  const observer = observe({ frame: (capture) => captures.push(capture) });
  const root = await gpuRoot();
  const { device } = root;

  const target = device.createTexture({
    label: 'bundleTarget',
    size: [4, 4],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const uniforms = device.createBuffer({
    label: 'bundleUniform',
    size: 16,
    usage: GPUBufferUsage.UNIFORM,
  });
  const vertices = device.createBuffer({
    label: 'bundleVertices',
    size: 24,
    usage: GPUBufferUsage.VERTEX,
  });
  const module = device.createShaderModule({
    code: `
      @group(0) @binding(0) var<uniform> u: vec4f;
      @vertex fn vs(@location(0) p: vec2f) -> @builtin(position) vec4f { return vec4f(p, 0.0, 1.0); }
      @fragment fn fs() -> @location(0) vec4f { return u; }
    `,
  });
  const bindGroupLayout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
  });
  const pipeline = device.createRenderPipeline({
    label: 'bundlePipe',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
    vertex: {
      module,
      entryPoint: 'vs',
      buffers: [
        {
          arrayStride: 8,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
        },
      ],
    },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
  });
  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [{ binding: 0, resource: { buffer: uniforms } }],
  });

  const bundleEncoder = device.createRenderBundleEncoder({ colorFormats: ['rgba8unorm'] });
  bundleEncoder.setPipeline(pipeline);
  bundleEncoder.setBindGroup(0, bindGroup);
  bundleEncoder.setVertexBuffer(0, vertices);
  bundleEncoder.draw(3);
  const bundle = bundleEncoder.finish();

  const loop = createFrames(root, (frame) => {
    const pass = frame.encoder.beginRenderPass({
      label: 'bundled',
      colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }],
    });
    pass.executeBundles([bundle]);
    pass.end();
  });
  const schedule = steppedSchedule();
  const animation = animate(loop, { schedule });
  let time = 0;
  schedule.step((time += 16), (time += 16));
  await timestampsRead(device);
  schedule.step((time += 16));
  await timestampsRead(device);

  const render = captures[0]?.commands.find((c) => c.label === 'bundled');
  expect(render).toBeDefined();
  expect(render!.pipelines).toContain('bundlePipe');
  expect(render!.uses.map((u) => `${u.resource.label}:${u.access}`)).toEqual(
    expect.arrayContaining(['bundleTarget:write', 'bundleUniform:read', 'bundleVertices:read']),
  );

  observer[Symbol.dispose]();
  animation.destroy();
  target.destroy();
  uniforms.destroy();
  vertices.destroy();
});

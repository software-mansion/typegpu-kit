import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { common, d, std, tgpu, type TgpuCommandEncoder } from 'typegpu';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { instrument } from '../../src/debug/instrument.ts';
import { type CapturedCommand, createRecorder, type Recorder } from '../../src/debug/recorder.ts';
import { timestampsRead } from './timestamps.ts';

let cleanup: (() => void) | undefined;

afterEach(() => {
  cleanup?.();
  cleanup = undefined;
  vi.unstubAllGlobals();
});

/**
 * Installs the instrumentation idle before the device is requested, as the example pages do, and
 * builds a frame on that device. A first root installs Dawn's globals the instrumentation patches.
 */
async function setup() {
  await gpuRoot();
  const original = GPUCommandEncoder.prototype.beginComputePass;
  const instrumentation = instrument();
  const root = await gpuRoot();

  const values = root.createMutable(d.arrayOf(d.f32, 64));
  const doubled = root.createMutable(d.arrayOf(d.f32, 64));

  const fill = tgpu.computeFn({ workgroupSize: [64], in: { gid: d.builtin.globalInvocationId } })(({
    gid,
  }) => {
    'use gpu';
    values.$[gid.x] = d.f32(gid.x);
  });

  const double = tgpu.computeFn({ workgroupSize: [64], in: { gid: d.builtin.globalInvocationId } })(
    ({ gid }) => {
      'use gpu';
      doubled.$[gid.x] = values.$[gid.x] * 2;
    },
  );

  const fillPipeline = root.createComputePipeline({ compute: fill });
  const doublePipeline = root.createComputePipeline({ compute: double });
  // Timestamps tick in steps of up to 65 µs on Apple GPUs, and a pass that measures zero counts
  // as untimed. The draw shades a megapixel with a loop, so it always measures.
  const drawPipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
      'use gpu';
      let value = uv.x;
      for (let i = 0; i < 256; i++) {
        value = std.sin(value + uv.y);
      }
      return d.vec4f(value, 0, 0, 1);
    }),
    targets: { format: 'rgba8unorm' },
  });
  const target = root.createTexture({ size: [1024, 1024], format: 'rgba8unorm' }).$usage('render');

  // Frames report to the recorder profiling started with, as the page's animation frames do.
  let recorder: Recorder | undefined;
  let time = 0;

  const start = (started = createRecorder()) => {
    recorder = started;
    instrumentation.start(started);
    return started;
  };

  const stop = () => {
    recorder = undefined;
    instrumentation.stop();
  };

  const tick = () => recorder?.frameStarted((time += 16));

  const record = (
    encoder: TgpuCommandEncoder,
    descriptor: GPUComputePassDescriptor = {},
    midPass?: () => void,
  ) => {
    const compute = encoder.beginComputePass(descriptor);
    midPass?.();
    compute.setPipeline(fillPipeline);
    compute.dispatchWorkgroups(1);
    compute.setPipeline(doublePipeline);
    compute.dispatchWorkgroups(1);
    compute.end();

    const render = encoder.beginRenderPass({ colorAttachments: { view: target } });
    render.setPipeline(drawPipeline);
    render.draw(3);
    render.end();
  };

  const frame = (descriptor?: GPUComputePassDescriptor) => {
    tick();
    const encoder = root.createCommandEncoder();
    record(encoder, descriptor);
    encoder.submit();
  };

  const capture = async (descriptor?: GPUComputePassDescriptor) => {
    const captured = recorder!.capture();
    frame(descriptor);
    frame(descriptor);
    tick();
    return captured;
  };

  const readBack = () => timestampsRead(root.device);

  let done = false;
  cleanup = () => {
    if (done) return;
    done = true;
    instrumentation[Symbol.dispose]();
    root.destroy();
  };

  return {
    original,
    instrumentation,
    root,
    start,
    stop,
    tick,
    record,
    frame,
    capture,
    readBack,
    done: cleanup,
  };
}

/**
 * Each pass's pipelines, and whether its timestamps came back. A dispatch this small can measure
 * zero, which the recorder counts as untimed.
 */
function timedPasses(commands: CapturedCommand[]) {
  return commands
    .filter(({ kind }) => kind !== 'upload')
    .map(({ pipelines, start, end }) => [pipelines, start !== undefined && end! >= start]);
}

const timedFrame = [
  [['fillPipeline'], true],
  [['doublePipeline'], true],
  [['drawPipeline'], true],
];

describe('instrument', () => {
  it('times each dispatch and the render pass, and links each read to its writer', async () => {
    const { root, start, capture, done } = await setup();
    const recorder = start();
    expect(recorder.timestampQuery()).toBe(true);
    expect(root.device.features.has('timestamp-query')).toBe(true);

    const { commands } = await capture();
    const passes = commands.filter(({ kind }) => kind !== 'upload');

    expect(passes.map(({ kind, pipelines, calls }) => [kind, pipelines, calls])).toEqual([
      ['compute', ['fillPipeline'], 1],
      ['compute', ['doublePipeline'], 1],
      ['render', ['drawPipeline'], 1],
    ]);

    expect(timedPasses(commands)).toEqual(timedFrame);

    const [fill, double, draw] = passes;
    const writes = (command: typeof fill) =>
      command?.uses.filter(({ access }) => access !== 'read').map(({ resource }) => resource.label);
    expect(writes(fill)).toContain('values');
    expect(double?.after).toContainEqual({ from: fill?.index, resource: fill?.uses[0]?.resource });
    expect(draw?.uses.map(({ resource }) => resource.kind)).toEqual(['texture']);

    // Timings reach the graph too.
    const names = recorder.bars().flatMap((bar) => bar.segments.gpu.map(({ name }) => name));
    expect(names).toContain('drawPipeline');

    done();
  });

  it('keeps a compute pass whole per pass, with its WGSL only in a capture', async () => {
    const { start, frame, capture, done } = await setup();
    const recorder = start();
    recorder.setDetail('pass');
    const submitted = vi.spyOn(recorder, 'submitted');
    frame();
    expect(submitted.mock.calls.flat(2).flatMap(({ wgsl }) => wgsl)).toEqual([]);

    const { commands } = await capture();
    const [compute] = commands.filter(({ kind }) => kind === 'compute');
    expect(compute?.pipelines).toEqual(['fillPipeline', 'doublePipeline']);
    expect(compute?.calls).toBe(2);
    // Each pipeline's own module
    expect(compute?.wgsl).toHaveLength(2);
    expect(compute?.wgsl.every((code) => code.includes('@compute'))).toBe(true);

    // Split, its dispatches number the same two pipelines
    recorder.setDetail('dispatch');
    const split = (await capture()).commands.filter(({ kind }) => kind === 'compute');
    const numbers = split.map(({ sequence }) => sequence);
    expect(numbers.join('')).toBe(compute?.sequence);
    expect(new Set(numbers).size).toBe(2);

    done();
  });

  it('stays idle until started, and times frames again after a stop', async () => {
    const { root, start, stop, frame, capture, readBack, done } = await setup();
    const createQuerySet = vi.spyOn(root.device, 'createQuerySet');

    // Idle, the device still gets timestamp-query and pipelines get their names, but no pass is
    // timed.
    expect(root.device.features.has('timestamp-query')).toBe(true);
    frame();
    frame();
    await readBack();
    expect(createQuerySet).not.toHaveBeenCalled();

    expect(start().timestampQuery()).toBe(true);
    expect(timedPasses((await capture()).commands)).toEqual(timedFrame);

    stop();
    frame();
    await readBack();

    // The second session takes the query set the first one gave back.
    start();
    expect(timedPasses((await capture()).commands)).toEqual(timedFrame);
    expect(createQuerySet).toHaveBeenCalledOnce();

    done();
  });
});

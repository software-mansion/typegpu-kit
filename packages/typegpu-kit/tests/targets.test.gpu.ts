import { d, tgpu, std } from 'typegpu';
import { expect, it } from 'vitest';
import * as frames from '../src/frames.ts';
import * as profiler from '../src/profiler.ts';
import * as bindings from '../src/bindings.ts';
import * as targets from '../src/targets.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';

const settle = () => new Promise((resolve) => setTimeout(resolve, 20));

it('lowers the scale of work that runs over budget, from timings read back on the GPU', async () => {
  const root = await gpuRoot({ features: ['timestamp-query'] });
  const gpu = profiler.create(root, { skip: 2 });
  const busy = gpu.timer('busy');

  const SIDE = 512;
  const data = root.createMutable(d.arrayOf(d.f32, SIDE * SIDE));
  const size = root.createUniform(d.u32);
  const kernel = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= size.$ || gid.y >= size.$) return;
    const i = gid.y * SIDE + gid.x;
    let x = data.$[i];
    for (let k = 0; k < 400; k++) x = x * 0.999 + 0.001;
    data.$[i] = x;
  });
  const pipeline = root.createComputePipeline({ compute: kernel });

  // Work over a square of `scale` times the side, as a target drawn at that scale
  let scale = 1;
  let written = 0;
  let detail: targets.Resolution | undefined;
  const loop = frames.create(root, (frame) => {
    if (detail) {
      detail.update(frame);
      scale = detail.scale;
    }
    const side = Math.ceil(SIDE * scale);
    if (side !== written) size.write((written = side));
    const pass = frame.encoder.beginComputePass({ timestampWrites: busy.writes(frame) });
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(Math.ceil(side / 8), Math.ceil(side / 8));
    pass.end();
    gpu.capture(frame);
  });

  for (let i = 0; i < 20; i++) {
    loop.run(i);
    await settle();
  }
  const full = busy.ms!;
  expect(full).toBeGreaterThan(0);

  detail = targets.resolution(busy, { budget: full / 2, range: [0.25, 1] });
  for (let i = 0; i < 200 && detail.scale === 1; i++) {
    loop.run(20 + i);
    await settle();
  }

  expect(detail.scale).toBeLessThan(1);

  gpu.destroy();
  root.destroy();
});

it('loads the selected pair side, depth aspect, MSAA and storage-only texture through one shared layout', async () => {
  const root = await gpuRoot();
  const size = { width: 1, height: 1 };
  const color = { format: 'rgba8unorm', sampled: true } as const;
  const screen = targets.create(root, size, {
    even: color,
    odd: color,
    depth: { format: 'depth24plus-stencil8', sampled: true },
    field: { format: 'r32float', sampled: true, render: false, storage: true },
    ms: { ...color, samples: 4 },
  });
  const { even, odd, depth, field, ms } = screen;
  const wet = targets.pair(even, odd);
  const shared = bindings.share(root, [wet.read, depth, field, ms]);
  const out = root.createMutable(d.vec4f);
  const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const p = d.vec2i(0);
    out.$ = d.vec4f(
      std.textureLoad(wet.read.$, p, 0).x,
      std.textureLoad(depth.$, p, 0),
      std.textureLoad(field.$, p, 0).x,
      std.textureLoad(ms.$, p, 0).x,
    );
  });
  const pipeline = root.pipe(shared.inject()).createComputePipeline({ compute });
  const loop = frames.create(root, (frame) => {
    frame.encoder
      .beginRenderPass({
        colorAttachments: {
          view: ms.view,
          clearValue: [1, 0, 0, 1],
          loadOp: 'clear',
          storeOp: 'store',
        },
      })
      .end();
    frame.encoder
      .beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
          view: depth.view,
          depthClearValue: 0.25,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
          stencilLoadOp: 'clear',
          stencilStoreOp: 'store',
        },
      })
      .end();
    const pass = frame.encoder.beginComputePass();
    pass.setPipeline(pipeline);
    shared.bind(pass);
    pass.dispatchWorkgroups(1);
    pass.end();
    frame.onSettle(wet.swap);
  });
  screen.fit();
  expect(root.unwrap(field.output).usage & GPUTextureUsage.RENDER_ATTACHMENT).toBe(0);
  even.output.write(new Uint8Array([255, 0, 0, 255]));
  odd.output.write(new Uint8Array([0, 0, 0, 255]));
  field.output.write(new Float32Array([0.75]));
  for (let i = 0; i < 3; i++) {
    loop.run(i);
    const value = await out.read();
    expect(value.x).toBe(i % 2 === 0 ? 1 : 0);
    expect(value.y).toBeCloseTo(0.25);
    expect(value.z).toBe(0.75);
    expect(value.w).toBe(1);
  }
  loop.destroy();
  screen.destroy();
  root.destroy();
});

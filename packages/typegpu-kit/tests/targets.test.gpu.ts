import { d, tgpu, std } from 'typegpu';
import { expect, it } from 'vitest';
import * as frames from '../src/frames.ts';
import * as bindings from '../src/bindings.ts';
import * as targets from '../src/targets.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';

it('loads the read pair side, depth aspect, MSAA and storage-only texture through one shared layout', async () => {
  const root = await gpuRoot();
  const color = { format: 'rgba8unorm', sampled: true } as const;
  const screen = targets.create(
    root,
    { width: 1, height: 1 },
    {
      even: color,
      odd: color,
      depth: { format: 'depth24plus-stencil8', sampled: true },
      field: { format: 'r32float', sampled: true, render: false, storage: true },
      ms: { ...color, samples: 4 },
    },
  );
  const { even, odd, depth, field, ms } = screen;
  const wet = targets.pair(even, odd);
  const shared = bindings.share(root, [wet.read, depth, field, ms]);
  const out = root.createMutable(d.vec4f);
  const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const p = d.vec2i(0);
    const pair = std.textureLoad(wet.read.$, p, 0).x;
    out.$ = d.vec4f(
      pair,
      std.textureLoad(depth.$, p, 0),
      std.textureLoad(field.$, p, 0).x,
      std.textureLoad(ms.$, p, 0).x,
    );
  });
  const pipeline = root.pipe(shared.inject()).createComputePipeline({ compute });
  const loop = frames.create(root, (frame) => {
    const store = { loadOp: 'clear', storeOp: 'store' } as const;
    frame.encoder
      .beginRenderPass({
        colorAttachments: [{ view: ms.view, clearValue: [1, 0, 0, 1], ...store }],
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
  even.output.write(new Uint8Array([255, 0, 0, 255]));
  odd.output.write(new Uint8Array([0, 0, 0, 255]));
  field.output.write(new Float32Array([0.75]));
  for (let i = 0; i < 3; i++) {
    loop.run(i);
    const value = await out.read();
    expect([value.x, value.z, value.w]).toEqual([i % 2 === 0 ? 1 : 0, 0.75, 1]);
    expect(value.y).toBeCloseTo(0.25);
  }
  loop.destroy();
  screen.destroy();
  root.destroy();
});

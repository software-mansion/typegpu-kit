import { appendFileSync } from 'node:fs';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { meshes } from '@typegpu/kit/geometry';
import { d, tgpu, type TgpuRoot } from 'typegpu';
import { it } from 'vitest';
import * as lists from '../../src/lists.ts';

const FEATURES: GPUFeatureName[] = ['indirect-first-instance', 'timestamp-query'];
const report = (...what: unknown[]) =>
  appendFileSync(process.env.LAB_OUT ?? '/dev/stdout', `${what.map((each) => (typeof each === 'string' ? each : JSON.stringify(each))).join(' ')}\n`);
const median = (list: number[]) => list.sort((a, b) => a - b)[list.length >> 1];

/** The median GPU milliseconds of one `encode`, `repeats` of them per pair of timestamps. */
async function gpuTimes(
  root: TgpuRoot,
  repeats: number,
  each: Record<string, (encoder: GPUCommandEncoder, stamps: object) => void>,
) {
  const { device } = root;
  const set = device.createQuerySet({ type: 'timestamp', count: 2 });
  const resolved = device.createBuffer({ size: 16, usage: 0x200 | 0x4 });
  const read = device.createBuffer({ size: 16, usage: 0x1 | 0x8 });
  const times: Record<string, number[]> = {};
  const stamp = (at: object) => ({ timestampWrites: { querySet: set, ...at } });
  for (let round = 0; round < 12; round++) {
    for (const [name, encode] of Object.entries(each)) {
      const encoder = device.createCommandEncoder();
      for (let i = 0; i < repeats; i++) {
        const first = i === 0 && stamp({ beginningOfPassWriteIndex: 0 });
        const last = i === repeats - 1 && stamp({ endOfPassWriteIndex: 1 });
        encode(encoder, first || last || {});
      }
      encoder.resolveQuerySet(set, 0, 2, resolved, 0);
      encoder.copyBufferToBuffer(resolved, 0, read, 0, 16);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(1);
      const [from, to] = new BigUint64Array(read.getMappedRange());
      read.unmap();
      if (round > 1) (times[name] ??= []).push(Number(to - from) / 1e6 / repeats);
    }
  }
  return Object.fromEntries(Object.entries(times).map(([name, list]) => [name, median(list)]));
}

it('B: instance_index carries a part in its high bits', async () => {
  const { device } = await gpuRoot({ features: FEATURES });
  const module = device.createShaderModule({
    code: `
struct Out { @builtin(position) at: vec4f, @location(0) @interpolate(flat) index: u32 }
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
  let corner = vec2f(f32(v & 1), f32(v >> 1)) * vec2f(8.0, 8.0);
  let x = f32((i & 0xffffff) - 100000);
  return Out(vec4f((x + corner.x * 0.25) / 32.0 - 1.0, corner.y - 1.0, 0, 1), i);
}
@fragment fn fs(in: Out) -> @location(0) u32 { return in.index; }`,
  });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module },
    fragment: { module, targets: [{ format: 'r32uint' }] },
  });
  const target = device.createTexture({ size: [64, 1], format: 'r32uint', usage: 0x10 | 0x1 });
  const args = device.createBuffer({ size: 20, usage: 0x100 | 0x8 });
  const indices = device.createBuffer({ size: 12, usage: 0x10 | 0x8 });
  device.queue.writeBuffer(indices, 0, new Uint32Array([0, 1, 2]));
  const first = (201 << 24) | 100000;
  device.queue.writeBuffer(args, 0, new Uint32Array([3, 64, 0, 0, first >>> 0]));
  const read = device.createBuffer({ size: 256, usage: 0x1 | 0x8 });
  for (const indirect of [false, true]) {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }],
    });
    pass.setPipeline(pipeline);
    pass.setIndexBuffer(indices, 'uint32');
    if (indirect) pass.drawIndexedIndirect(args, 0);
    else pass.drawIndexed(3, 64, 0, 0, first >>> 0);
    pass.end();
    encoder.copyTextureToBuffer({ texture: target }, { buffer: read }, [64, 1]);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(1);
    const got = new Uint32Array(read.getMappedRange().slice(0));
    read.unmap();
    const right = got.every((value, i) => value >>> 24 === 201 && (value & 0xffffff) === 100000 + i);
    report(`B: ${indirect ? 'indirect' : 'direct'}: part and index ${right ? 'survive' : 'LOST'}`);
  }
});

it('A: grouping on the GPU each frame', async () => {
  const root = await gpuRoot({ features: FEATURES });
  for (const capacity of [2048, 40_960]) {
    const model = root.createReadonly(
      d.arrayOf(d.u32, capacity),
      Array.from({ length: capacity }, (_, i) => i % 8),
    );
    const grouped = lists.create(root, {
      capacity,
      firstInstance: true,
      draws: Array.from({ length: 8 }, () => ({ indexCount: 3 })),
      group: (i: number) => {
        'use gpu';
        return model.$[i];
      },
    });
    await grouped.initAsync();
    const times: number[] = [];
    for (let round = 0; round < 10; round++) {
      const encoder = root.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (let i = 0; i < 512; i++) grouped.compact(pass);
      pass.end();
      const start = performance.now();
      encoder.submit();
      await root.device.queue.onSubmittedWorkDone();
      times.push((performance.now() - start) / 512);
    }
    report(`A: ${capacity} rows in 8 groups, ms`, median(times));
  }
});

it('C: indirect draws against direct ones, G: a compute pass per set', async () => {
  const root = await gpuRoot({ features: FEATURES });
  const { device } = root;
  const module = device.createShaderModule({
    code: `
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(v & 1) * 0.01, f32(v >> 1) * 0.01 + f32(i & 255) * 0.001, 0, 1); }
@fragment fn fs() -> @location(0) vec4f { return vec4f(1); }
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) id: vec3u) { data[id.x] += 1; }`,
  });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module },
    fragment: { module, targets: [{ format: 'rgba8unorm' }] },
  });
  const target = device.createTexture({ size: [64, 64], format: 'rgba8unorm', usage: 0x10 });
  const view = target.createView();
  const indices = device.createBuffer({ size: 12, usage: 0x10 | 0x8 });
  for (const draws of [8, 64, 256]) {
    const args = device.createBuffer({ size: 20 * draws, usage: 0x100 | 0x8 | 0x80 });
    const words = new Uint32Array(5 * draws);
    for (let i = 0; i < draws; i++) words.set([3, 1, 0, 0, i], i * 5);
    device.queue.writeBuffer(args, 0, words);
    const encode = (indirect: boolean) => (encoder: GPUCommandEncoder, stamps: object) => {
      const pass = encoder.beginRenderPass({
        ...stamps,
        colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }],
      });
      pass.setPipeline(pipeline);
      pass.setIndexBuffer(indices, 'uint32');
      for (let i = 0; i < draws; i++) {
        if (indirect) pass.drawIndexedIndirect(args, i * 20);
        else pass.drawIndexed(3, 1, 0, 0, i);
      }
      pass.end();
    };
    const cpu: Record<string, number[]> = { direct: [], indirect: [] };
    for (let round = 0; round < 60; round++) {
      for (const name of ['direct', 'indirect']) {
        const record = encode(name === 'indirect');
        // The producer writes the arguments, so Dawn validates them each frame
        device.queue.writeBuffer(args, 0, words);
        const start = performance.now();
        const encoder = device.createCommandEncoder();
        for (let i = 0; i < 6; i++) record(encoder, {});
        device.queue.submit([encoder.finish()]);
        cpu[name].push((performance.now() - start) / 6);
        await device.queue.onSubmittedWorkDone();
      }
    }
    report(`C: ${draws} draws, CPU ms a pass`, {
      direct: median(cpu.direct),
      indirect: median(cpu.indirect),
      gpu: await gpuTimes(root, 24, { direct: encode(false), indirect: encode(true) }),
    });
  }

  const compute = device.createComputePipeline({ layout: 'auto', compute: { module } });
  const data = device.createBuffer({ size: 4096 * 4, usage: 0x80 });
  const group = device.createBindGroup({
    layout: compute.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: data } }],
  });
  const run = (split: boolean) => (encoder: GPUCommandEncoder, stamps: object) => {
    let pass = encoder.beginComputePass(stamps);
    for (let i = 0; i < 6; i++) {
      pass.setPipeline(compute);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(4);
      if (split && i < 5) {
        pass.end();
        pass = encoder.beginComputePass();
      }
    }
    pass.end();
  };
  report(
    'G: six culls in one pass or six',
    await gpuTimes(root, 128, { together: run(false), split: run(true) }),
  );
});

it('P: clusters pulled in one draw against an indexed draw per mesh', async () => {
  const root = await gpuRoot({ features: FEATURES });
  const { device } = root;
  // A sphere of 960 triangles, instanced across the screen, as a crown is
  const columns = 32;
  const rows = 16;
  const at: number[] = [];
  const index: number[] = [];
  for (let y = 0; y <= rows; y++) {
    for (let x = 0; x <= columns; x++) {
      const a = (x / columns) * Math.PI * 2;
      const b = (y / rows) * Math.PI;
      at.push(Math.sin(a) * Math.sin(b), Math.cos(b), Math.cos(a) * Math.sin(b));
      if (x === columns || y === rows) continue;
      const i = y * (columns + 1) + x;
      if (y > 0) index.push(i, i + columns + 1, i + 1);
      if (y < rows - 1) index.push(i + 1, i + columns + 1, i + columns + 2);
    }
  }
  const upload = (list: Float32Array | Uint32Array, usage: number) => {
    const buffer = device.createBuffer({ size: list.byteLength, usage: usage | 0x8 });
    device.queue.writeBuffer(buffer, 0, list as BufferSource);
    return buffer;
  };
  const positions = upload(new Float32Array(at), 0x80);
  const indices = upload(new Uint32Array(index), 0x80 | 0x10);
  const CLUSTER = 64;
  const triangles = index.length / 3;
  const clusters = Math.ceil(triangles / CLUSTER);
  const count = 20_000;
  const module = device.createShaderModule({
    code: `
@group(0) @binding(0) var<storage, read> positions: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
struct Out { @builtin(position) at: vec4f, @location(0) normal: vec3f }
fn corner(v: u32, i: u32) -> Out {
  let p = vec3f(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
  let cell = vec2f(f32(i % 200), f32(i / 200));
  let place = vec3f((cell + 0.5) / vec2f(100, 50) - 1.0, 0.5 + f32(i % 7) * 0.01);
  return Out(vec4f(place + p * vec3f(0.012, 0.02, 0.004), 1), p);
}
@vertex fn indexed(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out { return corner(v, i); }
@vertex fn pulled(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
  let at = (i % ${clusters}) * ${CLUSTER * 3} + v;
  if (at >= ${index.length}) { return Out(vec4f(), vec3f()); }
  return corner(indices[at], i / ${clusters});
}
@fragment fn fs(in: Out) -> @location(0) vec4f { return vec4f(normalize(in.normal) * 0.5 + 0.5, 1); }`,
  });
  const layout = device.createBindGroupLayout({
    entries: [0, 1].map((binding) => ({
      binding,
      visibility: 1,
      buffer: { type: 'read-only-storage' as const },
    })),
  });
  const pipelineOf = (entryPoint: string) =>
    device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module, entryPoint },
      fragment: { module, targets: [{ format: 'rgba8unorm' }] },
      primitive: { cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
  const size = [2560, 1440];
  const color = device.createTexture({ size, format: 'rgba8unorm', usage: 0x10 }).createView();
  const depth = device.createTexture({ size, format: 'depth32float', usage: 0x10 }).createView();
  const group = device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: { buffer: positions } },
      { binding: 1, resource: { buffer: indices } },
    ],
  });
  const draw = (pulled: boolean) => {
    const pipeline = pipelineOf(pulled ? 'pulled' : 'indexed');
    return (encoder: GPUCommandEncoder, stamps: object) => {
      const pass = encoder.beginRenderPass({
        ...stamps,
        colorAttachments: [{ view: color, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: {
          view: depth,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
          depthClearValue: 1,
        },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      if (pulled) pass.draw(CLUSTER * 3, count * clusters);
      else {
        pass.setIndexBuffer(indices, 'uint32');
        pass.drawIndexed(index.length, count);
      }
      pass.end();
    };
  };
  report(
    `P: ${count} × ${triangles} triangles`,
    await gpuTimes(root, 2, { indexed: draw(false), pulled: draw(true) }),
  );
});

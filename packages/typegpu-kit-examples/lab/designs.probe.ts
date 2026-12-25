// Kill tests of the designs that lost: one command queue for every CPU write (D4), one arena
// buffer for every row (D5), one buffer per column (D3).
import { d, std, tgpu } from 'typegpu';
import { it } from 'vitest';
import { table } from '@typegpu/kit';
import { ab, dawn, show } from './timing.ts';

it('command queue against writeBuffer runs', async () => {
  const { root, destroy } = await dawn();
  const capacity = 65536;
  const Enemy = table.define('Enemy', { host: { place: d.vec4f, tint: d.vec4f } });
  const enemies = table.create(root, Enemy, { capacity });
  const ids = Array.from({ length: capacity }, () => enemies.add());
  enemies.flush();
  const WORDS = 9;
  const commands = root.createBuffer(d.arrayOf(d.u32, capacity * WORDS)).$usage('storage');
  const read = commands.as('readonly');
  const rows = root.createMutable(d.arrayOf(d.u32, capacity * 8));
  const count = root.createUniform(d.u32);
  const scatter = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { gid: d.builtin.globalInvocationId } })(
      ({ gid }) => {
        'use gpu';
        if (gid.x >= count.$) return;
        const at = gid.x * WORDS;
        const slot = read.$[at] * 8;
        for (const k of tgpu.unroll([0, 1, 2, 3, 4, 5, 6, 7]))
          rows.$[slot + k] = read.$[at + 1 + k];
      },
    ),
  });
  const cpu = new Uint32Array(capacity * WORDS);
  const raw = root.unwrap(commands);
  const cases: [string, number[]][] = [
    ['20 rows, scattered', Array.from({ length: 20 }, (_, i) => (i * 3271) % capacity)],
    ['400 rows, side by side', Array.from({ length: 400 }, (_, i) => i)],
    ['1000 rows, scattered', Array.from({ length: 1000 }, (_, i) => (i * 6563) % capacity)],
    ['1000 rows of 8192', Array.from({ length: 1000 }, (_, i) => (i * 6563) % 8192)],
  ];
  for (const [name, slots] of cases) {
    const time = { runs: [] as number[], queue: [] as number[] };
    let calls = 0;
    const write = root.device.queue.writeBuffer;
    for (let round = 0; round < 60; round++) {
      let t = performance.now();
      for (const slot of slots) enemies.fields.place.set(ids[slot], round, slot, 0, 1);
      if (round === 0)
        root.device.queue.writeBuffer = (...args) => (
          calls++,
          write.apply(root.device.queue, args)
        );
      enemies.flush();
      if (round === 0) root.device.queue.writeBuffer = write;
      root.device.queue.submit([]);
      time.runs.push(performance.now() - t);
      t = performance.now();
      const floats = new Float32Array(cpu.buffer);
      slots.forEach((slot, i) => {
        cpu[i * WORDS] = slot;
        floats[i * WORDS + 1] = round;
        floats[i * WORDS + 2] = slot;
      });
      write.call(root.device.queue, raw, 0, cpu, 0, slots.length * WORDS);
      root.device.queue.submit([]);
      time.queue.push(performance.now() - t);
      if (round % 10 === 0) await root.device.queue.onSubmittedWorkDone();
    }
    const mid = (list: number[]) => list.toSorted((a, b) => a - b)[list.length >> 1].toFixed(4);
    count.write(slots.length);
    const [gpu] = await ab(root, [
      {
        name: 'scatter',
        record(pass) {
          pass.setPipeline(scatter);
          pass.dispatchWorkgroups(Math.ceil(slots.length / 64));
        },
      },
    ]);
    console.log(
      `${name}: table.flush ${mid(time.runs)} ms CPU, ${calls} writeBuffer; one queue ${mid(time.queue)} ms CPU + ${gpu.ms.toFixed(4)} ms GPU`,
    );
  }
  destroy();
});

it('one arena', async () => {
  const { root, takeErrors, destroy } = await dawn();
  const module = root.device.createShaderModule({
    code: `struct Enemy { at: vec4f }
      @group(0) @binding(0) var<storage, read_write> heads: array<atomic<u32>>;
      @group(0) @binding(1) var<storage, read_write> rows: array<Enemy>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
        rows[atomicAdd(&heads[0], 1u)].at = vec4f(1);
      }`,
  });
  const pipeline = root.device.createComputePipeline({ layout: 'auto', compute: { module } });
  const buffer = root.device.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE });
  const group = root.device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer, size: 256 } },
      { binding: 1, resource: { buffer, offset: 0 } },
    ],
  });
  const encoder = root.device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(1);
  pass.end();
  root.device.queue.submit([encoder.finish()]);
  console.log(
    'arena, atomics and rows of one buffer:',
    (await takeErrors()).map((e) => e.slice(0, 260)),
  );

  // Typed rows read out of an untyped arena, field by field
  const count = 262144;
  const Row = d.struct({ at: d.vec3f, age: d.f32, velocity: d.vec3f, life: d.f32 });
  const typed = root.createMutable(d.arrayOf(Row, count));
  const words = root.createMutable(d.arrayOf(d.u32, count * 8));
  const base = root.createUniform(d.u32, 0);
  const kernel = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  });
  const a = root.createComputePipeline({
    compute: kernel(({ gid }) => {
      'use gpu';
      const row = Row(typed.$[gid.x]);
      typed.$[gid.x].at = row.at + row.velocity * 0.016;
      typed.$[gid.x].age = row.age + 0.016;
    }),
  });
  const float = (i: number) => {
    'use gpu';
    return std.bitcastU32toF32(words.$[i]);
  };
  const b = root.createComputePipeline({
    compute: kernel(({ gid }) => {
      'use gpu';
      const o = base.$ + gid.x * 8;
      for (const k of tgpu.unroll([0, 1, 2])) {
        words.$[o + k] = std.bitcastF32toU32(float(o + k) + float(o + 4 + k) * 0.016);
      }
      words.$[o + 3] = std.bitcastF32toU32(float(o + 3) + 0.016);
    }),
  });
  const run =
    (pipeline: typeof a) => (pass: Parameters<Parameters<typeof ab>[1][0]['record']>[0]) => {
      pass.setPipeline(pipeline);
      pass.dispatchWorkgroups(count / 64);
    };
  show(
    '262144 rows stepped',
    await ab(root, [
      { name: 'typed array', record: run(a) },
      { name: 'words of an arena', record: run(b) },
    ]),
  );
  destroy();
});

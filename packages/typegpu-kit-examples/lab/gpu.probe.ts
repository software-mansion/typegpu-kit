// GPU time of every compute and render pass of an example's frame and the CPU time to record it,
// the old kit against this one on one device, frame by frame in turns.
// EXAMPLES=stampede gpu-lock time run --max-wait 120s rows-gpu -- npx vitest run --config lab/vitest.config.mts gpu
import { it } from 'vitest';
import { play, type Which } from './scenes.ts';
import { dawn } from './timing.ts';

const names = (
  process.env.EXAMPLES ??
  'platformer,fishtank,night-market,stampede,skeletons,fireworks,falling-sand,sph-sculpt,open-roads,lattice'
).split(',');
const FRAMES = Number(process.env.FRAMES ?? 160);
const PASSES = 128;
const size = { width: 2560, height: 1440 };

const median = (values: number[]) => values.toSorted((a, b) => a - b)[values.length >> 1];

it.each(names)('%s', async (name) => {
  const { root, destroy } = await dawn();
  const { device } = root;
  const querySet = device.createQuerySet({ type: 'timestamp', count: PASSES * 2 });
  const resolved = device.createBuffer({
    size: PASSES * 16,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  let kinds: ('compute' | 'render')[] = [];
  const createCommandEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (descriptor) => {
    const encoder = createCommandEncoder(descriptor);
    for (const kind of ['compute', 'render'] as const) {
      const key = kind === 'compute' ? 'beginComputePass' : 'beginRenderPass';
      const begin = encoder[key].bind(encoder) as (descriptor: object) => never;
      encoder[key] = (pass: object = {}) => {
        const k = kinds.length;
        if (k >= PASSES) return begin(pass);
        kinds.push(kind);
        const timestampWrites = {
          querySet,
          beginningOfPassWriteIndex: k * 2,
          endOfPassWriteIndex: k * 2 + 1,
        };
        return begin({ ...pass, timestampWrites });
      };
    }
    return encoder;
  };

  const which: Which[] = ['before', 'after'];
  const scenes = [];
  for (const each of which) scenes.push(await play(root, each, name, size));
  const samples = which.map(
    () => ({ compute: [], render: [], cpu: [] }) as Record<string, number[]>,
  );
  for (let f = 0; f < FRAMES + 40; f++) {
    for (const k of f % 2 ? [0, 1] : [1, 0]) {
      kinds = [];
      const from = performance.now();
      scenes[k].next();
      const cpu = performance.now() - from;
      const count = kinds.length;
      const encoder = createCommandEncoder();
      const staging = device.createBuffer({
        size: count * 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      encoder.resolveQuerySet(querySet, 0, count * 2, resolved, 0);
      encoder.copyBufferToBuffer(resolved, 0, staging, 0, count * 16);
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const times = new BigUint64Array(staging.getMappedRange());
      if (f >= 40) {
        const sums = { compute: 0, render: 0 };
        kinds.forEach((kind, i) => (sums[kind] += Number(times[i * 2 + 1] - times[i * 2]) / 1e6));
        samples[k].compute.push(sums.compute);
        samples[k].render.push(sums.render);
        samples[k].cpu.push(cpu);
      }
      staging.destroy();
    }
  }
  const row = (key: string) =>
    `${key} ${samples.map((one) => median(one[key]).toFixed(3)).join(' → ')} ms`;
  console.log(`${name.padEnd(13)} ${row('compute')}   ${row('render')}   ${row('cpu')}`);
  destroy();
});

// How many machines are in each state over 40 s, old against new: a check that rolls, waits and
// guards still choose the same, since the two draw different numbers.
import { d } from 'typegpu';
import { it } from 'vitest';
import * as herd from '../src/stampede/herd.ts';
import { play, type Which } from './scenes.ts';
import { dawn } from './timing.ts';

const horse = d.memoryLayoutOf(herd.Horse, (one) => one.doing.state).offset;
const cases = [
  {
    name: 'skeletons',
    states: 10,
    now: { label: 'members', stride: 64, offset: 52 },
    old: 'Doing_rows',
    options: { count: 4000 },
  },
  {
    name: 'stampede',
    states: 3,
    now: { label: 'state', stride: d.sizeOf(herd.Horse), offset: horse },
    old: 'Gait_rows',
    options: {},
  },
];

it.each(cases)('$name', async ({ name, states, now, old, options }) => {
  for (const which of ['before', 'after'] as Which[]) {
    const { root, destroy } = await dawn();
    const { device } = root;
    const made: GPUBuffer[] = [];
    const createBuffer = device.createBuffer.bind(device);
    device.createBuffer = (descriptor) => {
      const buffer = createBuffer(descriptor);
      made.push(buffer);
      return buffer;
    };
    const scene = await play(root, which, name, { width: 64, height: 36 }, options);
    const label = which === 'before' ? old : now.label;
    const totals = Array.from({ length: states }, () => 0);
    let samples = 0;
    while (scene.frame() < 2400) {
      scene.next();
      if (scene.frame() < 600 || scene.frame() % 30 !== 0) continue;
      const source = made.find((buffer) => buffer.label === label)!;
      const staging = createBuffer({
        size: source.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(source, 0, staging, 0, source.size);
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(staging.getMappedRange());
      const [stride, offset] = which === 'before' ? [2, 0] : [now.stride / 4, now.offset / 4];
      for (let i = offset; i < words.length; i += stride) {
        totals[Math.min(words[i], states - 1)]++;
        samples++;
      }
      staging.destroy();
    }
    console.log(
      name.padEnd(10),
      which.padEnd(6),
      totals.map((total) => `${((total / samples) * 100).toFixed(2)} %`).join('  '),
    );
    scene.destroy();
    destroy();
  }
});

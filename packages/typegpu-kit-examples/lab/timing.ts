import type { TgpuComputePass, TgpuRoot } from 'typegpu';
import { createDawnRoot } from '@typegpu/kit/testing/dawn-node';

export const dawn = () =>
  createDawnRoot({
    features: ['timestamp-query'],
    optionalFeatures: ['indirect-first-instance', 'subgroups'],
    dawn: [
      'enable-dawn-features=allow_unsafe_apis',
      'disable-dawn-features=timestamp_quantization',
    ],
  });

export interface Variant {
  readonly name: string;
  /** Records one run into an open pass. */
  record(pass: TgpuComputePass): void;
  /** Records what comes before the timed pass, such as CPU writes. */
  before?(): void;
}

/** Interleaves the variants, `repeats` runs a timestamp pair, and gives the median ms of one run. */
export async function ab(root: TgpuRoot, variants: Variant[], { repeats = 20, rounds = 15 } = {}) {
  const { device } = root;
  const querySet = device.createQuerySet({ type: 'timestamp', count: variants.length * 2 });
  const size = variants.length * 16;
  const resolved = device.createBuffer({
    size,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const samples = variants.map(() => [] as number[]);
  for (let round = 0; round < rounds; round++) {
    const encoder = root.createCommandEncoder();
    const raw = root.unwrap(encoder);
    const order = variants.map((_, k) => (k + round) % variants.length);
    for (const k of order) {
      variants[k].before?.();
      const pass = encoder.beginComputePass({
        timestampWrites: {
          querySet,
          beginningOfPassWriteIndex: k * 2,
          endOfPassWriteIndex: k * 2 + 1,
        },
      } as never);
      for (let i = 0; i < repeats; i++) variants[k].record(pass);
      pass.end();
    }
    const staging = device.createBuffer({
      size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    raw.resolveQuerySet(querySet, 0, variants.length * 2, resolved, 0);
    raw.copyBufferToBuffer(resolved, 0, staging, 0, size);
    device.queue.submit([raw.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const times = new BigUint64Array(staging.getMappedRange());
    if (round > 1) {
      variants.forEach((_, k) => {
        samples[k].push(Number(times[k * 2 + 1] - times[k * 2]) / 1e6 / repeats);
      });
    }
    staging.destroy();
  }
  return variants.map((variant, k) => {
    const sorted = samples[k].toSorted((a, b) => a - b);
    return { name: variant.name, ms: sorted[sorted.length >> 1], min: sorted[0] };
  });
}

export const show = (title: string, rows: { name: string; ms: number; min: number }[]) => {
  console.log(`\n${title}`);
  for (const { name, ms, min } of rows) {
    console.log(`  ${name.padEnd(44)} ${ms.toFixed(4)} ms  (min ${min.toFixed(4)})`);
  }
};

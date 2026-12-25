// Times each pass of the old and new scenes in turn on one device at 2560 × 1440:
// LAB_TIME=area-lights,dominoes gpu-lock time run --max-wait 120s lab-light -- \
//   pnpm exec vitest run --project 'typegpu-kit-examples (gpu)' lab/time --silent=false --disable-console-intercept

import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { describe, it } from 'vitest';
import { chosen, framesOf, sceneOf, seeded, type Side } from './scenes.ts';

const [width, height] = [2560, 1440];
const WARM = 90;
const ROUNDS = 160;
const MOST = 128;
const SIDES: readonly Side[] = ['base', 'new'];

interface Run {
  readonly loop: { run(seconds: number): void };
  /** Holds, for each frame, how far each pass moved the time by which all before it were done. */
  readonly times: number[][];
  kinds: string[];
  frame: number;
}

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
const error = (values: number[]) => {
  const middle = mean(values);
  const squares = values.reduce((sum, value) => sum + (value - middle) ** 2, 0);
  return Math.sqrt(squares / (values.length - 1) / values.length);
};

process.env.LAB = process.env.LAB_TIME ?? process.env.LAB;

describe.runIf(process.env.LAB_TIME)('lab times', () => {
  it.each(chosen())('$name', async (shot) => {
    const root = await gpuRoot({
      optionalFeatures: ['indirect-first-instance', 'float32-filterable', 'timestamp-query'],
      dawn: ['disable-dawn-features=timestamp_quantization'],
    });
    const { device } = root;
    const queries = device.createQuerySet({ type: 'timestamp', count: MOST * 2 });
    const resolved = device.createBuffer({
      size: MOST * 16,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const read = device.createBuffer({
      size: MOST * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    let labels: string[] | undefined;
    const create = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = (descriptor) => {
      const encoder = create(descriptor);
      for (const kind of ['beginRenderPass', 'beginComputePass'] as const) {
        const begin = encoder[kind].bind(encoder) as (pass: object) => never;
        encoder[kind] = ((pass: { label?: string } = {}) => {
          if (!labels || labels.length === MOST) return begin(pass);
          const at = labels.push(`${kind === 'beginRenderPass' ? 'draw' : 'compute'}`) - 1;
          const timestampWrites = {
            querySet: queries,
            beginningOfPassWriteIndex: at * 2,
            endOfPassWriteIndex: at * 2 + 1,
          };
          return begin({ ...pass, timestampWrites });
        }) as never;
      }
      return encoder;
    };

    const runs: Run[] = [];
    for (const side of SIDES) {
      const restore = seeded();
      const surface = offscreenSurface(root, { width, height, format: 'rgba8unorm' });
      const scene = await sceneOf(side, shot, root, surface);
      const loop = (await framesOf(side)).create(root, scene.frame);
      restore();
      runs.push({ loop, times: [], kinds: [], frame: 0 });
    }
    const step = (run: Run) => run.loop.run(run.frame++ / 60);
    const first = Math.round(shot.at * 60);
    for (const run of runs) {
      run.frame = Math.max(0, first - WARM);
      for (let i = 0; i < WARM; i++) step(run);
      await device.queue.onSubmittedWorkDone();
    }

    for (let round = 0; round < ROUNDS; round++) {
      for (const run of round % 2 ? runs.toReversed() : runs) {
        labels = [];
        step(run);
        run.kinds = labels;
        labels = undefined;
        const copy = create();
        copy.resolveQuerySet(queries, 0, run.kinds.length * 2, resolved, 0);
        copy.copyBufferToBuffer(resolved, 0, read, 0, run.kinds.length * 16);
        device.queue.submit([copy.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const stamps = new BigUint64Array(read.getMappedRange());
        // Passes overlap on a tiled GPU, so a pass counts from the end of those before it
        let done = stamps[0]!;
        run.times.push(
          run.kinds.map((_, i) => {
            const [begin, end] = [stamps[i * 2]!, stamps[i * 2 + 1]!];
            const from = begin > done ? begin : done;
            if (end > done) done = end;
            return end > from ? Number(end - from) / 1e6 : 0;
          }),
        );
        read.unmap();
      }
    }

    const [before, after] = runs as [Run, Run];
    const lines = [`${shot.name}: ${before.kinds.length} and ${after.kinds.length} passes`];
    const row = (name: string, a: number[], b: number[]) =>
      lines.push(
        `${name.padEnd(12)} ${mean(a).toFixed(3)} ± ${error(a).toFixed(3)} → ${mean(b).toFixed(3)} ± ${error(b).toFixed(3)} ms`,
      );
    for (let i = 0; i < Math.max(before.kinds.length, after.kinds.length); i++) {
      const [a, b] = runs.map((run) => run.times.map((pass) => pass[i] ?? 0));
      if (mean(a!) > 0.03 || mean(b!) > 0.03) row(`${after.kinds[i]} ${i}`, a!, b!);
    }
    const [a, b] = runs.map((run) => run.times.map((pass) => pass.reduce((x, y) => x + y, 0)));
    row('sum', a!, b!);
    console.log(lines.join('\n'));
    root.destroy();
  });
});

import * as frames from '../../src/frames.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import * as poses from '../../src/render/poses.ts';
import { poseJoints } from '../../src/render/skinning.ts';
import { bend, leg, rest, slow, sway } from './leg.ts';

// The base goes to the line, `over` starts, fades and stops, one step a frame
const STEPS = 7;

it('leaves a pose where the same verbs leave one on the CPU, called from a kernel', async () => {
  const root = await gpuRoot();
  const figures = poses.create(
    root,
    leg,
    { bend, slow, both: [bend, slow], sway, rest },
    { capacity: 2, layers: { over: { joints: ['knee'] } } },
  );
  const now = root.createUniform(d.vec2u);
  const { clips, layers } = figures;
  const verbs = root.pipe(figures.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const id = now.$.x;
      const step = now.$.y;
      if (step === 1) poses.play(id, clips.both, 0, 0.3, 0.2);
      if (step === 2) poses.mix(id, 0.6, 0);
      if (step === 3) poses.once(id, clips.sway, layers.over, 0.25);
      if (step === 4) poses.weigh(id, 0.7, layers.over);
      if (step === 5) poses.stop(id, layers.over, 0.4);
      if (step === 6) poses.play(id, clips.bend, layers.over, 0.1, 0);
    }),
  });
  const rows = root.createMutable(d.arrayOf(d.vec4f, 12));
  const reading = root.pipe(figures.inject()).createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [12],
      in: { lid: d.builtin.localInvocationIndex },
    })(({ lid }) => {
      'use gpu';
      rows.$[lid] = d.vec4f(poseJoints.$[lid + half.$]);
    }),
  });
  const half = root.createUniform(d.u32);

  const byKernel = figures.add('bend', 0);
  const byHand = figures.add('bend', 0);
  let time = 0;
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    pass.setPipeline(verbs);
    pass.dispatchWorkgroups(1);
    figures.animate(pass, time);
    pass.setPipeline(reading);
    pass.dispatchWorkgroups(1);
    pass.end();
  });

  const step = async (k: number) => {
    // A kernel's verbs read the clock `animate` writes before the frame is submitted
    time += 0.15;
    if (k === 1) figures.play(byHand, 'both', time, { fade: 0.3, from: 0.2 });
    if (k === 2) figures.mix(byHand, 0.6, time);
    if (k === 3) figures.play(byHand, 'sway', time, { layer: 'over', fade: 0.25, loop: false });
    if (k === 4) figures.weigh(byHand, 0.7, { layer: 'over' });
    if (k === 5) figures.stop(byHand, time, { layer: 'over', fade: 0.4 });
    if (k === 6) figures.play(byHand, 'bend', time, { layer: 'over', fade: 0.1 });
    now.write(d.vec2u(byKernel, k));
    // `animate` writes the second half first
    half.write(k % 2 === 0 ? 12 : 0);
    loop.run(time);
    const all = (await rows.read()).map((row) => [...row]);
    return [all.slice(0, 6).flat(), all.slice(6).flat()];
  };
  for (let k = 0; k < STEPS; k++) {
    // eslint-disable-next-line no-await-in-loop
    const [kernel, hand] = await step(k);
    kernel.forEach((value, i) => expect(value, `step ${k}`).toBeCloseTo(hand[i], 4));
  }
});

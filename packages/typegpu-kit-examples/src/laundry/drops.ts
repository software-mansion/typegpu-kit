// Water off wet washing: it runs to the hem and drips, and flies off cloth that is jerked about

import { Particle, particles } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { PIECES } from './pieces.ts';

/** Particles tried for a drop, for each step of the cloth. */
const TRIES = 96;

export function createDrops(root: TgpuRoot, cloth: Cloth, step: number) {
  const wet = root.createUniform(d.arrayOf(d.vec4f, PIECES.length));
  const turn = root.createUniform(d.f32);
  const system = particles.create(root, {
    capacity: 2048,
    step,
    blend: 'over',
    settings: { gravity: [0, -9.8, 0], drag: 0.15 },
    place: (drop, corner) => {
      'use gpu';
      const long = 1 + std.min(std.length(drop.velocity) * 1.3, 7);
      return particles.facing(drop, corner * d.vec2f(0.62, long));
    },
    shade: (_drop, local) => {
      'use gpu';
      const r = std.length(local);
      const alpha = std.saturate((1 - r) * 3) * 0.8;
      // The sun behind it gathers at the bottom of a drop
      const gleam = std.smoothstep(0.6, 0.1, std.length(local - d.vec2f(0, -0.25)));
      return (
        d.vec4f(d.vec3f(0.55, 0.68, 0.8) * (0.35 + r * 0.3) + d.vec3f(4, 3, 1.8) * gleam, 1) * alpha
      );
    },
    label: 'drops',
  });

  /** Tries a few particles; the wetter, the lower and the faster, the likelier they drip. */
  const drip = tgpu.computeFn({
    workgroupSize: [TRIES],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    randf.seed2(d.vec2f(d.f32(gid.x), turn.$));
    const i = d.u32(randf.sample() * (cloth.count - 1));
    const knot = cloth.knots.$[i];
    const look = d.vec4f(wet.$[knot.piece]);
    const low = std.smoothstep(0.86, 1, -knot.uv.y / look.y);
    const v = cloth.speeds.$[i].xyz;
    const thrown = std.smoothstep(2.4, 7, std.length(v)) * 0.6;
    if (randf.sample() > look.x * look.x * (low * 0.9 + thrown)) {
      return;
    }
    const aside = randf.inUnitSphere();
    system.emit(
      Particle({
        position: cloth.points.$[i].xyz,
        age: 0,
        velocity: v * 0.8 + aside * (0.1 + thrown * 0.8),
        life: 1.1,
        color: d.vec4f(1),
        size: 0.011 + randf.sample() * 0.012,
        seed: randf.sample(),
      }),
    );
  });
  const dripping = root.createComputePipeline({ compute: drip });
  let turns = 0;

  return {
    drawing: system.drawing,
    spawn: system.spawn,
    compact: system.compact,
    write(soaked: readonly number[]) {
      turns = (turns + 1) % 4096;
      turn.write(turns * 0.137);
      wet.write(PIECES.map(({ height }, i) => d.vec4f(soaked[i]!, height, 0, 0)));
    },
    /** Lets fall what drips in `steps` steps. */
    drip(pass: TgpuComputePass, steps: number) {
      if (steps > 0) dripping.with(pass).dispatchWorkgroups(steps);
    },
    step: system.step,
  };
}

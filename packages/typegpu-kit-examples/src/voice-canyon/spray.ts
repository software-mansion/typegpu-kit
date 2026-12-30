// Spray, thrown up wherever the simulated water falls, and the rainbow the low sun draws over the last fall

import { cameras, Particle, particles, passes, pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CELLS, FALLS, SIZE, uvOf, xAt } from './layout.ts';
import type { Light } from './light.ts';
import type { Rock } from './rock.ts';
import type { Water } from './water.ts';

/** Puffs tried a second, and the most tried in a frame. */
export const TRIES = 11_520;
const MOST = 512;
const CAPACITY = 2048;
/** The rainbow's radius, the width of one of its bands, and how bright it stands. */
const BOW = { radius: 1.12, band: 0.045, strength: 0.34 };

const Fall = d.struct({ x: d.f32, drop: d.f32 });
const Air = d.struct({
  time: d.f32,
  /** How readily the falls throw spray, and how many puffs this frame tries. */
  amount: d.f32,
  tries: d.f32,
  /** How much of the first surge of a flood runs. */
  surge: d.f32,
  /** The middle of the rainbow's circle, and how much of the bow shows. */
  bowAt: d.vec3f,
  bow: d.f32,
});

export function createSpray(
  root: TgpuRoot,
  options: { step: number; water: Water; light: Light; rock: Rock },
) {
  const { step, water, light, rock } = options;
  const air = root.createUniform(Air);
  const falls = root.createReadonly(
    d.arrayOf(Fall, FALLS.length),
    FALLS.map(({ s, drop }) => ({ x: xAt(s), drop })),
  );
  const river = water.river.createView(d.texture2d(d.f32));
  const face = water.face.createView(d.texture2d(d.f32));

  const mist = particles.create(root, {
    capacity: CAPACITY,
    step,
    blend: 'over',
    label: 'spray',
    settings: { gravity: [0, -0.5, 0], drag: 2.2 },
    shade: (puff, local) => {
      'use gpu';
      const age = puff.age / puff.life;
      const wisp = rock.noise(local * 0.05 + puff.seed + d.vec2f(0, age * 0.03)).y;
      const soft = std.saturate(1 - std.length(local) + wisp * 0.45);
      const alpha = soft * soft * puff.color.w * std.smoothstep(0, 0.15, age) * (1 - age);
      const color = light.sun.$.color * (0.16 + 0.36 * puff.color.x) + light.sun.$.sky * 0.8;
      return d.vec4f(color * alpha, alpha);
    },
  });

  const Bow = d.struct({ position: d.vec4f, local: d.vec2f, falling: d.f32 });
  const bow = passes.drawing({
    label: 'rainbow',
    draw: (pass) => pass.draw(6),
    Vertex: Bow,
    at: (index) => {
      'use gpu';
      const corner = d.vec2f(d.f32(index % 2), d.f32(std.intdiv(index + 1, 3) % 2)) * 2 - 1;
      const local = corner * (BOW.radius + BOW.band * 4);
      const eye = cameras.current.$;
      const world = air.$.bowAt + eye.right * local.x + eye.up * local.y;
      // No water over the fall, no bow
      let falling = d.f32(0);
      for (let i = 0; i < 6; i++) {
        const p = air.$.bowAt.xz + d.vec2f(-0.9, d.f32(i) * 0.08 - 0.25);
        const cell = d.vec2u(std.saturate(uvOf(p)) * d.vec2f(CELLS.x - 1, CELLS.z - 1));
        falling += std.smoothstep(0.004, 0.03, std.textureLoad(river.$, cell, 0).x) / 3;
      }
      return Bow({ position: cameras.toClip(world), local, falling: std.saturate(falling) });
    },
    pixelOf: ({ local, falling }) => {
      'use gpu';
      const off = std.length(local) - BOW.radius;
      const bands = (d.vec3f(off) - d.vec3f(1.5, 0, -1.5) * BOW.band) / BOW.band;
      const drift = rock.noise(local * 0.06 + d.vec2f(air.$.time * 0.006, 0)).x;
      // Brightest over the fall, where the air is full of water
      const wet = std.smoothstep(1.15, -0.8, local.x) * std.smoothstep(-0.1, 0.5, local.y);
      const shown = air.$.bow * falling * BOW.strength * wet * (0.8 + drift * 0.7);
      return d.vec4f(std.exp(bands * bands * -0.7) * std.max(shown, 0), 0);
    },
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
  });

  const throwing = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(function throwSpray({ gid }) {
      'use gpu';
      if (d.f32(gid.x) >= air.$.tries) {
        return;
      }
      randf.seed2(d.vec2f(d.f32(gid.x), air.$.time));
      const fall = falls.$[gid.x % FALLS.length];
      const p = d.vec2f(fall.x + randf.normal(0.16, 0.12), (randf.sample() - 0.5) * SIZE.z);
      const cell = d.vec2u(std.saturate(uvOf(p)) * d.vec2f(CELLS.x - 1, CELLS.z - 1));
      const flow = std.textureLoad(river.$, cell, 0);
      const speed = std.length(flow.yz);
      if (flow.x < 0.012 || flow.w * speed * fall.drop * air.$.amount < randf.sample() * 0.3) {
        return;
      }
      const level = std.textureLoad(face.$, cell, 0).x;
      const lit = light.reaching(d.vec3f(p.x, level + 0.3, p.y), d.vec3f(0, 1, 0)).x;
      mist.emit(
        Particle({
          position: d.vec3f(p.x, level + 0.03, p.y),
          age: 0,
          velocity: d.vec3f(
            flow.y * 0.2 + randf.normal(0.05, 0.45),
            0.25 + randf.sample() * 1.1 * fall.drop + randf.sample() * 0.2,
            flow.z * 0.2 + randf.normal(0, 0.12),
          ),
          life: 0.7 + randf.sample() * 1.1,
          color: d.vec4f(lit, 0, 0, 0.035 + 0.02 * std.saturate(fall.drop)),
          size: (0.1 + (0.12 + randf.sample() * 0.5) * fall.drop) * (1 + air.$.surge * 0.9),
          seed: randf.sample(),
        }),
      );
    }),
  });

  return {
    air,
    system: mist,
    bow,
    /** Throws spray where the falls run; `spawn` it, step and compact it as any particles. */
    record(pass: TgpuComputePass) {
      throwing.with(pass).dispatchWorkgroups(MOST / 64);
    },
  };
}

export type Spray = ReturnType<typeof createSpray>;

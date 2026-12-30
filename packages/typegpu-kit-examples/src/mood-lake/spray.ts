import { randf } from '@typegpu/noise';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Faces } from './relief.ts';
import { drop } from './shapes.ts';
import { createToy, Stand } from './toys.ts';
import type { Water } from './water.ts';

const COUNT = 44;
/** Seconds a drop flies, and what pulls it down, in world units. */
const FLIGHT = 0.4;
const PULL = 7;

/** Drops thrown up where water falls from a face onto the table. */
export function createSpray(
  root: TgpuRoot,
  options: { faces: Faces; water: Water; clock: TgpuUniform<d.F32> },
) {
  const { faces, water, clock } = options;
  const face = root.createUniform(d.u32);
  let falls = false;

  const drops = createToy(root, {
    label: 'spray',
    shape: drop(),
    count: () => (falls ? COUNT : 0),
    stand: (i) => {
      'use gpu';
      const phase = clock.$ / FLIGHT + std.fract(d.f32(i) * 0.61803);
      const age = std.fract(phase) * FLIGHT;
      randf.seed2(d.vec2f(d.f32(i) + 0.5, std.floor(phase)));
      // Anywhere along the chin's half of the rim
      const turn = 0.25 + randf.sample() * (Math.PI - 0.5);
      const way = d.vec2f(std.cos(turn), std.sin(turn));
      const over = water.overRim(way, face.$).x;
      const own = faces.$[face.$]!;
      const speed = d.vec2f(0.25 + randf.sample() * 0.7, 0.7 + randf.sample() * 0.8);
      const out = own.size * 1.05 + speed.x * age;
      const height = 0.03 + speed.y * age - (PULL / 2) * age * age;
      const shown = std.smoothstep(0.003, 0.008, over) * std.step(0, height);
      return Stand({
        position: d.vec3f(own.place.x + way.x * out, height, own.place.y + way.y * out),
        size: d.vec3f((0.05 + randf.sample() * 0.05) * shown),
        forward: d.vec3f(0, 0, 1),
        up: d.vec3f(way.x * speed.x, speed.y - PULL * age + 1e-3, way.y * speed.x),
        tint: d.vec3f(1.7, 1.5, 1.2),
      });
    },
    gloss: 1.2,
  });

  return {
    drops,
    /** Throws drops from face `tile` while water `runs` off it. */
    write(tile: number, runs: boolean) {
      falls = runs;
      face.write(tile);
    },
  };
}

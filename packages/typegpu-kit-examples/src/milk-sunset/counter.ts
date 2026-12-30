// What stands round the glass as a ray meets it: the polished counter, the shelves and the torch

import { d, std, type TgpuUniform } from 'typegpu';
import type { Bar } from './bar.ts';
import type { Caustics } from './caustics.ts';
import { SEA, type World } from './glass.ts';
import { seen, type Light } from './light.ts';

/** Schlick's share of light a surface mirrors, with `head` of it head on. */
export const fresnel = (cosine: number, head: number) => {
  'use gpu';
  return head + (1 - head) * std.pow(1 - std.saturate(cosine), 5);
};

export function createCounter(options: {
  readonly world: TgpuUniform<typeof World>;
  readonly light: Light;
  readonly bar: Bar;
  readonly caustics: Caustics;
}) {
  const { world, light, bar, caustics } = options;

  /** The counter as it looks from above: stone, the torch's light on it and what the glass casts. */
  const counter = (p: d.v3f) => {
    'use gpu';
    const stone = bar.stone(p.xz);
    const to = world.$.torch - p;
    const away = std.length(to);
    const slant = std.saturate(to.y / away);
    const spill = light.beamAt(p) * slant * bar.pastGlass(p) * 0.16;
    const cast = caustics.at(p.xz);
    // The drink glows on the stone round its foot
    const radius = std.length(p.xz);
    const near =
      d.vec3f(p.x / std.max(radius, 1), SEA + 0.35, p.z / std.max(radius, 1)) *
      d.vec3f(0.8, 1, 0.8);
    const glow = seen(light.glowAt(near)) * (1.6 / (1 + (radius - 0.6) ** 2 * 5));
    const foot = std.smoothstep(0.96, 1.5, radius) * 0.75 + 0.25;
    return (
      stone * (d.vec3f(0.05, 0.06, 0.085) + d.vec3f(spill) + glow + cast) * foot + cast * 0.012
    );
  };

  /** Light from the counter and the room, with `sharp` of the lights on the shelves. */
  const beyond = (from: d.v3f, dir: d.v3f, sharp: number) => {
    'use gpu';
    if (dir.y < -0.001) {
      const far = -from.y / dir.y;
      const p = from + dir * far;
      if (p.z > -7.5) {
        return counter(p);
      }
    }
    return bar.room(from, dir, sharp);
  };

  /** Light arriving along a ray outside the glass that misses it, with `sharp` of the lights. */
  const around = (from: d.v3f, dir: d.v3f, sharp: number) => {
    'use gpu';
    const torch = bar.torchAlong(from, dir);
    if (torch.w >= 0) {
      return torch.xyz * sharp;
    }
    return beyond(from, dir, sharp);
  };

  return { counter, beyond, around };
}
export type Counter = ReturnType<typeof createCounter>;

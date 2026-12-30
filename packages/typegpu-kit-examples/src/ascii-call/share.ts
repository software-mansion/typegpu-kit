// A shared screen, which shows the call it is shared on: the last frame, through the matcher again

import { passes, type targets } from '@typegpu/kit';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Pose } from './clay.ts';
import { cornersOf, Seen } from './stage.ts';

export function createShare(
  root: TgpuRoot,
  options: {
    readonly who: number;
    readonly poses: TgpuUniform<d.WgslArray<typeof Pose>>;
    readonly picture: targets.Target<{ format: 'rgba8unorm'; sampled: true }>;
    readonly visible: () => boolean;
  },
) {
  const { who, poses, picture, visible } = options;
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  return passes.drawing({
    label: 'shared screen',
    ...cornersOf(poses, who),
    pixelOf: ({ at }) => {
      'use gpu';
      const uv = at * d.vec2f(0.5, -0.5) + 0.5;
      const step = 1 / poses.$[who].stage.zw;
      let color = d.vec3f();
      for (let i = d.u32(0); i < 4; i++) {
        const off = (d.vec2f(d.f32(i & 1), d.f32(i >>> 1)) - 0.5) * step * 1.2;
        color += std.textureSampleLevel(picture.$, sampler.$, uv + off, 0).rgb / 4;
      }
      const most = std.max(color.r, color.g, color.b);
      return Seen({
        color: d.vec4f(color / std.max(most, 0.05), 0),
        form: d.vec4f(std.smoothstep(0.1, 0.85, most), 0, 0, 1),
      });
    },
    draw: (pass) => {
      if (visible()) pass.draw(4);
    },
  });
}

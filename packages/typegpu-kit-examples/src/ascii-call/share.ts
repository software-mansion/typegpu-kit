// A shared screen, which shows the call it is shared on: the last frame, through the matcher again

import { passes, tone, type targets } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import type { Pose } from './clay.ts';
import { cornersOf, Seen, type Sampler } from './stage.ts';

export function createShare(options: {
  readonly who: number;
  readonly poses: TgpuUniform<d.WgslArray<typeof Pose>>;
  readonly picture: targets.Target<{ format: 'rgba8unorm'; sampled: true }>;
  readonly sampler: Sampler;
  readonly visible: () => boolean;
}) {
  const { who, poses, picture, sampler, visible } = options;
  return passes.drawing({
    label: 'shared screen',
    ...cornersOf(poses, who),
    pixelOf: ({ at }) => {
      'use gpu';
      const uv = at * d.vec2f(0.5, -0.5) + 0.5;
      const step = 1 / poses.$[who].stage.zw;
      const color = std.textureSampleLevel(picture.$, sampler.$, uv, 0).rgb;
      let round = d.vec3f();
      for (let i = d.u32(0); i < 8; i++) {
        const turn = (d.f32(i) * Math.PI) / 4;
        const beside = uv + d.vec2f(std.cos(turn), std.sin(turn)) * step * 14;
        round += std.textureSampleLevel(picture.$, sampler.$, beside, 0).rgb / 8;
      }
      const most = std.max(color.r, color.g, color.b);
      // What stands out of its surroundings counts for more than what is merely bright
      const apart = std.length(color - round);
      const light = std.mix(tone.luminance(color), most, 0.3);
      const lit = std.smoothstep(0.1, 0.8, light) * 0.75 + apart * most;
      return Seen({
        color: d.vec4f(color / std.max(most, 0.05), 0),
        form: d.vec4f(std.saturate(lit), 0, 0, 1),
      });
    },
    draw: (pass) => {
      if (visible()) pass.draw(4);
    },
  });
}

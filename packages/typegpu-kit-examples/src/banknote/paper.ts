// The sheet: how it curls, and where a ray meets it

import { d, std, tgpu } from 'typegpu';

/** How far the paper rises off its plane at `q`. */
export const riseAt = tgpu.fn(
  [d.vec2f],
  d.f32,
)((q) => {
  'use gpu';
  return std.cos(q.x * 1.5 + q.y * 0.35 + 0.5) * 0.035 - 0.02;
});

/** How far along a ray the paper is. It is nearly flat, so a few guesses at its height settle. */
export const reachPaper = tgpu.fn(
  [d.vec3f, d.vec3f],
  d.f32,
)((origin, toward) => {
  'use gpu';
  let t = -origin.z / toward.z;
  for (const _ of tgpu.unroll(std.range(3))) {
    t = (riseAt(origin.xy + toward.xy * t) - origin.z) / toward.z;
  }
  return t;
});

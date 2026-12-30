// Sandstone, one solid through the whole block, so the cut shows the beds the ledges stand on

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { PITCH, WAVE } from './layout.ts';
import { bedding, type Relief } from './relief.ts';
import { BARS } from './voice.ts';

const GRAIN = 512;
const WORKGROUP = 8;

/** The flat bubble's paper and the ink of its waveform, linear. */
export const PAPER = d.vec3f(0.93, 0.85, 0.74);
export const INK = d.vec3f(0.62, 0.17, 0.065);

const RUST = d.vec3f(0.5, 0.125, 0.045);
const ORANGE = d.vec3f(0.8, 0.3, 0.1);
const SALMON = d.vec3f(0.87, 0.47, 0.25);
const CREAM = d.vec3f(0.92, 0.74, 0.52);
const MAROON = d.vec3f(0.23, 0.055, 0.035);

export const Face = d.struct({ color: d.vec3f, normal: d.vec3f });

export function createRock(root: TgpuRoot, relief: Relief) {
  const texture = root
    .createTexture({ size: [GRAIN, GRAIN], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const store = texture.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const grain = texture.createView(d.texture2d(d.f32));
  const mirrored = root.createSampler({
    addressModeU: 'mirror-repeat',
    addressModeV: 'mirror-repeat',
    magFilter: 'linear',
    minFilter: 'linear',
  });

  /** Noise at two scales, then two of streaks: across and down. */
  const bake = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(function bakeGrain({ gid }) {
    'use gpu';
    const p = d.vec2f(gid.xy) / GRAIN;
    const broad =
      perlin2d.sample(p * 7) + perlin2d.sample(p * 15 + 3) * 0.5 + perlin2d.sample(p * 31) * 0.25;
    const fine = perlin2d.sample(p * 47 + 7) + perlin2d.sample(p * 93 + 2) * 0.6;
    const beds =
      perlin2d.sample(d.vec2f(p.x * 2, p.y * 23)) +
      perlin2d.sample(d.vec2f(p.x * 5, p.y * 61)) * 0.6;
    const other = perlin2d.sample(p * 11 + 40) + perlin2d.sample(p * 23 + 50) * 0.5;
    std.textureStore(store.$, gid.xy, d.vec4f(broad, fine, beds, other));
  });
  const baking = root.createComputePipeline({ compute: bake });

  /** The noise at `uv`, one tile a unit. */
  const noise = (uv: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(grain.$, mirrored.$, uv, 0);
  };

  /** The colour of the beds through `p`, wherever the rock is cut. `pixel` is a pixel's size. */
  const bedsAt = (p: d.v3f, pixel: number) => {
    'use gpu';
    const warp = noise(p.xz * 0.11 + d.vec2f(0.13, p.y * 0.05)).x * 0.07;
    const bed = bedding(p) + warp;
    // Thick beds of a few colours, then thin partings
    const thick = noise(d.vec2f(0.37 + p.x * 0.004, bed * 0.34)).x;
    const thin = noise(d.vec2f(0.71 + p.x * 0.011, bed * 0.62)).z;
    const partings = noise(d.vec2f(0.21 + p.x * 0.02, bed * 1.7)).z * std.saturate(0.02 / pixel);
    let color = std.mix(ORANGE, RUST, std.smoothstep(0.02, 0.42, thick));
    color = std.mix(color, SALMON, std.smoothstep(-0.02, -0.3, thick));
    color = std.mix(color, CREAM, std.smoothstep(0.32, 0.5, thin) * 0.85);
    color = std.mix(color, MAROON, std.smoothstep(-0.36, -0.55, thin) * 0.75);
    return color * (1 + partings * 0.3);
  };

  /** Ink where the bubble's marks are: the bars of the waveform. */
  const inkAt = (p: d.v2f, pixel: number) => {
    'use gpu';
    const bar = std.clamp(std.floor((p.x - WAVE.from) / PITCH), 0, BARS - 1);
    const across = p.x - WAVE.from - (bar + 0.5) * PITCH;
    const tall = relief.loud.$[d.u32(bar)];
    const reach = 0.06 + tall * 1.12;
    const capsule = std.length(d.vec2f(across, std.max(std.abs(p.y) - reach, 0))) - PITCH * 0.3;
    return std.saturate(0.5 - capsule / pixel);
  };

  /** What the top of the block is made of at `p`: rock, sand where it lies level, stains below. */
  const topAt = (p: d.v3f, normal: d.v3f, wet: number, tide: number, pixel: number) => {
    'use gpu';
    let color = bedsAt(p, pixel);
    const fine = noise(p.xz * 0.9).y * std.saturate(0.03 / pixel);
    const broad = noise(p.xz * 0.23 + 0.4);
    // Drifts of sand on the ledges
    const level = std.smoothstep(0.86, 0.985, normal.y + broad.x * 0.03);
    const sand = std.mix(SALMON, CREAM, 0.42 + broad.w * 0.4) * (1 + fine * 0.1);
    color = std.mix(color, sand, level * 0.72);
    // Desert varnish runs down the cliffs
    const steep = 1 - std.smoothstep(0.25, 0.7, normal.y);
    const streak = noise(d.vec2f((p.x + p.z * 0.6) * 1.35, p.y * 0.09)).y;
    color *= 1 - steep * std.smoothstep(0.1, 0.8, streak) * 0.5;
    color *= 1 + fine * 0.12 * (1 - level);
    // The wash is dark where it is wet, and keeps a pale line of silt where the water stood
    const soaked = std.smoothstep(0.03, 0.55, wet);
    const luma = std.dot(color, d.vec3f(0.3, 0.6, 0.1));
    color = std.mix(color, std.mix(d.vec3f(luma), color, 1.2) * d.vec3f(0.46, 0.38, 0.36), soaked);
    color = std.mix(color, CREAM * 0.8, std.smoothstep(0.004, 0.05, tide) * (1 - soaked) * 0.5);
    // Grain and beds roughen the face
    const relieved = d.vec3f(
      noise(p.xz * 1.1 + 0.2).y,
      noise(d.vec2f(p.x * 0.3 + p.z * 0.3, bedding(p) * 1.4)).z * 1.4,
      noise(p.xz * 1.1 + 0.7).y,
    );
    const rough = (0.1 + 0.16 * steep) * (1 - soaked * 0.5) * std.saturate(0.02 / pixel);
    return Face({ color, normal: std.normalize(normal + relieved * rough) });
  };

  return {
    noise,
    bedsAt,
    inkAt,
    topAt,
    bake(pass: TgpuComputePass) {
      baking.with(pass).dispatchWorkgroups(GRAIN / WORKGROUP, GRAIN / WORKGROUP);
    },
  };
}

export type Rock = ReturnType<typeof createRock>;

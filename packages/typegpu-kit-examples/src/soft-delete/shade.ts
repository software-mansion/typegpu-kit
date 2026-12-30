import { bindings, cameras, passes, targets } from '@typegpu/kit';
import { mat4 } from 'wgpu-matrix';
import { d, std, tgpu, type Configurable, type TgpuRoot } from 'typegpu';
import { SUN } from './light.ts';

/** Texels of the map, and the ground it covers: its middle and half its width and height as the sun sees it. */
const SIZE = { width: 2048, height: 1024 };
const MIDDLE = [0, 0, -34];
const HALF = { width: 92, height: 21 };

/** The sunlight that reaches the ground, tinted by the nylon it came through. */
export const sunOn = tgpu.slot<(world: d.v3f) => d.v3f>((_world: d.v3f) => {
  'use gpu';
  return d.vec3f(1);
});

/**
 * Share of its height that something in the air throws its shade from. So low a sun would throw it
 * far out of the picture.
 */
const BROUGHT_DOWN = 0.34;

/** Clip-space position of a point in the air, as the map sees it. */
export const toShade = (world: d.v3f) => {
  'use gpu';
  return cameras.toClip(d.vec3f(world.x, world.y * BROUGHT_DOWN, world.z));
};

/** Multiplies the light that is left by what a drawing lets through. */
export const FILTER = {
  color: { srcFactor: 'dst', dstFactor: 'zero' },
  alpha: { srcFactor: 'dst', dstFactor: 'zero' },
} as const satisfies GPUBlendState;

/**
 * A picture of the light that crosses the air, seen from the sun. Every ray ends on the land, so
 * whatever stands in it shades the land, and nylon tints it.
 */
export function createShade(root: TgpuRoot) {
  const map = targets.create(root, SIZE, { light: { format: 'rgba8unorm', sampled: true } });
  const view = cameras.custom(root);
  const eye = MIDDLE.map((at, k) => at + [SUN.x, SUN.y, SUN.z][k]! * 200);
  const look = mat4.lookAt(eye, MIDDLE, [0, 1, 0]);
  const frame = mat4.ortho(-HALF.width, HALF.width, -HALF.height, HALF.height, 1, 420);
  view.write(look, frame);
  const pass = passes.create(root, {
    color: map.light,
    clearColor: [1, 1, 1, 1],
    camera: view,
    label: 'light through nylon',
  });
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const shared = bindings.layout({ light: { texture: d.texture2d() } });
  const part = shared.bind({ light: map.light });

  const light = (world: d.v3f) => {
    'use gpu';
    const clip = view.uniform.$.viewProjection * d.vec4f(world, 1);
    const uv = d.vec2f(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    const texel = d.vec2f(1 / SIZE.width, 1 / SIZE.height);
    let sum = d.vec3f(0);
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        const at = uv + d.vec2f(d.f32(x) * 1.6, d.f32(y) * 1.1) * texel;
        sum += std.textureSampleLevel(part.$.light, sampler.$, at, 0).xyz;
      }
    }
    const rim = std.max(std.abs(clip.x), std.abs(clip.y));
    return std.mix(sum / 9, d.vec3f(1), std.smoothstep(0.88, 1, rim));
  };
  return {
    pass,
    part,
    fill: (cfg: Configurable) => cfg.with(sunOn, light),
  };
}

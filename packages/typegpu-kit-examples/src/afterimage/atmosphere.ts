import {
  cameras,
  shading,
  targets,
  type Frame,
  type Lighting,
  type SizeSource,
  post,
} from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { ordered } from './signal.ts';

export function createAtmosphere(
  root: TgpuRoot,
  view: cameras.View,
  light: Lighting,
  options: { size: SizeSource; source: post.Rendered; depth: targets.Target<typeof targets.DEPTH> },
) {
  const { size, source, depth } = options;
  const screen = targets.create(root, size, { hdr: { format: 'rgba16float', sampled: true } });
  const fragment = (uv: d.v2f) => {
    'use gpu';
    const dimensions = std.textureDimensions(depth.$);
    const pixel = std.min(d.vec2i(uv * d.vec2f(dimensions)), d.vec2i(dimensions) - 1);
    const z = std.textureLoad(depth.$, pixel, 0);
    const camera = cameras.current.$;
    const ray = cameras.rayOf(camera, uv * d.vec2f(2, -2) + d.vec2f(-1, 1));
    const distance = std.min(
      38,
      cameras.distanceOf(camera, z) /
        std.max(0.1, std.dot(ray.direction, cameras.forwardOf(camera))),
    );
    const stride = distance / 24;
    // March from the dither's threshold, so the steps' grain repeats its pattern
    const offset = ordered(d.vec2u(pixel));
    let beam = d.f32(0);
    for (let step = d.u32(0); step < 24; step++) {
      const world = ray.origin + ray.direction * ((d.f32(step) + offset) * stride);
      const inside =
        std.smoothstep(-6.6, -5.8, world.x) *
        (1 - std.smoothstep(4.6, 5, world.x)) *
        (1 - std.smoothstep(9.5, 10.1, world.y)) *
        std.smoothstep(-20, -18.5, world.z) *
        (1 - std.smoothstep(13.5, 15, world.z));
      const density = 0.018 * std.exp(-std.max(0, world.y) * 0.065) * inside;
      const lit = shading.sunShare(shading.pointAt(world, d.vec3f(0, 1, 0)));
      beam += lit * density * stride;
    }
    const facing = std.pow(std.saturate(std.dot(ray.direction, shading.towardsSun())), 8);
    const shafts = d.vec3f(1, 0.69, 0.36) * (beam * (1 + facing * 2.5));
    const picture = post.sample(uv).xyz;
    return d.vec4f(picture + shafts, 1);
  };
  const effect = post.create(root, {
    source,
    format: screen.hdr.format,
    shared: [depth],
    fragment: tgpu.fn(fragment).pipe(view.inject()).pipe(light.inject()),
  });
  return {
    screen,
    initAsync: effect.initAsync,
    record(frame: Frame) {
      screen.fit();
      effect.record(frame, screen.hdr.view);
    },
    destroy() {
      screen.destroy();
    },
  };
}

// The evening inside the battery: a 160° panorama of the sky, after Hillaire's atmosphere tables, with
// somebody's house, tree and swing traced on the near hill and lit by that sky

import { skies, type Scope } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { common, d, std, tgpu, type TgpuRenderCommands } from 'typegpu';
import type { Atmosphere } from '../ocean/atmosphere.ts';
import { createAloft } from './aloft.ts';
import { BOTTOM, SPAN, TOP } from './day.ts';
import { createHorizon } from './horizon.ts';
import { createInside, EYE, EYE_HEIGHT, LAMP } from './inside.ts';
import { createSurface } from './surface.ts';

const STEPS = 72;
const FAR = 15;
/** Radians between two pixels of the picture. */
const PIXEL = SPAN / 1920;

export function createWorld(
  root: Scope,
  {
    atmosphere,
    noise,
    format,
  }: { atmosphere: Atmosphere; noise: Inject; format: GPUTextureFormat },
) {
  const inside = createInside(root, atmosphere);
  const { world, joints, birds, overhead } = inside;
  const { sceneAt, near } = createSurface(inside);
  const beyond = createHorizon(inside);
  const flown = createAloft(inside);
  const starAt = skies.stars({ cells: 60, chance: 0.2, size: 1.1 });

  /** Curtains drawn from both sides, with how far they cover, thin enough for the day to glow through. */
  const curtains = (uv: d.v2f, ray: d.v3f) => {
    'use gpu';
    const drawn = world.$.curtain;
    if (drawn < 0.002) return d.vec4f();
    const side = std.min(uv.x, 1 - uv.x) * 2;
    const hem = drawn * 1.03 + std.sin(uv.y * 5 + world.$.time) * 0.012 * (1 - drawn);
    // Drawn cloth hangs flatter than cloth gathered at the side
    const across = side / std.max(drawn, 0.12);
    const fold =
      across * 34 + std.sin(across * 21 + 2) * 1.7 + std.sin(uv.y * 3 + across * 9) * 0.5;
    const pleat = std.sin(fold) * (1.1 - 0.35 * drawn);
    const outside = atmosphere.skyRadiance(
      std.normalize(d.vec3f(ray.x, std.max(ray.y, 0.12), ray.z)),
    );
    const sun = atmosphere.sunDirection();
    const hot = std.exp(-std.acos(std.clamp(std.dot(ray, sun), -1, 1)) * 5) * 0.5;
    const cloth = d.vec3f(0.96, 0.66, 0.1);
    const lit =
      outside + atmosphere.sunTransmittanceAt(EYE_HEIGHT) * hot + LAMP * (0.045 * world.$.lamp);
    const glow = cloth * lit * (0.38 + 0.3 * pleat) * (0.75 + 0.25 * std.smoothstep(1, 0.8, uv.y));
    return d.vec4f(glow, std.smoothstep(hem + 0.004, hem - 0.004, side));
  };

  const fragment = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
    'use gpu';
    const azimuth = (uv.x - 0.5) * SPAN;
    const ray = std.normalize(
      d.vec3f(std.sin(azimuth), std.mix(TOP, BOTTOM, uv.y), -std.cos(azimuth)),
    );
    overhead.$ = atmosphere.skyRadiance(d.vec3f(0, 1, 0));
    const exposure = world.$.exposure;
    // Read before any branch, for it takes derivatives
    const star = starAt(ray);
    const cloth = curtains(uv, ray);
    if (cloth.w > 0.999) return d.vec4f(cloth.xyz * exposure, 1);
    const sun = atmosphere.sunDirection();
    const light = atmosphere.sunTransmittanceAt(EYE_HEIGHT);
    const twinkle = 0.75 + 0.25 * std.sin(world.$.time * (2 + star.seed.z * 5) + star.seed.y * 40);
    const stars =
      std.mix(d.vec3f(1, 0.75, 0.55), d.vec3f(0.65, 0.8, 1), star.seed.y) *
      (std.pow(star.seed.x, 5) * star.disc * twinkle * std.smoothstep(0, 0.3, ray.y) * 1.6e-4);

    let t = d.f32(1.8);
    let kind = d.f32(-1);
    let closest = d.f32(9);
    let edge = d.f32(0);
    let brushed = d.f32(0);
    // Only the near hill and what stands on it reach this high
    if (ray.y < 0.66) {
      for (let i = d.u32(0); i < STEPS; i++) {
        const hit = sceneAt(EYE + ray * t);
        // How near a pixel's cone comes to an edge that the ray itself misses
        const miss = hit.distance / (PIXEL * t);
        if (miss < closest) {
          closest = miss;
          edge = t;
          brushed = hit.kind;
        }
        if (hit.distance < 0.0012 * t) {
          kind = hit.kind;
          break;
        }
        t += hit.distance;
        if (t > FAR) {
          break;
        }
      }
    }
    const view = d.vec2f(azimuth, std.mix(TOP, BOTTOM, uv.y));
    let color = d.vec3f();
    if (kind >= 0) {
      color = near(ray, t, kind, sun, light);
    } else {
      color = flown(beyond(ray, azimuth, sun, light, stars), view, light);
      const cover = std.smoothstep(1.7, 0.6, closest);
      if (cover > 0.01) color = std.mix(color, near(ray, edge, brushed, sun, light), cover);
    }
    color = std.mix(color, cloth.xyz, cloth.w);
    return d.vec4f(std.min(color * exposure, d.vec3f(60)), 1);
  });

  const pipeline = root
    .pipe(noise)
    .createRenderPipeline({ vertex: common.fullScreenTriangle, fragment, targets: { format } });

  return {
    world,
    joints,
    birds,
    draw(pass: TgpuRenderCommands) {
      pipeline.with(pass).draw(3);
    },
  };
}

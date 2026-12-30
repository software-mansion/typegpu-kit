// What the parts of the evening share: its state, its eye, and the light of its sky

import type { Scope } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import type { Atmosphere } from '../ocean/atmosphere.ts';
import { BIRDS } from './flock.ts';
import { JOINTS } from './life.ts';

export const World = d.struct({
  exposure: d.f32,
  time: d.f32,
  /** The window's light, from 0 to 1. */
  lamp: d.f32,
  /** 1 with somebody at the window, who leans to the right by `peek`. */
  inside: d.f32,
  peek: d.f32,
  /** How high a mitten waves. */
  wave: d.f32,
  /** How far the curtains are drawn, and the kite is up. */
  curtain: d.f32,
  kite: d.f32,
  swing: d.f32,
  /** How well the birds spell their word, and below 0 with none about. */
  formed: d.f32,
  /** The least and the most of the birds' places. */
  flock: d.vec4f,
});

/** Metres above the sea of the eye, and in its own frame. */
export const EYE_HEIGHT = 60;
export const EYE = d.vec3f(0.05, 1.5, -2);

/** Light no sun gives: the night's airglow, and the lamp behind the window. */
export const AIRGLOW = d.vec3f(5e-7, 9e-7, 2.1e-6);
export const LAMP = d.vec3f(6e-4, 3.1e-4, 1e-4);

export const fbm = (p: d.v2f) => {
  'use gpu';
  return (
    perlin2d.sample(p) +
    perlin2d.sample(p * 2.03 + 7.1) * 0.5 +
    perlin2d.sample(p * 4.1 + 3.3) * 0.25 +
    perlin2d.sample(p * 8.3) * 0.12
  );
};

export function createInside(root: Scope, atmosphere: Atmosphere) {
  const world = root.createUniform(World);
  const joints = root.createUniform(d.arrayOf(d.vec4f, JOINTS));
  const birds = root.createUniform(d.arrayOf(d.vec4f, BIRDS));
  /** The light from straight overhead, which every surface reads, once a pixel. */
  const overhead = tgpu.privateVar(d.vec3f);

  /** Sky light on a matte surface facing `normal`: the sky it leans to, and the sky overhead. */
  const skyLight = (normal: d.v3f) => {
    'use gpu';
    const lean = std.normalize(d.vec3f(normal.x, std.max(normal.y, 0) + 0.32, normal.z));
    return (
      (atmosphere.skyRadiance(lean) * 0.55 + overhead.$ * 0.45) * (0.62 + 0.38 * normal.y) +
      AIRGLOW * 4
    );
  };

  return { atmosphere, world, joints, birds, overhead, skyLight };
}

export type Inside = ReturnType<typeof createInside>;

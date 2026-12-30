import { cameras, images, passes } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type Configurable, type TgpuRoot } from 'typegpu';
import { clearSky, skyOf, SUN } from './light.ts';

const SIZE = [2048, 768] as const;
/** Radians the picture spans either side of straight ahead, and up from the horizon. */
const WIDE = 1.35;
const TALL = 1.15;

const LIT = d.vec3f(1.75, 1.1, 0.66);
const SHADE = d.vec3f(0.36, 0.34, 0.46);

const fbm = (p: d.v2f, octaves: number) => {
  'use gpu';
  let sum = d.f32(0);
  let weight = d.f32(0.5);
  let q = d.vec2f(p);
  for (let i = 0; i < octaves; i++) {
    sum += perlin2d.sample(q) * weight;
    q = d.vec2f(q.x * 1.62 - q.y * 1.18, q.x * 1.18 + q.y * 1.62) + 7.3;
    weight *= 0.52;
  }
  return sum;
};

/** Thickness of the high broken cloud at a place on its sheet. */
const sheet = (p: d.v2f) => {
  'use gpu';
  const broad = fbm(p * 0.32 + 3.1, 3);
  const bits = fbm(d.vec2f(p.x * 0.95, p.y * 1.5) + broad * 1.2, 6);
  return std.saturate(bits * 1.5 + broad * 1.7 - 0.12);
};

/** Tops of the clouds banked along the horizon, in radians up, as rounded heaps. */
const heaps = (across: number, seed: number, size: number) => {
  'use gpu';
  const p = d.vec2f(across * size, seed);
  const mass = std.max(perlin2d.sample(p * 0.45) + 0.28, 0);
  const puff = 1 - std.abs(perlin2d.sample(p * 1.7 + 11));
  const small = 1 - std.abs(perlin2d.sample(p * 5.1 + 23));
  const tiny = 1 - std.abs(perlin2d.sample(p * 13.7 + 5));
  return mass * (0.5 + puff * puff * 0.62 + small * small * 0.2 + tiny * tiny * 0.07);
};

const painted = (direction: d.v3f, across: number, up: number) => {
  'use gpu';
  let color = clearSky(direction);
  const sun = std.max(std.dot(direction, SUN), 0);
  const near = std.pow(sun, 6);

  // Broken high cloud, seen from below in perspective, its edges lit by the low sun
  const place = d.vec2f(direction.x, direction.z) / (direction.y + 0.085);
  const thick = sheet(place);
  const ahead = sheet(place + std.normalize(d.vec2f(SUN.x, SUN.z)) * 0.17);
  const light = std.exp(-ahead * 2.1);
  const gold = std.mix(d.vec3f(1.3, 0.74, 0.55), LIT, near) * (0.55 + 0.9 * near);
  const high = std.mix(SHADE * 1.15, gold, light);
  const share = std.saturate(thick * 1.7) * std.smoothstep(0.03, 0.22, direction.y);
  color = std.mix(color, high, share * 0.82);

  // Heaped cloud along the horizon, three banks deep
  for (let bank = 0; bank < 3; bank++) {
    const b = d.f32(bank);
    const size = 3.1 + b * 1.5;
    const base = 0.052 - b * 0.017;
    const tall = 0.3 - b * 0.085;
    const top = base + heaps(across + b * 1.7, b * 9.1 + 2.3, size) * tall;
    const wisp = fbm(d.vec2f(across, up * 1.6) * (15 + b * 6), 4) * 0.02;
    const inside = top + wisp - up;
    const edge = 0.006 + 0.004 * b;
    const cover = std.smoothstep(0, edge, inside) * std.smoothstep(base - 0.03, base + 0.012, up + wisp);
    if (cover <= 0) continue;
    // Bright along the top and toward the sun, dim and blue in the belly
    const rim = std.exp(-inside * 34);
    const billow = fbm(d.vec2f(across * 9, up * 13) + b * 4, 5);
    const lit = std.saturate(rim * 0.85 + billow * 0.75 + 0.12 + near * 0.35);
    const body = std.mix(SHADE * std.mix(1, 1.35, b / 2), std.mix(d.vec3f(1.15, 0.78, 0.62), LIT, near), lit);
    const air = std.mix(body, clearSky(direction), 0.16 + b * 0.2);
    color = std.mix(color, air, cover * 0.96);
  }
  return color;
};

/** The evening sky, painted once into a texture. */
export function createSky(root: TgpuRoot) {
  const texture = root
    .createTexture({ size: SIZE, format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const noise = perlin2d.staticCache({ root, size: d.vec2u(256, 256) });
  const baking = images.baker(root, texture, {
    texel: tgpu.fn((uv: d.v2f) => {
      'use gpu';
      const across = (uv.x * 2 - 1) * WIDE;
      const up = uv.y * uv.y * TALL;
      const level = std.cos(up);
      const direction = d.vec3f(std.sin(across) * level, std.sin(up), -std.cos(across) * level);
      return d.vec4f(painted(direction, across, up), 1);
    }).pipe(noise.inject()),
  });
  const view = texture.createView();
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const sky = (direction: d.v3f) => {
    'use gpu';
    const across = std.atan2(direction.x, -direction.z);
    const up = std.asin(std.clamp(direction.y, 0, 1));
    const uv = d.vec2f((across / WIDE) * 0.5 + 0.5, std.sqrt(up / TALL));
    return std.textureSampleLevel(view.$, sampler.$, uv, 0).xyz;
  };

  let painted_ = false;
  return {
    /** Paints the sky before the first frame. */
    bake(encoder: Parameters<typeof baking.record>[0]) {
      if (!painted_) baking.record(encoder);
      painted_ = true;
    },
    fill: (cfg: Configurable) => cfg.with(skyOf, sky),
    drawing: passes.drawing({
      ...passes.fullScreen,
      label: 'sky',
      only: 'color',
      depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
      pixelOf: ({ uv }) => {
        'use gpu';
        const ray = cameras.rayOf(cameras.current.$, d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2));
        const direction = ray.direction;
        const color = skyOf.$(direction);
        const disc = std.smoothstep(0.99955, 0.9998, std.dot(direction, SUN));
        return d.vec4f(color + d.vec3f(14, 9.5, 5) * disc, 1);
      },
    }),
  };
}

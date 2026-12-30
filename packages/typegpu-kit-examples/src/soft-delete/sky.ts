import { cameras, images, passes } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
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

/** A heap of cloud at a point: distance to its outline, and the slope of the puff it is on. */
const Puff = d.struct({ distance: d.f32, slope: d.vec2f });

/** Clouds heaped from round puffs of three sizes on a level base, `size` radians to a puff. */
const heap = (p: d.v2f, seed: number, size: number, tall: number) => {
  'use gpu';
  let least = d.f32(9);
  let slope = d.vec2f(0, 1);
  let wide = d.f32(size);
  for (let octave = 0; octave < 4; octave++) {
    const cell = std.floor(p.x / wide);
    for (let k = -2; k <= 2; k++) {
      const id = cell + d.f32(k);
      for (let deep = 0; deep < 3; deep++) {
        randf.seed4(d.vec4f(id, seed, d.f32(octave), d.f32(deep)));
        const across = (id + randf.sample()) * wide;
        // Whole banks rise and leave gaps between them
        const mass = std.saturate(
          perlin2d.sample(d.vec2f(across * 2.3 + seed * 3.7, seed)) * 1.5 + 0.42,
        );
        const radius = wide * (0.42 + 0.4 * randf.sample()) * std.sqrt(mass);
        const height = tall * mass * std.sqrt(randf.sample()) * (0.72 + 0.12 * d.f32(octave));
        const off = p - d.vec2f(across, height);
        const distance = std.length(off) - radius;
        if (distance < least) {
          least = distance;
          slope = off / std.max(radius, 1e-4);
        }
      }
    }
    wide *= 0.52;
  }
  return Puff({ distance: least, slope });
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
  const toSun = std.normalize(d.vec2f(std.atan2(SUN.x, -SUN.z) - across, SUN.y - up));
  for (let bank = 0; bank < 3; bank++) {
    const b = d.f32(bank);
    const base = 0.075 - b * 0.026;
    const wisp = d.vec2f(
      fbm(d.vec2f(across, up) * 26 + b * 5, 4),
      fbm(d.vec2f(across, up) * 26 + b * 5 + 31, 4),
    );
    const p = d.vec2f(across, up - base) + wisp * 0.013;
    const puff = heap(p, b * 9.1 + 4.3, 0.15 - b * 0.035, 0.17 - b * 0.04);
    const blur = 0.004 + 0.002 * b;
    const cover = std.smoothstep(blur, -blur, puff.distance) * std.smoothstep(-0.022, 0.012, p.y);
    if (cover <= 0) continue;
    // Each puff is lit from the sun's side, gold on its rim and blue in its belly
    const facing = std.dot(puff.slope, toSun) * 0.5 + 0.5;
    const top = std.saturate(puff.slope.y * 0.5 + 0.5);
    const rim = std.exp(puff.distance * 70) * (0.35 + near);
    const lit = std.saturate(facing * 0.62 + top * 0.3 + rim - 0.18 + wisp.x * 0.5);
    const warm = std.mix(d.vec3f(1.12, 0.74, 0.62), LIT * 1.1, near);
    const body = std.mix(SHADE * std.mix(1.05, 1.4, b / 2), warm, lit);
    const air = std.mix(body, clearSky(direction), 0.1 + b * 0.2);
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
    texel: tgpu
      .fn((uv: d.v2f) => {
        'use gpu';
        const across = (uv.x * 2 - 1) * WIDE;
        const up = uv.y * uv.y * TALL;
        const level = std.cos(up);
        const direction = d.vec3f(std.sin(across) * level, std.sin(up), -std.cos(across) * level);
        return d.vec4f(painted(direction, across, up), 1);
      })
      .pipe(noise.inject()),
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

  let baked = false;
  return {
    /** Paints the sky before the first frame. */
    bake(encoder: Parameters<typeof baking.record>[0]) {
      if (!baked) baking.record(encoder);
      baked = true;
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

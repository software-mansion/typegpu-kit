// The playhead: a small storm cloud, marched through its own noise, and the rain under it

import { cameras, passes, pipelines } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Block } from './block.ts';
import type { Light } from './light.ts';

export const Storm = d.struct({
  /** Its middle, and how grown it is, 0 to 1. */
  at: d.vec3f,
  grown: d.f32,
  /** How hard it rains, 0 to 1, and a flash of lightning inside. */
  rain: d.f32,
  flash: d.f32,
  time: d.f32,
  /** How much it leans back as it hurries. */
  lean: d.f32,
});

const DROPS = 900;
const STEPS = 30;
/** The cloud's size, in units of its own. */
const SCALE = 1.3;
/** Half the size of the box the cloud is marched in. */
const BOX = d.vec3f(1.02, 0.62, 0.62);

export function createCloud(root: TgpuRoot, options: { light: Light; block: Block }) {
  const { light, block } = options;
  const storm = root.createUniform(Storm);
  const cache = perlin3d.staticCache({ root, size: d.vec3u(24, 24, 24) });

  const puff = (q: d.v3f, at: d.v3f, radius: number) => {
    'use gpu';
    return std.length(q - at) - radius;
  };

  const smin = (a: number, b: number) => {
    'use gpu';
    const h = std.saturate(0.5 + (b - a) * 3.6);
    return std.mix(b, a, h) - (h * (1 - h)) / 7.2;
  };

  /** A flat-bottomed heap of puffs, dense from 0 to 1. */
  const densityAt = (p: d.v3f) => {
    'use gpu';
    const q = d.vec3f(p.x + storm.$.lean * p.y, p.y, p.z);
    let shape = puff(q, d.vec3f(0, 0.1, 0), 0.36);
    shape = smin(shape, puff(q, d.vec3f(-0.42, -0.04, 0.05), 0.25));
    shape = smin(shape, puff(q, d.vec3f(0.42, -0.02, -0.03), 0.27));
    shape = smin(shape, puff(q, d.vec3f(0.18, 0.2, 0.08), 0.24));
    shape = smin(shape, puff(q, d.vec3f(-0.2, 0.16, -0.05), 0.22));
    shape = smin(shape, puff(q, d.vec3f(0.7, -0.12, 0), 0.15));
    shape = smin(shape, puff(q, d.vec3f(-0.68, -0.13, 0.02), 0.14));
    const drift = d.vec3f(0, storm.$.time * -0.12, storm.$.time * 0.05);
    const billow =
      std.abs(perlin3d.sample(q * 4.2 + drift + 6)) * 0.17 +
      std.abs(perlin3d.sample(q * 9.5 + drift * 1.7 + 9)) * 0.075;
    // The belly is level
    const belly = std.max(shape, -(q.y + 0.24)) + 0.06;
    return std.saturate(-(belly - billow) * 9);
  };

  const Body = d.struct({ position: d.vec4f, world: d.vec3f });
  const body = passes.drawing({
    label: 'cloud',
    draw: (pass) => pass.draw(6),
    Vertex: Body,
    at: (index) => {
      'use gpu';
      const corner = d.vec2f(d.f32(index % 2), d.f32(std.intdiv(index + 1, 3) % 2)) * 2 - 1;
      const eye = cameras.current.$;
      const world =
        storm.$.at +
        (eye.right * (corner.x * 1.25) + eye.up * (corner.y * 0.85)) * (storm.$.grown * SCALE);
      return Body({ position: cameras.toClip(world), world });
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const eye = cameras.current.$.position;
      const size = std.max(storm.$.grown, 0.001) * SCALE;
      const origin = (eye - storm.$.at) / size;
      const way = std.normalize(world - eye);
      const inverse = 1 / way;
      const a = (BOX * -1 - origin) * inverse;
      const b = (BOX - origin) * inverse;
      const low = std.min(a, b);
      const high = std.max(a, b);
      const enter = std.max(low.x, std.max(low.y, low.z));
      const leave = std.min(high.x, std.min(high.y, high.z));
      if (enter >= leave || storm.$.grown < 0.01) {
        return d.vec4f();
      }
      const step = (leave - enter) / STEPS;
      let through = d.f32(1);
      let color = d.vec3f();
      const sun = light.sun.$.direction;
      for (let i = d.u32(0); i < STEPS; i++) {
        const p = origin + way * (enter + (d.f32(i) + 0.5) * step);
        const density = densityAt(p);
        if (density > 0.01 && through > 0.02) {
          const thick = densityAt(p + sun * 0.09) * 0.6 + densityAt(p + sun * 0.24);
          const lit = std.exp(-thick * 1.7);
          const above = std.smoothstep(-0.3, 0.35, p.y);
          const dark = std.mix(d.vec3f(0.13, 0.13, 0.21), light.sun.$.sky * 0.85 + 0.12, above);
          let here = light.sun.$.color * (lit * 0.55) + dark;
          here +=
            d.vec3f(1.6, 1.75, 2.4) *
            (storm.$.flash * std.exp(-std.length(p + d.vec3f(0.1, 0.12, 0)) * 4) * 3);
          const kept = std.exp(-density * step * 17);
          color += here * (through * (1 - kept));
          through *= kept;
        }
      }
      return d.vec4f(color, 1 - through);
    },
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less' },
  });

  const Drop = d.struct({ position: d.vec4f, across: d.f32, along: d.f32, alpha: d.f32 });
  const rain = passes.drawing({
    label: 'rain',
    draw: (pass) => pass.draw(6, DROPS),
    Vertex: Drop,
    at: (index, instance) => {
      'use gpu';
      const corner = d.vec2f(d.f32(index % 2), d.f32(std.intdiv(index + 1, 3) % 2)) * 2 - 1;
      const n = d.f32(instance);
      const seed = std.fract(d.vec4f(n * 0.754877, n * 0.56984, n * 0.362437 + 0.2, n * 0.618034));
      const angle = seed.x * 2 * Math.PI;
      const out = std.sqrt(seed.y);
      const fall = std.fract(storm.$.time * (1.5 + seed.z * 0.5) + seed.w);
      const x = storm.$.at.x + std.cos(angle) * out * 0.8 - storm.$.lean * fall * 0.7;
      const z = storm.$.at.z + std.sin(angle) * out * 0.42;
      const y = storm.$.at.y - 0.16 - fall * 3.1;
      const eye = cameras.current.$;
      const long = 0.085 + 0.07 * seed.z;
      const way = std.normalize(d.vec3f(storm.$.lean * 0.25, 1, 0));
      const world = d.vec3f(x, y, z) + way * (corner.y * long) + eye.right * (corner.x * 0.0065);
      const falls = std.step(seed.z * 0.98, storm.$.rain) * storm.$.grown;
      const ground = block.landAt(d.vec2f(x, z)).x;
      const above = std.step(ground, y);
      return Drop({
        position: cameras.toClip(world),
        across: corner.x,
        along: corner.y,
        alpha: falls * above * std.smoothstep(0, 0.06, fall),
      });
    },
    pixelOf: ({ across, along, alpha }) => {
      'use gpu';
      const a = (1 - across * across) * std.smoothstep(-1, 0.2, along * -1) * alpha * 0.55;
      const color = light.sun.$.sky * 0.9 + light.sun.$.color * 0.22;
      return d.vec4f(color * a, a * 0.8);
    },
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less' },
  });

  return {
    storm,
    body: body.pipe(cache.inject()),
    rain,
  };
}

export type Cloud = ReturnType<typeof createCloud>;

import { cameras, passes, pipelines, type Taa } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { hex, SUN } from './relief.ts';

/** Heights between which steam shows, and the samples of a ray between them. */
const LOW = 0.12;
const HIGH = 1.7;
const SAMPLES = 6;
const COLOR = hex(0xfff1dd);

/** How thick the steam is, from 0, and the time. */
const Air = d.struct({ thick: d.f32, time: d.f32 });

/** Steam in thin wisps over the wet bed. Add it after everything it rises in front of. */
export function createSteam(root: TgpuRoot, aa: Taa) {
  const air = root.createUniform(Air, { thick: 0, time: 0 });

  /** Thickness of the steam at a point: ridges of noise, drawn out upwards as they rise. */
  const wispAt = (point: d.v3f) => {
    'use gpu';
    const out = std.length(point.xz - d.vec2f(point.y * 0.12, 0)) / (0.8 + point.y * 0.12);
    if (out > 1) return d.f32(0);
    const time = air.$.time;
    const rise = point.y - time * 0.42;
    const bend = perlin3d.sample(d.vec3f(point.x * 1.3, rise * 0.9, point.z * 1.3 + time * 0.08));
    const at = d.vec3f(point.x * 2.3 + bend * 1.5, rise * 1.15 + 7, point.z * 2.3 - bend * 1.2);
    const ridge = 1 - std.saturate(std.abs(perlin3d.sample(at)) * 2.6);
    const fade = std.smoothstep(LOW, 0.45, point.y) * std.smoothstep(HIGH, 0.6, point.y);
    return ridge * ridge * fade * std.smoothstep(1, 0.25, out);
  };

  const drawing = passes.drawing({
    ...passes.fullScreen,
    label: 'steam',
    blend: pipelines.blend.over,
    pixelOf: (corner) => {
      'use gpu';
      if (air.$.thick <= 0) return d.vec4f();
      const uv = aa.unjitter(corner.uv);
      const ray = cameras.rayOf(cameras.current.$, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
      const near = (HIGH - ray.origin.y) / ray.direction.y;
      const far = (LOW - ray.origin.y) / ray.direction.y;
      let thick = d.f32(0);
      for (let i = 0; i < SAMPLES; i++) {
        const along = std.mix(near, far, (d.f32(i) + 0.5) / SAMPLES);
        thick += wispAt(ray.origin + ray.direction * along);
      }
      // Steam is brightest against the sun
      const ahead = std.saturate(std.dot(ray.direction, SUN) * 0.5 + 0.75);
      const alpha = 1 - std.exp((-thick / SAMPLES) * air.$.thick);
      return d.vec4f(COLOR * (0.75 + ahead * 0.5) * alpha, alpha);
    },
  });

  return { drawing, air };
}

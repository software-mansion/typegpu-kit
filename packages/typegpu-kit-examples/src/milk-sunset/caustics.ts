// Light the drink throws on the counter: a sheet of the torch's rays, bent by the glass, coloured by
// the milk each crossed and as bright as the sheet is folded there

import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Frame } from '@typegpu/kit';
import { BASE, INNER, OUTER, RIM, SEA, TOP, type Noise, type World } from './glass.ts';
import { seen, through } from './light.ts';
import type { Milk } from './milk.ts';

const SIZE = 1024;
/** The counter the map covers, from the glass's axis to each side. */
const REACH = 4.6;
/** Rays across the sheet: round the glass and up it. */
const ACROSS = 72;
const UP = 64;
/** The drink's refractive index, eased so that the light spreads over the counter in view. */
const INDEX = 1.24;
const BRIGHT = 7;
/** The least stretch, which keeps the brightest folds finite. */
const FOLD = 0.35;
/** Angle round the glass the sheet covers, in radians, and samples of the milk on a ray's way. */
const SPREAD = 2.3;
const SAMPLES = 10;
/** How far above the lens the torch's reflector seems to stand, which throws its light down. */
const REFLECTOR = 1.5;

const Ray = d.struct({
  /** Where it enters and leaves the glass. */
  p: d.vec3f,
  q: d.vec3f,
  /** Where it lands on the counter: x and z. */
  land: d.vec2f,
  light: d.f32,
});

export function createCaustics(
  root: TgpuRoot,
  options: {
    readonly world: TgpuUniform<typeof World>;
    readonly milk: Milk;
    readonly noise: Noise;
  },
) {
  const { world, milk, noise } = options;
  const map = root
    .createTexture({ size: [SIZE, SIZE], format: 'rgba16float' })
    .$usage('render', 'sampled')
    .$name('milk caustics');
  const read = map.createView(d.texture2d(d.f32));
  const target = map.createView('render');
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** A ray of the torch through a point of the sheet: into the glass, out of it and on its way. */
  const bend = (sheet: d.v2f) => {
    'use gpu';
    const torch = world.$.torch;
    const turn = std.atan2(torch.x, torch.z) + (sheet.x - 0.5) * SPREAD;
    // Hand-blown walls are never quite even
    const uneven = noise.at(d.vec3f(turn * 0.32, sheet.y * 0.5, 0.6)).xy - 0.5;
    const n = std.normalize(
      d.vec3f(std.sin(turn), 0, std.cos(turn)) + d.vec3f(uneven.x, uneven.y, -uneven.x) * 0.05,
    );
    const p = d.vec3f(std.sin(turn) * OUTER, 0.03 + sheet.y * (RIM - 0.05), std.cos(turn) * OUTER);
    const dir = std.normalize(p - torch - d.vec3f(0, REFLECTOR, 0));
    const inner = std.refract(dir, n, 1 / INDEX);
    const across = std.max(std.dot(inner.xz, inner.xz), 1e-4);
    const chord = std.max(-2 * std.dot(p.xz, inner.xz), 0) / across;
    const q = p + inner * chord;
    const out = std.refract(inner, std.normalize(d.vec3f(-q.x, 0, -q.z)), INDEX);
    const reach = std.max(q.y, 0) / std.max(-out.y, 0.02);
    return Ray({
      p,
      q,
      land: q.xz + out.xz * reach,
      light: std.saturate(-std.dot(dir, n)) * std.step(0.02, -out.y),
    });
  };

  const pipeline = root.createRenderPipeline({
    vertex: tgpu.vertexFn({
      in: { vertex: d.builtin.vertexIndex, row: d.builtin.instanceIndex },
      out: { position: d.builtin.position, stretch: d.f32, color: d.vec3f },
    })(({ vertex, row }) => {
      'use gpu';
      // Each row of the sheet is a strip that zigzags between its two edges
      const sheet = d.vec2f(d.f32(vertex >>> 1) / ACROSS, d.f32(row + (vertex & 1)) / UP);
      const ray = bend(sheet);

      // How much counter a bit of the sheet covers there, 0 where it folds over
      const e = 0.004;
      const dx = (bend(sheet + d.vec2f(e, 0)).land - bend(sheet - d.vec2f(e, 0)).land) / (2 * e);
      const dy = (bend(sheet + d.vec2f(0, e)).land - bend(sheet - d.vec2f(0, e)).land) / (2 * e);
      const stretch = dx.x * dy.y - dx.y * dy.x;

      // How much of the way across lies in the liqueur, and the milk on the rest
      const chord = std.length(ray.q - ray.p);
      const ends = std.clamp(d.vec2f(ray.p.y, ray.q.y), d.vec2f(BASE), d.vec2f(SEA));
      const inky = (chord * std.abs(ends.x - ends.y)) / std.max(std.abs(ray.p.y - ray.q.y), 1e-3);
      let depth = d.f32(0);
      for (let i = 0; i < SAMPLES; i++) {
        const at = std.mix(ray.p, ray.q, (d.f32(i) + 0.5) / SAMPLES);
        if (at.y > SEA && at.y < TOP && std.length(at.xz) < INNER) {
          depth += (milk.at(at) * chord) / SAMPLES;
        }
      }
      const left = seen(through(depth, world.$.fat, world.$.violet * chord, inky * 0.7));
      return {
        position: d.vec4f(ray.land.x / REACH, -ray.land.y / REACH, 0, 1),
        stretch,
        color: std.max(left, d.vec3f()) * ray.light,
      };
    }),
    fragment: tgpu.fragmentFn({ in: { stretch: d.f32, color: d.vec3f }, out: d.vec4f })(
      ({ stretch, color }) => {
        'use gpu';
        return d.vec4f(color * (BRIGHT / (std.abs(stretch) + FOLD)), 1);
      },
    ),
    primitive: { topology: 'triangle-strip' },
    targets: {
      format: 'rgba16float',
      blend: {
        color: { srcFactor: 'one', dstFactor: 'one' },
        alpha: { srcFactor: 'one', dstFactor: 'one' },
      },
    },
  });

  const pipelines = milk.groups.map((group) => pipeline.with(group));

  return {
    /** Light the glass casts at x and z on the counter. */
    at: (p: d.v2f) => {
      'use gpu';
      const uv = d.vec2f(p.x, p.y) / (2 * REACH) + 0.5;
      const edge = std.smoothstep(1, 0.7, std.length(p) / REACH);
      // The lens is wide, so the light softens with distance
      const soft = 0.004 + 0.008 * std.saturate(std.length(p) - 1);
      let sum = std.textureSampleLevel(read.$, smooth.$, uv, 0).xyz * 2;
      for (const k of tgpu.unroll(std.range(8))) {
        const turn = d.f32(k) * 2.39996;
        const off = d.vec2f(std.cos(turn), std.sin(turn)) * (std.sqrt(d.f32(k) + 1) * soft);
        sum += std.textureSampleLevel(read.$, smooth.$, uv + off, 0).xyz;
      }
      return std.min(sum * 0.1, d.vec3f(2.5)) * edge;
    },
    record(frame: Frame) {
      const pass = frame.encoder.beginRenderPass({
        colorAttachments: {
          view: target,
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          storeOp: 'store',
        },
      });
      pipelines[milk.current]!.with(pass).draw(2 * (ACROSS + 1), UP);
      pass.end();
    },
  };
}
export type Caustics = ReturnType<typeof createCaustics>;

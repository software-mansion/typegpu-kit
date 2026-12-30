// Light the drink throws on the counter: a sheet of the torch's rays, bent by the glass, coloured by
// the milk each crossed and as bright as the sheet is folded there

import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Frame } from '@typegpu/kit';
import { BASE, INNER, OUTER, RIM, SEA, TOP, type Noise, type World } from './glass.ts';
import { seen, through } from './light.ts';
import type { Milk } from './milk.ts';

const SIZE = 640;
/** The counter the map covers, from the glass's axis to each side. */
const REACH = 4.6;
/** Rays across the sheet: round the glass and up it. */
const ACROSS = 170;
const UP = 130;
/** The drink's refractive index, eased so that the light spreads over the counter in view. */
const INDEX = 1.24;
const BRIGHT = 2;
/** How far above the lens the torch's reflector seems to stand, which throws its light down. */
const REFLECTOR = 1.5;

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

  const pipeline = root.createRenderPipeline({
    vertex: tgpu.vertexFn({
      in: { vertex: d.builtin.vertexIndex, quad: d.builtin.instanceIndex },
      out: {
        position: d.builtin.position,
        /** Where the ray left on the sheet, whose stretch gives its brightness. */
        sheet: d.vec2f,
        color: d.vec3f,
      },
    })(({ vertex, quad }) => {
      'use gpu';
      const corner = d.vec2u(
        d.u32(vertex === 1 || vertex === 2 || vertex === 4),
        d.u32(vertex === 2 || vertex === 4 || vertex === 5),
      );
      const cell = d.vec2u(quad % ACROSS, std.intdiv(quad, ACROSS)) + corner;
      const sheet = d.vec2f(d.f32(cell.x) / ACROSS, d.f32(cell.y) / UP);

      const torch = world.$.torch;
      const front = std.atan2(torch.x, torch.z);
      const turn = front + (sheet.x - 0.5) * 2.3;
      // Hand-blown walls are never quite even
      const uneven = noise.at(d.vec3f(turn * 0.32, sheet.y * 0.5, 0.6)).xy - 0.5;
      const n = std.normalize(
        d.vec3f(std.sin(turn), 0, std.cos(turn)) + d.vec3f(uneven.x, uneven.y, -uneven.x) * 0.05,
      );
      const p = d.vec3f(std.sin(turn) * OUTER, 0.03 + sheet.y * (RIM - 0.05), std.cos(turn) * OUTER);
      const dir = std.normalize(p - torch - d.vec3f(0, REFLECTOR, 0));
      const inner = std.refract(dir, n, 1 / INDEX);
      const chord = std.max(-2 * std.dot(p.xz, inner.xz), 0) / std.max(std.dot(inner.xz, inner.xz), 1e-4);
      const q = p + inner * chord;
      const leaving = d.vec3f(-q.x, 0, -q.z);
      const out = std.refract(inner, std.normalize(leaving), INDEX);

      let depth = d.f32(0);
      let inky = d.f32(0);
      for (let i = 0; i < 10; i++) {
        const at = p + inner * (((d.f32(i) + 0.5) / 10) * chord);
        if (at.y < SEA) {
          inky += (chord / 10) * std.step(BASE, at.y);
        } else if (at.y < TOP && std.length(at.xz) < INNER) {
          depth += (milk.at(at) * chord) / 10;
        }
      }
      const left = seen(through(depth, world.$.fat, world.$.violet * chord, inky * 0.7));
      const reach = std.max(q.y, 0) / std.max(-out.y, 0.02);
      const land = q + out * reach;
      const open = std.step(0.02, -out.y) * std.step(0.1, std.dot(out, out));
      const slant = std.saturate(-std.dot(dir, n));
      return {
        position: d.vec4f(land.x / REACH, -land.z / REACH, 0, std.select(d.f32(-1), d.f32(1), open > 0)),
        sheet,
        color: std.max(left, d.vec3f()) * (slant * open),
      };
    }),
    fragment: tgpu.fragmentFn({ in: { sheet: d.vec2f, color: d.vec3f }, out: d.vec4f })(({ sheet, color }) => {
      'use gpu';
      const dx = std.dpdx(sheet);
      const dy = std.dpdy(sheet);
      const folded = std.abs(dx.x * dy.y - dx.y * dy.x) * (SIZE * SIZE);
      return d.vec4f(color * std.min(folded * BRIGHT, 24), 1);
    }),
    targets: {
      format: 'rgba16float',
      blend: {
        color: { srcFactor: 'one', dstFactor: 'one' },
        alpha: { srcFactor: 'one', dstFactor: 'one' },
      },
    },
  });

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
      return sum * (0.1 * edge);
    },
    record(frame: Frame) {
      const pass = frame.encoder.beginRenderPass({
        colorAttachments: { view: target, clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' },
      });
      pipeline.with(milk.group).with(pass).draw(6, ACROSS * UP);
      pass.end();
    },
  };
}
export type Caustics = ReturnType<typeof createCaustics>;

// The finger of the story: a ring over everything, as screen recordings show touches

import { cameras, passes, pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Vec3 } from './layout.ts';

const Puck = d.struct({ at: d.vec3f, shown: d.f32, pressed: d.f32 });
const Vertex = d.struct({ position: d.vec4f, local: d.vec2f });
const RADIUS = 0.36;
const CORNERS = tgpu.const(d.arrayOf(d.vec2f, 4), [
  d.vec2f(-1, -1),
  d.vec2f(1, -1),
  d.vec2f(-1, 1),
  d.vec2f(1, 1),
]);

export function createPuck(root: TgpuRoot) {
  const puck = root.createUniform(Puck);
  const drawing = passes.drawing({
    label: 'finger',
    Vertex,
    draw: (pass) => pass.draw(4),
    primitive: { topology: 'triangle-strip' },
    at: (vertexIndex) => {
      'use gpu';
      const corner = CORNERS.$[vertexIndex];
      const eye = cameras.current.$;
      const size = RADIUS * 1.5 * std.mix(1.25, 0.95, puck.$.pressed);
      const world = puck.$.at + (eye.right * corner.x + eye.up * corner.y) * size;
      return Vertex({ position: cameras.toClip(world), local: corner * 1.5 });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const r = std.length(local);
      const soft = std.fwidth(r);
      const disc = std.saturate((1 - r) / soft + 0.5);
      const ring = disc * std.smoothstep(0.86 - soft, 0.88, r);
      const line = std.saturate(1 - std.abs(r - 1.02) / 0.05) * (1 - disc);
      const shade = std.exp(-((std.max(r - 0.9, 0) * 5) ** 2)) * 0.22 * (1 - disc) + line * 0.45;
      const alpha = std.max(
        disc * std.mix(0.1, 0.05, puck.$.pressed),
        ring * std.mix(0.75, 0.95, puck.$.pressed),
      );
      const all = (alpha + shade) * puck.$.shown;
      return d.vec4f(d.vec3f(1, 0.98, 0.96) * alpha * puck.$.shown, all);
    },
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
  });
  return {
    drawing,
    write(at: Vec3, shown: number, pressed: number) {
      puck.write({ at, shown, pressed });
    },
  };
}

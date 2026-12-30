import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

const Pointer = d.struct({ at: d.vec3f, shown: d.f32, pressed: d.f32, touch: d.f32 });
const Corner = d.struct({ position: d.vec4f, local: d.vec2f });
/** World units along the sprite's sides, for a tip at its upper left. */
const SIZE = 0.24;

/** The outline of an arrow pointer, as corners in units of its height from the tip. */
const ARROW = [
  [0, 0],
  [0, -0.82],
  [0.19, -0.65],
  [0.315, -0.94],
  [0.43, -0.89],
  [0.305, -0.605],
  [0.565, -0.585],
] as const;

/** The pointer that plays the demo while nobody touches it: an arrow, or a fingertip. */
export function createCursor(root: TgpuRoot) {
  const pointer = root.createUniform(Pointer);
  const outline = root.createUniform(
    d.arrayOf(d.vec4f, ARROW.length),
    ARROW.map(([x, y]) => d.vec4f(x, y, 0, 0)),
  );

  const cursor = passes.drawing({
    label: 'cursor',
    draw: (pass) => pass.draw(6),
    Vertex: Corner,
    at: (vertex) => {
      'use gpu';
      const x = std.select(d.f32(-0.25), d.f32(1), vertex === 1 || vertex === 2 || vertex === 4);
      const y = std.select(d.f32(-1.25), d.f32(0.2), vertex === 2 || vertex === 4 || vertex === 5);
      const local = d.vec2f(x, y);
      const size = SIZE * (1 - pointer.$.pressed * 0.14) * std.step(0.01, pointer.$.shown);
      const world = pointer.$.at + d.vec3f(local * size, 0);
      return Corner({ position: cameras.toClip(world), local });
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
    pixelOf: ({ local }) => {
      'use gpu';
      const px = std.fwidth(local.x);
      let least = d.f32(1e3);
      let sign = d.f32(1);
      for (let i = 0; i < ARROW.length; i++) {
        const a = outline.$[i].xy;
        const b = outline.$[(i + 1) % ARROW.length].xy;
        const e = b - a;
        const w = local - a;
        const off = w - e * std.saturate(std.dot(w, e) / std.dot(e, e));
        least = std.min(least, std.dot(off, off));
        const c1 = local.y >= a.y;
        const c2 = local.y < b.y;
        const c3 = e.x * w.y > e.y * w.x;
        if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) sign = -sign;
      }
      if (pointer.$.touch > 0.5) {
        // On a phone, the print of a fingertip
        const round = std.length(local) / (1 - pointer.$.pressed * 0.2);
        const dab = std.saturate((0.19 - round) / px + 0.5);
        const ring = std.saturate((0.24 - round) / px + 0.5);
        const cover = (dab * 0.34 + ring * 0.24) * pointer.$.shown;
        return d.vec4f(d.vec3f(0.96, 0.93, 0.9) * dab * 0.34 * pointer.$.shown, cover);
      }
      const far = std.sqrt(least) * sign;
      const body = std.saturate(0.5 - far / px);
      const edge = std.saturate(0.5 - (far - 0.055) / px);
      const drop = 1 - std.smoothstep(-0.02, 0.2, std.length(local - d.vec2f(0.24, -0.6)) - 0.28);
      const shown = pointer.$.shown;
      const color = d.vec3f(0.9) * edge * (1 - body) + d.vec3f(0.01) * body;
      return d.vec4f(color, std.max(edge, drop * 0.25)) * shown;
    },
  });

  return { pointer, cursor };
}

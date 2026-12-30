import { passes, pipelines } from '@typegpu/kit';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { BoardGpu } from './board.ts';
import { hex, type Sharp } from './home.ts';
import type { Life } from './life.ts';

const WHITE = hex(0xfffefa);
const PUPIL = hex(0x0f1418);
/** Half the distance between the eyes, and the quad round them, in eye radii. */
const APART = 1.02;
const QUAD = d.vec2f(3, 2);
/** How far the giant's eyes sit below its middle, clear of the number on its forehead. */
const LOWER = 0.034;

export const Gaze = d.struct({
  /** Where they look on the board, and how much: 0 looks at the reader. */
  at: d.vec2f,
  pull: d.f32,
  /** 1 with the lids down. */
  blink: d.f32,
});

const Face = d.struct({
  position: d.vec4f,
  local: d.vec2f,
  middle: d.vec2f,
  radius: d.f32,
  open: d.f32,
});

/** Two lacquered eyes that ride the middle of a body and follow the pointer. */
export function createEyes(
  root: TgpuRoot,
  { toClip }: BoardGpu,
  life: Life,
  sharp: TgpuUniform<typeof Sharp>,
) {
  const gaze = root.createUniform(Gaze);
  const { eyes, will } = life;

  const drawing = passes.drawing({
    label: 'eyes',
    Vertex: Face,
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    at: (vertex) => {
      'use gpu';
      const eye = eyes.$;
      // They widen as a finger comes near, and at the wave that reads
      const near =
        std.exp(std.length(gaze.$.at - eye.position) * -9) * gaze.$.pull + will.$.reading;
      const radius = eye.radius * std.smoothstep(0, 0.6, eye.open) * (1 + 0.32 * near);
      const local = (d.vec2f(d.f32(vertex & 1), d.f32(vertex >>> 1)) * 2 - 1) * QUAD;
      const lower = LOWER * std.smoothstep(0.023, 0.04, eye.radius);
      const middle = eye.position + d.vec2f(0, lower);
      const position = toClip(middle + local * radius);
      return Face({ position, local, middle, radius, open: eye.open });
    },
    pixelOf: ({ local, middle, radius, open }) => {
      'use gpu';
      const pixel = 1 / std.max(radius * sharp.$.pixels, 1e-3);
      const side = std.select(d.f32(-1), d.f32(1), local.x > 0);
      const p = local - d.vec2f(side * APART, 0);
      const toward = gaze.$.at - middle;
      const far = std.length(toward);
      const look = (toward / std.max(far, 1e-4)) * std.min(far * 14, 1) * gaze.$.pull;

      const shut = std.max(gaze.$.blink, 1 - std.smoothstep(0.5, 1, open));
      const squash = std.max(1 - shut, 0.1);
      const q = d.vec2f(p.x, p.y / squash);
      const ball = (std.length(q) - 1) * squash;
      const cover = std.saturate(0.5 - ball / pixel);
      // A shadow on the body below, premultiplied
      const drop = std.length(p - d.vec2f(0.12, 0.3)) - 1;
      const shadow = 0.5 * std.smoothstep(0.42, -0.3, drop) * std.saturate(open) * squash;

      const dome = std.sqrt(std.saturate(1 - std.dot(q, q)));
      let color = WHITE * (0.62 + 0.42 * std.saturate(dome * 0.8 - (p.x + p.y * 1.4) * 0.28));
      const iris = q - look * 0.42;
      color = std.mix(color, PUPIL, std.saturate(0.5 - (std.length(iris) - 0.5) / pixel));
      const spark = std.length(iris - d.vec2f(-0.17, -0.2)) - 0.15;
      color = std.mix(color, d.vec3f(1), std.saturate(0.5 - spark / pixel));
      // Shut, they are two dark lines
      color = std.mix(color, PUPIL, std.smoothstep(0.7, 0.95, shut));
      return d.vec4f(color * cover, cover + shadow * (1 - cover));
    },
    draw: (pass) => pass.draw(4),
  });

  return { drawing, gaze };
}

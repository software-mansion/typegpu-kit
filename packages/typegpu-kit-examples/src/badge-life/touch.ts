import { passes, pipelines } from '@typegpu/kit';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { BoardGpu } from './board.ts';
import type { Sharp } from './home.ts';

/** A fingertip's radius, how far a tap's ring spreads, and the width of both edges. */
const TIP = 0.021;
const SPREAD = 0.062;
const EDGE = 0.0021;

const Touch = d.struct({
  /** The fingertip on the board, and 1 in `z` while it drags. */
  finger: d.vec3f,
  /** The last tap, and how far its ring has spread in `z`, from 0 to 1. */
  ring: d.vec3f,
});

const Quad = d.struct({
  position: d.vec4f,
  local: d.vec2f,
  /** The ring's radius, its strength, and how much of its inside is lit. */
  look: d.vec3f,
});

/** Shows where the glass is touched: a tip that drags, and a ring that spreads from a tap. */
export function createTouch(
  root: TgpuRoot,
  { toClip }: BoardGpu,
  sharp: TgpuUniform<typeof Sharp>,
) {
  const touch = root.createUniform(Touch);

  const drawing = passes.drawing({
    label: 'touch',
    Vertex: Quad,
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    at: (vertex, i) => {
      'use gpu';
      let middle = d.vec2f(touch.$.finger.xy);
      let look = d.vec3f(TIP, touch.$.finger.z * 0.85, 0.3);
      if (i === 1) {
        const spread = 1 - (1 - touch.$.ring.z) ** 3;
        middle = d.vec2f(touch.$.ring.xy);
        look = d.vec3f(SPREAD * spread, 1 - touch.$.ring.z, 0.12);
      }
      const corner = d.vec2f(d.f32(vertex & 1), d.f32(vertex >>> 1)) * 2 - 1;
      const local = corner * (look.x + EDGE * 2) * std.step(1e-3, look.y);
      return Quad({ position: toClip(middle + local), local, look });
    },
    pixelOf: ({ local, look }) => {
      'use gpu';
      const off = std.length(local) - look.x;
      const edge = std.saturate((EDGE - std.abs(off)) * sharp.$.pixels + 0.5);
      const light = std.max(edge, look.z * std.step(off, 0)) * look.y;
      return d.vec4f(light);
    },
    draw: (pass) => pass.draw(4, 2),
  });

  return { drawing, write: (value: d.InferInput<typeof Touch>) => touch.write(value) };
}

// The touch: a soft disc where the hand holds the cloth, as a phone's screen recording shows one

import { cameras, passes, pipelines } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';

/** Its radius, in metres. */
const RADIUS = 0.052;

const Spot = d.struct({ position: d.vec4f, at: d.vec2f });

export function createTouch(root: TgpuRoot, cloth: Cloth) {
  const points = cloth.points.buffer.as('readonly');
  const held = cloth.held.buffer.as('readonly');
  /** How much of it shows, from 0 to 1. */
  const seen = root.createUniform(d.f32);
  let shown = 0;

  const drawing = passes.drawing({
    label: 'touch',
    Vertex: Spot,
    at: (vertexIndex) => {
      'use gpu';
      const at = d.vec2f(d.f32(vertexIndex & 1), d.f32((vertexIndex >>> 1) & 1)) * 2 - 1;
      const view = cameras.current.$;
      const middle = points.$[held.$].xyz;
      const size = RADIUS * (1.5 - 0.5 * seen.$) * 1.3;
      const world = middle + (view.right * at.x + view.up * at.y) * size;
      return Spot({ position: cameras.toClip(world), at: at * 1.3 });
    },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    only: 'color',
    depthStencil: { depthCompare: 'always', depthWriteEnabled: false },
    pixelOf: (spot) => {
      'use gpu';
      const far = std.length(spot.at);
      const edge = std.fwidth(far);
      const disc = 1 - std.smoothstep(1 - edge, 1 + edge, far);
      const rim = std.smoothstep(0.8, 0.86, far) * disc;
      const shade = std.smoothstep(1.3, 0.9, far) * (1 - disc) * 0.3;
      const cover = std.mix(0.42, 0.95, rim) * disc;
      return d.vec4f(d.vec3f(1.05) * cover, cover + shade) * seen.$;
    },
    draw: (pass) => pass.draw(4),
  });

  return {
    drawing,
    /** Fades it in while the hand `holds`, with `share` of the way gone this frame. */
    show(holds: boolean, share: number) {
      const next = shown + ((holds ? 1 : 0) - shown) * share;
      if (Math.abs(next - shown) < 1e-4) return;
      shown = next;
      seen.write(shown);
    },
  };
}

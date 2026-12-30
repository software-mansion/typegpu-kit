// The ray of light through the stone in hand, from the sun to its shadow

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Look } from './light.ts';
import type { Vec3 } from './stones.ts';

/** Width of the line, in pixels of a picture 800 high. */
const LINE = 2.6;

const Ends = d.struct({ sun: d.vec3f, on: d.f32, wall: d.vec3f });
const Vertex = d.struct({ position: d.vec4f });

export function createRay(root: TgpuRoot, look: { readonly $: d.Infer<typeof Look> }) {
  const ends = root.createUniform(Ends);

  const drawing = passes.drawing({
    label: 'ray',
    Vertex,
    at: (vertexIndex) => {
      'use gpu';
      const start = cameras.toClip(ends.$.sun);
      const stop = cameras.toClip(ends.$.wall);
      const size = passes.viewport.$.size;
      const way = std.normalize((stop.xy / stop.w - start.xy / start.w) * size + d.vec2f(1e-6, 0));
      const side = (d.f32(vertexIndex & 1) * 2 - 1) * ends.$.on * LINE * (size.y / 800);
      const end = std.select(start, stop, vertexIndex >= 2);
      const off = (d.vec2f(-way.y, way.x) * side) / size;
      return Vertex({ position: d.vec4f(end.xy + off * end.w, end.zw) });
    },
    pixelOf: () => {
      'use gpu';
      return d.vec4f(look.$.accent, 1);
    },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4),
  });

  return {
    drawing,
    /** Draws the ray from `sun` through `stone` to the wall, or nothing without a stone. */
    place(sun: Vec3, stone: Vec3 | undefined) {
      const along = stone ? sun[2] / Math.max(sun[2] - stone[2], 1e-3) : 0;
      const [x, y, z] = stone ?? sun;
      ends.write({
        sun: d.vec3f(...sun),
        on: stone ? 1 : 0,
        wall: d.vec3f(
          sun[0] + (x - sun[0]) * along,
          sun[1] + (y - sun[1]) * along,
          sun[2] + (z - sun[2]) * along,
        ),
      });
    },
  };
}

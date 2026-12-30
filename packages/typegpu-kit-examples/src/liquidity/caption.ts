import { passes, pipelines, text, type Font } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { Card, corner } from './card.ts';
import { cover, LAYER, NIGHT, type StageView } from './stage.ts';

const RIM = d.vec3f(0.5, 0.85, 1);

/**
 * What someone in the lake says, in a pill over `anchor`: a point of the world, and in `w` whether
 * they are there. It stays in sight at the edge of the screen, under the banner and in front of the candles.
 */
export function createCaption(
  root: TgpuRoot,
  stage: StageView,
  font: Font,
  label: string,
  anchor: () => d.v4f,
) {
  const { uniform } = stage;
  /** Half the pill's size, in points, or 0 while there is nothing to say, and its highest place. */
  const plate = root.createUniform(d.vec4f);

  /** Clip position of a point `offset` from the pill's middle, in points. */
  const over = (offset: d.v2f) => {
    'use gpu';
    const spot = anchor();
    if (spot.w <= 0 || plate.$.x <= 0) {
      return d.vec4f(2, 2, 0, 1);
    }
    const size = passes.viewport.$.size;
    const pixelRatio = passes.viewport.$.pixelRatio;
    const clip = text.pinned(spot.xyz, d.vec2f());
    const middle = clip.xy / clip.w;
    const reach = 1 - ((plate.$.x + 8) * 2 * pixelRatio) / size.x;
    const x = std.clamp(middle.x, -reach, reach);
    const ceiling = 1 - ((plate.$.z + plate.$.y) * 2 * pixelRatio) / size.y;
    const y = std.min(middle.y, ceiling);
    return d.vec4f(d.vec2f(x, y) + (offset * 2 * pixelRatio) / size, 0, 1);
  };
  const pill = passes.drawing({
    label: `${label} pill`,
    Vertex: Card,
    blend: pipelines.blend.over,
    depthStencil: LAYER,
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex) * (plate.$.xy + 2);
      return Card({ position: over(local), local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const box = sdRoundedBox2d(local, plate.$.xy, plate.$.y);
      const alpha = cover(box, 1 / uniform.$.pixelRatio);
      const edge = cover(std.abs(box + 1) - 1, 1 / uniform.$.pixelRatio);
      return d.vec4f(std.mix(NIGHT, RIM, edge * 0.5), 1) * alpha * 0.94;
    },
  });
  const words = text.create(root, font, {
    capacity: 1,
    length: 20,
    label: `${label} words`,
    place: (_position, offset) => {
      'use gpu';
      return over(offset);
    },
  });
  let line = '';
  let em = 0;

  return {
    drawings: [pill, words.drawing] as const,
    /** Says `next`, or nothing. */
    say(next: string) {
      const { header, unit, tall } = stage.layout;
      const size = (tall ? 24 : 30) * unit;
      if (next === line && size === em) return;
      line = next;
      em = size;
      if (!line) {
        plate.write(d.vec4f());
        return;
      }
      const { width } = words.write(0, line, { em, baseline: 'middle' });
      // Under the banner
      const top = header + (tall ? 92 : 66) * unit;
      plate.write(d.vec4f(width / 2 + em * 0.62, em * 0.78, top, 0));
    },
  };
}

import { passes, pipelines } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { Card, corner, toScreen } from './card.ts';
import type { Play } from './play.ts';
import { cover, LAYER, type StageView } from './stage.ts';

/** The arrow of the show's own hand, which a touch takes over from. */
export function createPointer(root: TgpuRoot, stage: StageView) {
  const { uniform } = stage;
  /** Place in points, how far pressed, and how plainly it shows. */
  const hand = root.createUniform(d.vec4f);
  const drawing = passes.drawing({
    label: 'pointer',
    Vertex: Card,
    blend: pipelines.blend.over,
    depthStencil: LAYER,
    draw: (pass) => pass.draw(6),
    at: (vertex) => {
      'use gpu';
      const local = corner(vertex) * 26;
      const big = 1.25 * uniform.$.unit * (1 - 0.12 * hand.$.z);
      return Card({ position: toScreen(uniform.$.size, hand.$.xy + local * big), local });
    },
    pixelOf: ({ local }) => {
      'use gpu';
      const p = local;
      // The head's two sides, and the stem
      const head = std.max(
        -p.x,
        std.max((p.x - p.y) * Math.SQRT1_2, (p.y + p.x * 0.42 - 17.2) * 0.92),
      );
      const q = d.vec2f(p.x * 0.92 - p.y * 0.39, p.x * 0.39 + p.y * 0.92);
      const stem = std.max(std.abs(q.x + 0.4) - 2, std.max(q.y - 21, 8 - q.y));
      const arrow = std.min(head, stem);
      const thin = 1 / uniform.$.pixelRatio;
      const inner = cover(arrow, thin);
      const outer = cover(arrow - 1.6, thin);
      const shade = std.saturate(1 - (arrow - 1) / 6) * 0.3;
      const alpha = std.max(outer, shade) * hand.$.w;
      return d.vec4f(d.vec3f(inner) * alpha, alpha);
    },
  });

  return {
    drawing,
    update({ cursor }: Play) {
      const { width, height } = stage.layout;
      hand.write(d.vec4f(cursor.x * width, cursor.y * height, cursor.down, cursor.shown));
    },
  };
}

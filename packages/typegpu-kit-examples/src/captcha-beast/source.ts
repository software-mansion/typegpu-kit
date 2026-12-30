// The picture the characters are matched to: a few texels for each cell, holding ink, not colour

import { passes, targets, type SizeSource } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Cat } from './cat.ts';
import { robotInk } from './robot.ts';
import type { Stage } from './stage.ts';
import { streetInk } from './street.ts';

const Inks = d.struct({
  /** Ink of the street, light on the cat, its eyes, and where the cat covers what is behind. */
  color: d.vec4f,
  /** How far the cat stands out in front of the bars, for its shadow, and its nose. */
  front: d.vec2f,
});

export function createSource(root: TgpuRoot, stage: Stage, cat: Cat, size: SizeSource) {
  const { board, state } = stage;
  const target = targets.create(root, size, {
    inks: { format: 'rgba8unorm', sampled: true },
    front: { format: 'rg8unorm', sampled: true },
  });
  const pass = passes.create(root, {
    label: 'source',
    color: target.inks,
    outputs: {
      front: {
        target: target.front,
        write: (_color: d.v4f, _vertex: unknown, pixel: d.Infer<typeof Inks>) => {
          'use gpu';
          return d.vec4f(pixel.front, 0, 1);
        },
      },
    },
  });
  pass.add(
    passes.drawing({
      ...passes.fullScreen,
      label: 'source',
      pixelOf: ({ uv }) => {
        'use gpu';
        const span = d.vec2f(board.$.cells) * board.$.cell;
        const p = stage.onBoard(board.$.origin + uv * span);
        const eye = state.$.eye;
        const way = std.normalize(d.vec3f(p, 0) - eye);
        const spot = stage.spotAt(p);
        const through = spot.window < 0 && spot.shut < 0;

        let mark = cat.meet(eye, way, p);
        // Only the bars hide the cat. Shutters come down behind it, so that it never looks cut
        const hidden = spot.grid < 0 && spot.window >= 0 && mark.z < 0;
        const shown = std.select(mark.covered, 0, hidden);
        let street = d.f32(0);
        if (through && shown === 0) {
          const robot = state.$.robot;
          let you = d.vec2f();
          if (robot > 0) {
            you = robotInk(eye, way, robot);
          }
          street = you.x;
          if (you.y === 0 && robot < 0.99) {
            street = streetInk(eye, way) * (1 - robot);
          }
        }
        return Inks({
          color: d.vec4f(street, mark.light * shown, mark.eye * shown, shown),
          front: d.vec2f(std.saturate(mark.z * 2), mark.nose) * shown,
        });
      },
    }),
  );

  return { inks: target.inks, front: target.front, pass };
}
export type Source = ReturnType<typeof createSource>;

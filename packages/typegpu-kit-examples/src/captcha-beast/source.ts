// The picture the characters are matched to: a few texels for each cell, holding ink, not colour

import { passes, targets, type SizeSource } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Cat } from './cat.ts';
import type { Stage } from './stage.ts';
import { streetInk } from './street.ts';

const Inks = d.struct({
  /** Ink of the street and the cat, the cat's eyes, and where the cat covers what is behind. */
  color: d.vec4f,
  /** How far the cat stands out in front of the bars, for its shadow. */
  front: d.f32,
});

export function createSource(root: TgpuRoot, stage: Stage, cat: Cat, size: SizeSource) {
  const { board, state } = stage;
  const target = targets.create(root, size, {
    inks: { format: 'rgba8unorm', sampled: true },
    front: { format: 'r8unorm', sampled: true },
  });
  const pass = passes.create(root, {
    label: 'source',
    color: target.inks,
    outputs: {
      front: {
        target: target.front,
        write: (_color: d.v4f, _vertex: unknown, pixel: d.Infer<typeof Inks>) => {
          'use gpu';
          return d.vec4f(pixel.front, 0, 0, 1);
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
        // The bars and shutters hide what is behind them, and only that
        const hidden = spot.grid < 0 && !through && mark.z < 0;
        const shown = std.select(mark.covered, 0, hidden);
        let street = d.f32(0);
        if (through && shown === 0) {
          street = streetInk(eye, way);
        }
        return Inks({
          color: d.vec4f(street, mark.ink * shown, mark.eye * shown, shown),
          front: std.saturate(mark.z * 2) * shown,
        });
      },
    }),
  );

  return { inks: target.inks, front: target.front, pass };
}
export type Source = ReturnType<typeof createSource>;

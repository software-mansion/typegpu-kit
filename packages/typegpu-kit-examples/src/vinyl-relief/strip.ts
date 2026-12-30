// The groove that plays, printed under the title as a skyline: a bar for each eighth, as tall as
// the road is there, and the needle's place in red

import { cameras, passes, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { createLand } from './land.ts';
import { EIGHTHS, TURN_SECONDS, TURNS } from './score.ts';
import { INK, PAPER, RED, THICKNESS, type createStage } from './stage.ts';

/** Share of its place a bar fills, and the height of a rest. */
const BAR = { wide: 0.62, least: 0.045 };
const Y = -THICKNESS + 0.001;

const Place = d.struct({
  /** The strip's lower left corner on the desk, x and z. */
  corner: d.vec2f,
  width: d.f32,
  tall: d.f32,
});

export function createStrip(
  root: TgpuRoot,
  stage: ReturnType<typeof createStage>,
  land: ReturnType<typeof createLand>,
  font: Font,
) {
  const { now } = stage;
  const place = root.createUniform(Place);

  const Vertex = d.struct({ position: d.vec4f, shade: d.vec2f });
  const bars = passes.drawing({
    label: 'strip',
    Vertex,
    interpolate: { shade: 'flat' },
    at: (vertexIndex, bar) => {
      'use gpu';
      const corner = d.vec2f(
        d.f32((d.u32(0x32) >>> vertexIndex) & 1),
        d.f32((d.u32(0x2c) >>> vertexIndex) & 1),
      );
      const groove = std.floor(now.$.played);
      const height = land.tune.$[d.u32(groove) * EIGHTHS + bar]!.x;
      const since = std.fract(now.$.played) * EIGHTHS - d.f32(bar);
      // The bar under the needle jumps
      const near = std.saturate(1 - Math.abs(since - 0.5));
      const up = std.max(height * (1 + 0.12 * near), BAR.least) * place.$.tall;
      const x = ((d.f32(bar) + corner.x * BAR.wide) / EIGHTHS) * place.$.width;
      const at = place.$.corner + d.vec2f(x, -corner.y * up);
      const playing = std.step(0, since) * std.step(since, 1);
      return Vertex({
        position: cameras.toClip(d.vec3f(at.x, Y, at.y)),
        shade: d.vec2f(playing, now.$.country),
      });
    },
    pixelOf: ({ shade }) => {
      'use gpu';
      const bar = std.mix(INK, RED, shade.x);
      return d.vec4f(std.mix(bar, PAPER, std.smoothstep(0.2, 0.45, shade.y)), 1);
    },
    draw: (pass) => pass.draw(6, EIGHTHS),
  });

  const small = text.create(root, font, {
    capacity: 2,
    length: 16,
    place: text.ground,
    shade: stage.printed,
  });
  let shown = '';
  let em = 0;

  return {
    drawings: [bars, small.drawing],

    /** Lays the strip out from `left`, on a line at `bottom`. */
    set(left: number, bottom: number, width: number, tall: number) {
      place.write({ corner: d.vec2f(left, bottom), width, tall });
      em = width * 0.045;
      const color = d.vec4f(INK, 1);
      small.labels.patch({
        0: { position: [left, Y, bottom + em * 0.6], color },
        1: {
          position: [left + width * (1 - (1 - BAR.wide) / EIGHTHS), Y, bottom + em * 0.6],
          color,
        },
      });
      shown = '';
    },

    /** Shows the groove and the time `played` turns into the side. */
    show(played: number) {
      const seconds = Math.floor(played * TURN_SECONDS);
      const time = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
      if (time === shown) return;
      shown = time;
      const groove = Math.floor(played) + 1;
      small.write(0, `Groove ${groove} of ${TURNS}`, { em, align: 'left', baseline: 'cap' });
      small.write(1, time, { em, align: 'right', baseline: 'cap' });
    },
  };
}

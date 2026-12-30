// The page under the characters: paper, the white bars with their squares, shutters and the button

import { passes } from '@typegpu/kit';
import { sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { BLUE, INK, PAPER, SQUARE, WHITE } from './colors.ts';
import type { Source } from './source.ts';
import type { Stage } from './stage.ts';

/** Where the cat's shadow falls, in board units for each unit it stands out. */
const CAST = d.vec2f(0.17, -0.2);
const SOFT = 0.035;
/** How dark the page is under the cat's characters. */
const FUR = 0.55;
const RING = Array.from({ length: 8 }, (_, i) => {
  const angle = ((i + 0.5) / 8) * Math.PI * 2;
  return d.vec2f(Math.cos(angle), Math.sin(angle)) as d.v2f;
});

export function createPage(root: TgpuRoot, stage: Stage, source: Source) {
  const { board, state } = stage;
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** How dark the cat's shadow is at a point of the board. */
  const shadowAt = (p: d.v2f) => {
    'use gpu';
    const span = d.vec2f(board.$.cells) * board.$.cell;
    let sum = d.f32(0);
    for (const way of tgpu.unroll(RING)) {
      for (const far of tgpu.unroll([0.45, 1])) {
        const from = p - CAST * 0.5 * far + way * SOFT * far;
        const pixel = from * d.vec2f(1, -1) * board.$.pitch + board.$.centre;
        const height = std.textureSampleLevel(
          source.front.$,
          sampler.$,
          (pixel - board.$.origin) / span,
          0,
        ).x;
        sum += std.smoothstep(0.0, 0.35, height) / 16;
      }
    }
    return sum;
  };

  const furAt = (p: d.v2f) => {
    'use gpu';
    const pixel = p * d.vec2f(1, -1) * board.$.pitch + board.$.centre;
    const uv = (pixel - board.$.origin) / (d.vec2f(board.$.cells) * board.$.cell);
    const inks = std.textureSampleLevel(source.inks.$, sampler.$, uv, 0);
    return std.smoothstep(0.35, 0.65, inks.w) * std.smoothstep(0.2, 0.6, inks.y);
  };

  return passes.drawing({
    ...passes.fullScreen,
    label: 'page',
    pixelOf: ({ uv }) => {
      'use gpu';
      const p = stage.onBoard(uv * board.$.size);
      const soft = 1 / board.$.pitch;
      const spot = stage.spotAt(p);
      let color = d.vec3f(PAPER);

      // The grid lies on the paper
      const under = stage.boxAt(p - d.vec2f(0.03, -0.05), d.vec2f(1.5) + board.$.gutter / 2);
      color = std.mix(color, INK, 0.16 * std.smoothstep(0.1, -0.06, under));
      color = std.mix(color, WHITE, std.saturate(0.5 - spot.grid / soft));

      // Squares are cut through it, darker under the bars that stand over them
      const inside = std.saturate(0.5 - spot.window / soft);
      const wall = spot.half - spot.local * d.vec2f(-1, 1);
      const shade = std.smoothstep(0.05, 0, wall.x) * 0.1 + std.smoothstep(0.075, 0, wall.y) * 0.16;
      color = std.mix(color, SQUARE * (1 - shade), inside);

      // A shutter comes down with its tick on it
      const down = state.$.shutters[spot.square]!.x;
      if (down > 0.002) {
        const edge = std.saturate(0.5 + spot.shut / soft);
        const fall = std.smoothstep(-0.07, 0, spot.shut) * (1 - edge) * 0.35;
        color = std.mix(color, INK, fall * inside);
        const at = spot.local - d.vec2f(0, spot.half.y * 2 * (1 - down));
        const tick = std.min(
          sdLine(at, d.vec2f(-0.17, 0.01), d.vec2f(-0.05, -0.12)),
          sdLine(at, d.vec2f(-0.05, -0.12), d.vec2f(0.19, 0.15)),
        );
        const slat = 1 - 0.1 * std.smoothstep(0.8, 1, std.fract((spot.shut * 7) / spot.half.y / 2));
        const panel = std.mix(BLUE * slat, WHITE, std.saturate(0.5 - (tick - 0.042) / soft));
        color = std.mix(color, panel, edge * inside);
      }

      // The button gives in under a paw
      const button = board.$.button;
      const deep = 0.055;
      const pushed = state.$.pushed * 0.05;
      const q = p - button.xy;
      const round = 0.075;
      const bed = sdRoundedBox2d(q + d.vec2f(0, deep), button.zw, round);
      const top = sdRoundedBox2d(q + d.vec2f(0, pushed), button.zw, round);
      color = std.mix(color, BLUE * 0.5, std.saturate(0.5 - bed / soft));
      color = std.mix(color, BLUE, std.saturate(0.5 - top / soft));

      const shaded = std.mix(0.3, 0.12, inside);
      color = std.mix(color, INK, shadowAt(p) * shaded);
      // Fur is not only its characters
      color = std.mix(color, INK, furAt(p) * FUR);
      return d.vec4f(color, 1);
    },
  });
}

// The page under the characters: paper, the white bars with their squares, shutters and the button

import { passes } from '@typegpu/kit';
import { sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Cat } from './cat.ts';
import { BLUE, EYE, GREEN, INK, NOSE, PAPER, SQUARE, WHITE } from './colors.ts';
import type { Source } from './source.ts';
import { boxAt, type Stage } from './stage.ts';

/** Where the cat's shadow falls, in board units for each unit it stands out. */
const CAST = d.vec2f(0.17, -0.2);
const SOFT = 0.035;
/** How far around the cat its shadow reaches. */
const REACH = 0.25;
const RING = Array.from({ length: 8 }, (_, i) => {
  const angle = ((i + 0.5) / 8) * Math.PI * 2;
  return d.vec2f(Math.cos(angle), Math.sin(angle)) as d.v2f;
});

export function createPage(root: TgpuRoot, stage: Stage, cat: Cat, source: Source) {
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

  /** The source through a cubic B-spline, in four taps, which rounds its texels away. */
  const smoothAt = (uv: d.v2f) => {
    'use gpu';
    const size = d.vec2f(std.textureDimensions(source.inks.$));
    const at = uv * size - 0.5;
    const f = std.fract(at);
    const base = std.floor(at) + 0.5;
    const g = 1 - f;
    const w0 = (g * g * g) / 6;
    const w1 = (4 - 6 * f * f + 3 * f * f * f) / 6;
    const w3 = (f * f * f) / 6;
    const w2 = 1 - w0 - w1 - w3;
    const low = w0 + w1;
    const high = w2 + w3;
    const a = (base - 1 + w1 / low) / size;
    const b = (base + 1 + w3 / high) / size;
    const inks = source.inks.$;
    const left =
      std.textureSampleLevel(inks, sampler.$, a, 0) * low.y +
      std.textureSampleLevel(inks, sampler.$, d.vec2f(a.x, b.y), 0) * high.y;
    const right =
      std.textureSampleLevel(inks, sampler.$, d.vec2f(b.x, a.y), 0) * low.y +
      std.textureSampleLevel(inks, sampler.$, b, 0) * high.y;
    return left * low.x + right * high.x;
  };

  /** The cat under its characters at a point: its fur in x, its eyes in y and its nose in z. */
  const furAt = (p: d.v2f) => {
    'use gpu';
    const pixel = p * d.vec2f(1, -1) * board.$.pitch + board.$.centre;
    const uv = (pixel - board.$.origin) / (d.vec2f(board.$.cells) * board.$.cell);
    const inks = smoothAt(uv);
    const nose = std.textureSampleLevel(source.front.$, sampler.$, uv, 0).y;
    return std.smoothstep(d.vec3f(0.4), d.vec3f(0.6), d.vec3f(inks.w, inks.z, nose));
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
      const under = boxAt(p - d.vec2f(0.03, -0.05), d.vec2f(1.5) + board.$.gutter / 2);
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
        const panel = std.mix(
          std.mix(BLUE, GREEN, state.$.shutters[spot.square]!.y) * slat,
          WHITE,
          std.saturate(0.5 - (tick - 0.042) / soft),
        );
        color = std.mix(color, panel, edge * inside);
      }

      // The button gives in under a paw
      const button = board.$.button;
      const deep = 0.095;
      const pushed = state.$.pushed * 0.085;
      const q = p - button.xy;
      const round = 0.075;
      const bed = sdRoundedBox2d(q + d.vec2f(0, deep), button.zw, round);
      const top = sdRoundedBox2d(q + d.vec2f(0, pushed), button.zw, round);
      const paint = std.mix(BLUE, GREEN, state.$.verified);
      color = std.mix(color, paint * 0.5, std.saturate(0.5 - bed / soft));
      color = std.mix(color, paint, std.saturate(0.5 - top / soft));
      const em = board.$.label;
      const mark = (q + d.vec2f(0, pushed)) / em + d.vec2f(2.4, 0);
      const passed = std.min(
        sdLine(mark, d.vec2f(-0.34, 0), d.vec2f(-0.11, -0.25)),
        sdLine(mark, d.vec2f(-0.11, -0.25), d.vec2f(0.38, 0.3)),
      );
      const ticked = std.saturate(0.5 - ((passed - 0.09) * em) / soft);
      color = std.mix(color, WHITE, ticked * state.$.verified);

      const bounds = cat.body.$.bounds;
      if (std.all(std.gt(p, bounds.xy - REACH)) && std.all(std.lt(p, bounds.zw + REACH))) {
        const shaded = std.mix(0.3, 0.12, inside);
        color = std.mix(color, INK, shadowAt(p) * shaded);
        const fur = furAt(p);
        color = std.mix(color, INK, fur.x);
        color = std.mix(color, EYE, fur.y);
        color = std.mix(color, NOSE, fur.z);
      }
      return d.vec4f(color, 1);
    },
  });
}

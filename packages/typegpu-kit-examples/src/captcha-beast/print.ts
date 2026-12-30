// The characters over the page, each cut from the font's distance field at the screen's own size,
// and the cursor over them

import { passes, pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { INK, SHEEN, STREET, WHITE } from './colors.ts';
import type { Glyphs } from './glyphs.ts';
import { LAYER, type createMatcher } from './matcher.ts';
import type { Source } from './source.ts';
import type { Stage } from './stage.ts';

/** An arrow's corners from its tip, in board units. */
const ARROW = [
  [0, 0],
  [0, -0.235],
  [0.054, -0.184],
  [0.093, -0.272],
  [0.134, -0.254],
  [0.096, -0.168],
  [0.17, -0.168],
] as const;
const MIDDLE = d.vec2f(0.08, -0.13);
const SIDES = ARROW.map(([x, y], i) => {
  const [a, b] = ARROW[(i + 1) % ARROW.length]!;
  return d.vec4f(x, y, a, b) as d.v4f;
});

const arrowAt = (p: d.v2f) => {
  'use gpu';
  let near = d.f32(1e3);
  let side = d.f32(1);
  for (const edge of tgpu.unroll(SIDES)) {
    const along = edge.zw - edge.xy;
    const from = p - edge.xy;
    const off = from - along * std.saturate(std.dot(from, along) / std.dot(along, along));
    near = std.min(near, std.dot(off, off));
    const above = p.y >= edge.y;
    const below = p.y < edge.w;
    const left = along.x * from.y > along.y * from.x;
    side = std.select(side, -side, (above && below && left) || (!above && !below && !left));
  }
  return side * std.sqrt(near);
};

export function createPrint(
  root: TgpuRoot,
  stage: Stage,
  from: { glyphs: Glyphs; matcher: ReturnType<typeof createMatcher>; source: Source },
) {
  const { glyphs, matcher, source } = from;
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const { board, state } = stage;
  return passes.drawing({
    ...passes.fullScreen,
    label: 'print',
    blend: pipelines.blend.over,
    pixelOf: ({ uv }) => {
      'use gpu';
      const pixel = uv * board.$.size;
      const cell = board.$.cell;
      const cells = board.$.cells;
      const at = (pixel - board.$.origin) / cell;
      const place = d.vec2u(std.max(at, d.vec2f()));
      let color = d.vec4f();
      if (std.all(std.ge(at, d.vec2f())) && place.x < cells.x && place.y < cells.y) {
        const packed = matcher.cells.$[place.y * cells.x + place.x]!;
        let ink = glyphs.inkAt(packed & 0xff, std.fract(at), cell.y);
        let tint = std.mix(STREET, INK, state.$.robot);
        if (packed >>> 8 === LAYER.cat) {
          // Light on the fur stays on it, and out of the eyes
          const inks = std.textureSampleLevel(source.inks.$, sampler.$, at / d.vec2f(cells), 0);
          ink *= std.smoothstep(0.4, 0.6, inks.w) * std.smoothstep(0.6, 0.4, inks.z);
          tint = d.vec3f(SHEEN);
        }
        color = d.vec4f(tint, 1) * ink;
      }

      const cursor = state.$.cursor;
      if (cursor.w > 0) {
        const off = stage.onBoard(pixel) - cursor.xy - MIDDLE;
        if (std.dot(off, off) > 0.1) {
          return color;
        }
        const turn = state.$.turn;
        const p = d.vec2f(std.dot(off, turn), std.dot(off, d.vec2f(-turn.y, turn.x))) + MIDDLE;
        const size = 1 - cursor.z * 0.16;
        const arrow = arrowAt(p / size) * size * board.$.pitch;
        const shadow = arrowAt((p - d.vec2f(0.016, -0.026)) / size) * size;
        const dark = 0.3 * std.smoothstep(0.03, -0.02, shadow);
        color = d.vec4f(INK * dark, dark) + color * (1 - dark);
        const line = std.saturate(0.5 - (arrow - 0.02 * board.$.pitch));
        color = d.vec4f(INK, 1) * line + color * (1 - line);
        const fill = std.saturate(0.5 - arrow);
        color = d.vec4f(WHITE, 1) * fill + color * (1 - fill);
      }
      return color;
    },
  });
}

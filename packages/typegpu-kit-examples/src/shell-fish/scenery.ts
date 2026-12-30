// What doesn't swim: weeds, the far end of the tank with its light, and the sand

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import type { Cards } from './cards.ts';
import { linear } from './species.ts';
import type { Stage } from './stage.ts';

const ROOTS = linear('#5a1f5e');
const LEAVES = linear('#d2457e');
const TIPS = linear('#ffb36b');
const GRAIN = linear('#f3b98d');
/** Blades in a card of weed. */
const BLADES = 3;

export function createScenery(
  root: TgpuRoot,
  { cards, stage, format }: { cards: Cards; stage: Stage; format: GPUTextureFormat },
) {
  const inputs = { at: d.vec2f, card: d.interpolate('flat', d.u32) };
  const [swimmers, count] = cards.span('fish');

  const weed = tgpu.fragmentFn({ in: inputs, out: d.vec4f })((input) => {
    'use gpu';
    const card = cards.all.$[input.card];
    const grid = d.vec2f(card.grid);
    // Across and up in widths of the card, from the foot
    const p = d.vec2f(input.at.x / grid.x, (input.at.y + grid.y * 0.5) / (grid.x * 2)) * 2;
    const height = (grid.y / grid.x) * 1;
    let color = d.vec4f();
    for (let i = d.u32(0); i < BLADES; i++) {
      const k = d.f32(i);
      const own = std.fract(card.seed * 3.7 + k * 0.618);
      const top = height * (0.62 + 0.36 * own);
      const up = p.y / top;
      if (up > 1 || up < 0) continue;
      const time = stage.uniform.$.time * (0.8 + own * 0.3);
      const sway =
        std.sin(time - p.y * 1.7 + own * 9) * 0.16 * up * up +
        std.sin(time * 0.53 - p.y * 0.8 + k * 2) * 0.2 * up;
      const stem = (k - (BLADES - 1) / 2) * 0.52 + (own - 0.5) * 0.2 + sway;
      const x = p.x - stem;
      const stalk = 1 - std.smoothstep(0.03, 0.06, std.abs(x));
      // Leaves in turns to the left and the right, larger in the middle
      const place = p.y * 2.7 + own * 3 + std.abs(x) * -1.3;
      const turn = std.floor(place);
      const side = std.select(d.f32(-1), d.f32(1), std.abs(turn % 2) < 0.5);
      const out = (x * side) / (0.56 * (1.1 - up * 0.7));
      const along = std.fract(place) - 0.5;
      const width = 0.44 * std.sqrt(std.saturate(out * 1.3)) * std.saturate(1.1 - out);
      let leaf = std.step(0, out) * std.step(out, 1) * std.step(std.abs(along), width);
      leaf = std.max(leaf, stalk);
      if (leaf > 0.5) {
        const vein = std.smoothstep(0.02, 0.09, std.abs(along));
        const lit = (0.42 + 0.7 * std.saturate(along * 1.8 + 0.6)) * (0.55 + 0.45 * vein);
        let tint = std.mix(ROOTS, LEAVES, std.smoothstep(0, 0.55, up));
        tint = std.mix(tint, TIPS, std.smoothstep(0.55, 1.05, up));
        color = d.vec4f(tint * lit * (0.55 + 0.75 * up), 1);
      }
    }
    return color;
  });

  /** Light falling through the far water, and a reef's outline in front of it. */
  const wall = tgpu.fragmentFn({ in: inputs, out: d.vec4f })((input) => {
    'use gpu';
    const card = cards.all.$[input.card];
    const point = card.origin + card.right * input.at.x + card.up * input.at.y;
    const beams = stage.shafts(point);
    const hills =
      -0.72 +
      perlin2d.sample(d.vec2f(point.x * 0.8 + 4, 1.5)) * 0.62 +
      perlin2d.sample(d.vec2f(point.x * 2.6, 7.5)) * 0.24 +
      perlin2d.sample(d.vec2f(point.x * 7.4, 2.5)) * 0.1;
    const rock = std.smoothstep(0.02, -0.02, point.y - hills);
    const depth = std.saturate((hills - point.y) * 1.6);
    const tone = perlin2d.sample(point.xy * d.vec2f(3.4, 4.6)) * 0.5 + 0.5;
    const stage_ = stage.uniform.$;
    const sea = stage_.beam * beams * beams * 0.2 + stage_.shallow * beams * 0.24;
    const reef = std.mix(stage_.middle, stage_.shallow, 0.5) * (0.5 - depth * 0.42) * tone;
    return d.vec4f(std.mix(sea, reef, rock), 1);
  });

  /** Sand in ripples under moving light, darker where something swims above. */
  const sand = tgpu.fragmentFn({ in: inputs, out: d.vec4f })((input) => {
    'use gpu';
    const card = cards.all.$[input.card];
    const point = card.origin + card.right * input.at.x + card.up * input.at.y;
    const at = point.xz;
    const lines = stage.caustics(at * 1.15);
    const bend = perlin2d.sample(at * 0.9) * 2.4;
    const ripple = std.sin(at.y * 17 + bend * 3 + at.x * 2.1) * 0.5 + 0.5;
    let shade = d.f32(1);
    for (let i = d.u32(swimmers); i < swimmers + count; i++) {
      const above = cards.all.$[i];
      const from = (at - above.origin.xz - d.vec2f(0.1, 0)) / (above.size * d.vec2f(0.9, 0.42));
      const high = std.saturate(1 - (above.origin.y + 1) * 0.45);
      shade *= 1 - std.exp(-std.dot(from, from) * 1.3) * 0.75 * high * above.shown;
    }
    const light = 0.62 + ripple * ripple * 0.22 + lines * 0.95;
    const tint = std.mix(stage.uniform.$.shallow, GRAIN, 0.5 + lines * 0.35);
    return d.vec4f(tint * light * shade, 1);
  });

  const draws = [
    { span: cards.span('weed'), fragment: weed },
    { span: cards.span('wall'), fragment: wall },
    { span: cards.span('sand'), fragment: sand },
  ].map(({ span, fragment }) => ({
    span,
    pipeline: root.createRenderPipeline({
      vertex: cards.tileVertex,
      fragment,
      primitive: { topology: 'triangle-strip' },
      targets: { format },
    }),
  }));

  return {
    draw(pass: TgpuRenderCommands) {
      for (const { span, pipeline } of draws) {
        pass.setPipeline(pipeline);
        pass.draw(4, span[1], 0, span[0]);
      }
    },
  };
}

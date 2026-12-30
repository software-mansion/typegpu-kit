// Draws the cards' characters into the picture, and the window round them

import { sdRoundedBox2d } from '@typegpu/sdf';
import { pipelines } from '@typegpu/kit';
import { common, d, std, tgpu, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import { FULL, LARGE, NAMED, PART, type Cards } from './cards.ts';
import { EM } from './font.ts';
import { SAMPLES, type Glyphs } from './glyphs.ts';
import { linear } from './species.ts';
import type { Stage } from './stage.ts';

const NAME = linear('#fffbe9');
const CONSOLE = linear('#12101f');

export function createCells(
  root: TgpuRoot,
  options: { cards: Cards; stage: Stage; glyphs: Glyphs; format: GPUTextureFormat },
) {
  const { cards, stage, glyphs, format } = options;
  const cells = cards.cells.as('readonly');
  /** How much of a picture shows behind its characters, as a multiple. */
  const fill = root.createUniform(d.f32, 1);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const between = {
    cell: d.vec2f,
    /** Where the cell's picture is in the atlas, in texels, and how thick the pen is. */
    weight: d.interpolate('flat', d.f32),
    texel: d.vec2f,
    ink: d.vec4f,
    haze: d.vec4f,
    light: d.f32,
    fill: d.f32,
    /** How much of the water's shade it takes: nothing right behind the glass. */
    shade: d.interpolate('flat', d.f32),
    glyph: d.interpolate('flat', d.u32),
  };

  const vertex = tgpu.vertexFn({
    in: { corner: d.builtin.vertexIndex, index: d.builtin.instanceIndex },
    out: { position: d.builtin.position, ...between },
  })(({ corner, index }) => {
    'use gpu';
    const card = cards.all.$[cards.owner.$[index]];
    const self = cells.$[index];
    const local = index - card.first;
    const at = d.vec2f(d.f32(local % card.grid.x), d.f32(std.intdiv(local, card.grid.x)));
    const unit = d.vec2f(d.f32(corner & 1), d.f32(corner >>> 1));
    const grid = d.vec2f(card.grid);

    // Swallowed characters leave for the mouth, the nearest first
    const middle = at + 0.5 - grid * 0.5;
    const own = std.fract(d.f32(local) * 0.61803);
    const rest = card.origin + card.right * middle.x - card.up * middle.y;
    const near = std.length(rest - card.mouth) / std.max(card.size * 2.4, 1e-3);
    const gone = std.smoothstep(0, 1, std.saturate(card.suck * 2.2 - near * 0.7 - own * 0.5));
    const swim = std.sin(card.phase - (unit.x + middle.x) * 0.16) * card.swing * 0.55;
    const from = (unit - 0.5) * (1 - gone * 0.55);
    let point =
      card.origin + card.right * (middle.x + from.x) + card.up * (swim - middle.y - from.y);
    point = std.mix(point, card.mouth + (card.right * from.x - card.up * from.y), gone);
    const eaten = std.step(0.985, gone);

    const empty = (self.glyph & FULL) === 0 || card.shown <= 0 || eaten > 0.5;
    const code = std.unpack4x8unorm(self.ink);
    const named = (self.glyph & NAMED) !== 0;
    let ink = code.xyz * code.xyz;
    if (named) ink = std.mix(ink, NAME * 1.25, card.lit);
    // A large letter is spread over four cells
    let place = d.vec2f(unit);
    if ((self.glyph & LARGE) !== 0) {
      const part = d.vec2u((self.glyph >>> PART) & 1, (self.glyph >>> (PART + 1)) & 1);
      place = (place + d.vec2f(part)) / 2;
    }
    const bright = std.max(ink.x, std.max(ink.y, ink.z));
    const far = std.saturate((1 - std.exp(-std.max(point.z, 0) * 0.34)) * card.haze);
    return {
      position: std.select(stage.project(point), d.vec4f(-3, -3, 0, 1), empty),
      cell: place,
      weight: std.select(0.95 + bright * 0.5, 1.3, named),
      texel: (d.vec2f(card.tile) + at + unit) * d.vec2f(SAMPLES.across, SAMPLES.down),
      ink: d.vec4f(ink, card.shown * std.max(std.saturate(code.w * 2.5), d.f32(named))),
      haze: d.vec4f(stage.water(point.y), far),
      light: std.mix(1, 0.72 + stage.shafts(point) * 1.1, card.haze),
      fill: card.fill * fill.$ * (1 - std.saturate(gone * 30)) * std.smoothstep(0.35, 0.7, code.w),
      shade: std.saturate(card.haze),
      glyph: self.glyph & 0xff,
    };
  });

  const fragment = tgpu.fragmentFn({
    in: { position: d.builtin.position, ...between },
    out: d.vec4f,
  })((input) => {
    'use gpu';
    const glass = stage.glassAt(input.position.xy);
    const blur = std.length(std.fwidth(input.cell * d.vec2f(EM.width, EM.height))) * 0.7;
    const uv = input.texel / d.vec2f(std.textureDimensions(cards.picture.$));
    const picture = std.textureSampleLevel(cards.picture.$, smooth.$, uv, 0);
    const ink = glyphs.ink(input.glyph, input.cell, blur, input.weight) * input.ink.w;
    const under = std.smoothstep(0.3, 0.7, picture.w) * input.ink.w * std.saturate(input.fill * 8);
    const tint = (picture.xyz / std.max(picture.w, 1e-3)) * input.fill * input.light;
    const body = std.mix(tint, input.haze.xyz * 0.4, input.haze.w * 0.6 + 0.25);
    const color = std.mix(input.ink.xyz * input.light, input.haze.xyz, input.haze.w);
    const wet = std.saturate(stage.under(glass) * stage.uniform.$.pixels);
    const picked = d.vec4f(body * under * (1 - ink) + color * ink, under * (1 - ink) + ink) * wet;
    // Dark enough along the bottom to read the prompt on
    const dark = std.smoothstep(-0.66, -0.88, glass.y) * input.shade * 0.68;
    return d.vec4f(picked.xyz * (1 - dark), picked.w);
  });

  const pipeline = root.createRenderPipeline({
    vertex,
    fragment,
    primitive: { topology: 'triangle-strip' },
    targets: { format, blend: pipelines.blend.over },
  });

  return {
    fill,
    /** Draws the characters of card `index`. */
    draw(pass: TgpuRenderCommands, index: number) {
      const { grid, first } = cards.states[index]!;
      pass.setPipeline(pipeline);
      pass.draw(4, grid.x * grid.y, 0, first);
    },
  };
}

const Frame = d.struct({
  /** The window's centre on the canvas and half its size, in pixels. */
  centre: d.vec2f,
  half: d.vec2f,
  /** Height of the title bar, radius of the corners, and a point in pixels. */
  bar: d.f32,
  corner: d.f32,
  point: d.f32,
});

const DESK = [linear('#f3a184'), linear('#c9667f'), linear('#5f3069')] as const;
const BAR = linear('#2a2540');
const BUTTONS = [linear('#ff6b57'), linear('#ffc043'), linear('#4fcf8a')] as const;

/** The water behind everything, and the desk and window frame in front of everything. */
export function createWindow(
  root: TgpuRoot,
  { stage, format }: { stage: Stage; format: GPUTextureFormat },
) {
  const frame = root.createUniform(Frame);
  const at = { at: d.builtin.position };

  const water = tgpu.fragmentFn({ in: at, out: d.vec4f })((input) => {
    'use gpu';
    const glass = stage.glassAt(input.at.xy);
    const beams = stage.shafts(d.vec3f(glass * 1.6, 1.2));
    const self = stage.uniform.$;
    let color = stage.water(glass.y);
    color += self.beam * beams * beams * std.saturate(glass.y * 0.5 + 0.6) * 0.3;
    color *= 0.62 + 0.38 * std.smoothstep(1.9, 0.2, std.length(glass / d.vec2f(self.aspect, 1)));
    // Bright where the surface meets the glass, and darker just under it
    const depth = stage.under(glass);
    const wet = std.saturate(depth * self.pixels);
    color += self.beam * std.exp(-std.max(depth, 0) * 34) * 0.5;
    color += self.shallow * std.exp(-std.max(depth, 0) * 5) * 0.4;
    return d.vec4f(std.mix(CONSOLE, color, wet), 1);
  });

  const shell = tgpu.fragmentFn({ in: at, out: d.vec4f })((input) => {
    'use gpu';
    const self = frame.$;
    const pixel = input.at.xy;
    const from = pixel - self.centre;
    const edge = sdRoundedBox2d(from, self.half, self.corner);
    const outside = std.saturate(edge + 0.5);
    const uv = pixel / stage.uniform.$.canvas;

    // The desk, with the window's shadow and the water's light on it
    const slope = std.saturate(uv.y * 0.72 + uv.x * 0.28);
    let desk = std.mix(DESK[0], DESK[1], std.smoothstep(0, 0.6, slope));
    desk = std.mix(desk, DESK[2], std.smoothstep(0.55, 1.1, slope));
    const drop = sdRoundedBox2d(from - d.vec2f(0, 14) * self.point, self.half, self.corner);
    const shadow = std.exp(-std.max(drop, 0) / (22 * self.point));
    desk *= 1 - 0.55 * shadow;
    const waves = stage.caustics((pixel / self.half.y) * 1.3);
    const reach = std.exp(-std.max(edge, 0) / (60 * self.point));
    desk +=
      stage.uniform.$.shallow * waves * reach * std.saturate(stage.uniform.$.level + 1) * 0.28;

    // The title bar and its buttons
    const down = from.y + self.half.y;
    const bar = std.saturate(self.bar - down + 0.5);
    let strip = BAR * (1.15 - (down / self.bar) * 0.3);
    const button = self.bar * 0.17;
    const left = d.vec2f(from.x + self.half.x, down) - d.vec2f(self.bar * 0.62, self.bar * 0.5);
    for (const i of tgpu.unroll([0, 1, 2])) {
      const away = std.length(left - d.vec2f(i * self.bar * 0.52, 0)) - button;
      strip = std.mix(strip, BUTTONS[i]!, std.saturate(0.5 - away));
    }

    // Light along the glass's edge
    const lip = std.exp(-std.abs(edge + 1.2 * self.point) / (1.1 * self.point));
    const shine = lip * (0.1 + 0.22 * std.saturate(0.5 - from.y / self.half.y));
    const inner = std.exp(edge / (16 * self.point)) * 0.35 * (1 - bar);
    // A tap's ring, running out over the glass
    const tap = stage.uniform.$.tap;
    const ring = (std.length(stage.glassAt(pixel) - tap.xy) - tap.z * 1.9) * 38;
    const bright = std.exp(-ring * ring - tap.z * 3.4) * 0.6 * (1 - bar);
    const front = d.vec4f(strip * bar + shine + bright, std.max(bar, inner));
    return std.mix(front, d.vec4f(desk, 1), outside);
  });

  const behind = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: water,
    targets: { format },
  });
  const before = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: shell,
    targets: { format, blend: pipelines.blend.over },
  });

  return {
    frame,
    drawWater(pass: TgpuRenderCommands) {
      pass.setPipeline(behind);
      pass.draw(3);
    },
    drawShell(pass: TgpuRenderCommands) {
      pass.setPipeline(before);
      pass.draw(3);
    },
  };
}

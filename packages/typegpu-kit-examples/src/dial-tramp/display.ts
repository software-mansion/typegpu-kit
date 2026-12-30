// The display at the back of the case: a lit panel of square pixels, each with its shadow behind it

import { cameras, materials, passes, shading } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Layout } from './layout.ts';
import { LCD } from './lcd.ts';
import { PAINT } from './palette.ts';

/** Pixels of bare panel around the picture. */
const MARGIN = { x: 4, y: 2.5 };
/** How far a pixel's shadow falls, in pixels. */
const DROP = d.vec2f(0.32, 0.42);

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** Pixels from the picture's top left. */
  spot: d.vec2f,
});

const Panel = d.struct({
  /** The panel's middle, and the side of a pixel. */
  at: d.vec4f,
  /** The panel's up direction, and its light. */
  up: d.vec4f,
});

/** The display's housing in the layout, half its size with the margin. */
export const sizeOf = ({ display }: Layout) => ({
  w: (LCD.columns + MARGIN.x * 2) * display.pixel,
  h: (LCD.rows + MARGIN.y * 2) * display.pixel,
});

export function createDisplay(root: TgpuRoot) {
  const picture = root.createUniform(d.arrayOf(d.vec4u, LCD.rows));
  const panel = root.createUniform(Panel);

  const front = () => {
    'use gpu';
    return std.cross(d.vec3f(1, 0, 0), panel.$.up.xyz);
  };

  /** Whether the pixel at `cell` is on. */
  const on = (cell: d.v2f) => {
    'use gpu';
    const inside = cell.x >= 0 && cell.y >= 0 && cell.x < LCD.columns && cell.y < LCD.rows;
    const x = d.u32(std.clamp(cell.x, 0, LCD.columns - 1));
    const y = d.u32(std.clamp(cell.y, 0, LCD.rows - 1));
    const words = picture.$[y];
    const bit = (words[x >>> 5] >>> (x & 31)) & 1;
    return std.select(0, d.f32(bit), inside);
  };

  /** The share of a pixel-wide area at `spot` that lit pixels cover, with thin gaps between. */
  const cover = (spot: d.v2f, blur: number) => {
    'use gpu';
    const cell = std.floor(spot);
    const from = std.abs(spot - cell - 0.5);
    const edge = std.max(from.x, from.y);
    const gap = std.saturate(1 - blur * 1.2);
    const inside = std.mix(1, std.smoothstep(0.47 + blur * 0.5, 0.45 - blur * 0.5, edge), gap);
    return on(cell) * inside;
  };

  const drawing = passes.drawing({
    label: 'display',
    Vertex,
    at: (vertexIndex) => {
      'use gpu';
      const corner = d.vec2f(
        std.select(0, 1, vertexIndex === 1 || vertexIndex === 2 || vertexIndex === 4),
        std.select(0, 1, vertexIndex === 2 || vertexIndex === 4 || vertexIndex === 5),
      );
      const size = d.vec2f(LCD.columns + MARGIN.x * 2, LCD.rows + MARGIN.y * 2);
      const spot = corner * size - d.vec2f(MARGIN.x, MARGIN.y);
      const from = (corner - 0.5) * size * panel.$.at.w;
      const world = panel.$.at.xyz + d.vec3f(from.x, 0, 0) - panel.$.up.xyz * from.y;
      return Vertex({ position: cameras.toClip(world), world, spot });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const blur = std.max(std.length(std.fwidth(vertex.spot)), 1e-3);
      const dark = cover(vertex.spot, blur);
      const shadow = cover(vertex.spot - DROP, blur + 0.35);
      const middle = vertex.spot / d.vec2f(LCD.columns, LCD.rows) - 0.5;
      const glow = 1.12 - std.dot(middle, middle) * 0.75;
      let light = PAINT.lcd * glow;
      light *= 1 - shadow * 0.3;
      light = std.mix(light, PAINT.pixel, dark * 0.93);
      const glass = materials.glossy(d.vec3f(0.01), 0.08);
      glass.emission = light * panel.$.up.w;
      const lit = shading.shade(glass, shading.pointAt(vertex.world, front()));
      // The glass is coated, so what it reflects never hides who is calling
      return d.vec4f(std.mix(glass.emission, lit, 0.45), 1);
    },
    draw(pass) {
      pass.draw(6);
    },
  });

  let up: readonly [number, number, number] = [0, 1, 0];
  return {
    drawing,
    arrange({ display }: Layout) {
      up = [0, Math.cos(display.lean), -Math.sin(display.lean)];
      // The panel lies a hair in front of its housing
      const lift = 0.04;
      panel.write({
        at: d.vec4f(display.x, display.y + up[2] * -lift, display.z + up[1] * lift, display.pixel),
        up: d.vec4f(...up, 0.9),
      });
    },
    /** Shows the picture, its panel brighter by `flash`. */
    show(bits: Uint32Array, flash: number) {
      picture.write(bits);
      panel.patch({ up: d.vec4f(...up, 0.9 + flash * 0.9) });
    },
  };
}

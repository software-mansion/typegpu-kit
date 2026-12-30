// The call's own furniture: name tags, mic badges and buttons, flat shapes with an icon on them

import { passes, pipelines } from '@typegpu/kit';
import { sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuUniform } from 'typegpu';
import { onPage, type Page } from './page.ts';

export const Plate = d.struct({
  /** The middle, half the width and half the height, in pixels. */
  rect: d.vec4f,
  color: d.vec4f,
  mark: d.vec4f,
  /** How far out of the page it is, 1 when it leans with the page, and which icon it bears. */
  lift: d.f32,
  leans: d.f32,
  icon: d.u32,
  /** The icon's size in pixels. */
  size: d.f32,
});
export type PlateInput = d.InferInput<typeof Plate>;
/** Plates there can be. */
export const PLATES = 24;

export const PLAIN = 0;
export const MIC = 1;
export const MUTED = 2;
export const SCREEN = 3;
export const GRID = 4;
export const LEAVE = 5;

const Flat = d.struct({ position: d.vec4f, local: d.vec2f, index: d.u32 });

/** Distance to an icon drawn from -1 to 1, y down. */
const iconAt = (kind: number, p: d.v2f) => {
  'use gpu';
  let near = d.f32(9);
  if (kind === MIC || kind === MUTED) {
    near = sdRoundedBox2d(p - d.vec2f(0, -0.35), d.vec2f(0.28, 0.55), 0.28);
    const cup = std.max(std.abs(std.length(p - d.vec2f(0, -0.12)) - 0.58) - 0.09, -p.y - 0.12);
    near = std.min(near, cup);
    near = std.min(near, sdLine(p, d.vec2f(0, 0.5), d.vec2f(0, 0.88)) - 0.09);
  }
  if (kind === MUTED) {
    const slash = sdLine(p, d.vec2f(-0.78, -0.82), d.vec2f(0.78, 0.82));
    near = std.min(std.max(near, 0.24 - slash), slash - 0.1);
  }
  if (kind === SCREEN) {
    near = std.abs(sdRoundedBox2d(p, d.vec2f(0.9, 0.66), 0.18)) - 0.09;
    near = std.min(near, sdLine(p, d.vec2f(0, 0.34), d.vec2f(0, -0.3)) - 0.09);
    const wing = d.vec2f(std.abs(p.x), p.y);
    near = std.min(near, sdLine(wing, d.vec2f(0, -0.34), d.vec2f(0.28, -0.06)) - 0.09);
  }
  if (kind === GRID) {
    near = sdRoundedBox2d(std.abs(p) - 0.45, d.vec2f(0.32, 0.32), 0.1);
  }
  if (kind === LEAVE) {
    const arch = std.abs(std.length(p - d.vec2f(0, 0.62)) - 0.86) - 0.2;
    near = std.max(arch, p.y - 0.22);
    const ear = d.vec2f(std.abs(p.x) - 0.72, p.y - 0.22);
    near = std.min(near, sdRoundedBox2d(ear, d.vec2f(0.24, 0.22), 0.1));
  }
  return near;
};

export function createPlates(options: {
  readonly plates: TgpuUniform<d.WgslArray<typeof Plate>>;
  readonly page: TgpuUniform<typeof Page>;
  readonly count: () => number;
}) {
  const { plates, page, count } = options;
  const clip = onPage(page);
  return passes.drawing({
    label: 'plates',
    Vertex: Flat,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const plate = plates.$[instanceIndex];
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
      const local = corner * (plate.rect.zw + 2);
      const at = plate.rect.xy + local;
      let position = clip(d.vec3f(at, plate.lift));
      if (plate.leans < 0.5) {
        const flat = (at / page.$.size) * 2 - 1;
        position = d.vec4f(flat.x, -flat.y, 0, 1);
      }
      return Flat({ position, local, index: instanceIndex });
    },
    pixelOf: ({ local, index }) => {
      'use gpu';
      const plate = plates.$[index];
      const half = plate.rect.zw;
      const edge = sdRoundedBox2d(local, half, std.min(half.x, half.y));
      const from = half.x - half.y;
      // An icon sits at a tag's left end, and in the middle of a button
      const p = (local + d.vec2f(from, 0)) / std.max(plate.size, 0.001);
      const icon = iconAt(plate.icon, p) * plate.size;
      const fill = std.saturate(0.5 - edge / std.max(std.fwidth(edge), 0.001));
      const mark = std.saturate(0.5 - icon / std.max(std.fwidth(icon), 0.001));
      const color = std.mix(plate.color.rgb, plate.mark.rgb, mark);
      return d.vec4f(color, 1) * fill * plate.color.w;
    },
    interpolate: { local: 'linear' },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (pass) => pass.draw(4, count()),
  });
}

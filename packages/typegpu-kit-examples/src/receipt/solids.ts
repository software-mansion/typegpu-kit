// The shaders of the pictures: solids that stand behind and before their paper, and their shadows

import { cameras } from '@typegpu/kit';
import { d, std, type TgpuBufferReadonly, type TgpuUniform } from 'typegpu';
import { dots } from './dots.ts';
import { INK, lit, PEN, Strip, type Paper } from './paper.ts';
import { LOOKS } from './pen.ts';
import { BACK, FLOOR } from './room.ts';
import { WINDOW } from './ticket.ts';

/** Where the light in the pictures comes from. */
const LIGHT = std.normalize(d.vec3f(-0.62, 0.78, 0.62));
/** How deep a closed picture still is, which keeps near things in front of far ones. */
const SHUT = 0.012;
/** Dots along a unit of a surface at octave 0. */
const GRAIN = 8;

export const Look = d.struct({
  /** Pixels between dots at a middle tone. */
  spacing: d.f32,
  /** 0 changes the dots' size with the tone, 1 their number. */
  stipple: d.f32,
  /** Width of the outlines in pixels. */
  line: d.f32,
  /** Units across a pixel, one unit from the eye. */
  pixel: d.f32,
});

export const Corner = d.struct({
  position: d.vec3f,
  u: d.f32,
  normal: d.vec3f,
  v: d.f32,
  /** Which axes u and v run along. */
  axes: d.vec2f,
  spare: d.vec2f,
});
export const Part = d.struct({
  x: d.vec3f,
  tone: d.f32,
  y: d.vec3f,
  look: d.f32,
  z: d.vec3f,
  /** Its size as it was drawn, over its size now. */
  rest: d.f32,
  place: d.vec3f,
  sheet: d.f32,
});

export const Vertex = d.struct({
  position: d.vec4f,
  /** The point in the picture, z out of the paper. */
  local: d.vec3f,
  normal: d.vec3f,
  uv: d.vec2f,
  /** The paper it is printed on. */
  world: d.vec3f,
  out: d.vec3f,
  tone: d.f32,
  look: d.f32,
  sheet: d.u32,
});

const localOf = (part: d.Infer<typeof Part>, at: d.v3f) => {
  'use gpu';
  return part.x * at.x + part.y * at.y + part.z * at.z + part.place;
};

/** Ink on a solid, from how the picture's lamp lights it. */
const inkOf = (pixel: d.Infer<typeof Vertex>) => {
  'use gpu';
  if (pixel.look === LOOKS.flat) return 1 - pixel.tone;
  const normal = std.normalize(pixel.normal);
  const facing = std.dot(normal, LIGHT);
  if (pixel.look === LOOKS.stage) {
    // Light falls off into the room's far corners and up its wall
    const up = pixel.local.y - FLOOR;
    if (up < -0.002) return d.f32(0.45);
    const far = std.length(d.vec2f(pixel.local.x + 0.12, up * 0.8 - 0.22));
    const light = pixel.tone * (1.04 - 0.5 * far * far - 0.1 * std.saturate(-pixel.local.z));
    return 1 - light;
  }
  const wrapped = std.saturate(facing * 0.62 + 0.38);
  const light = 0.1 + 1.02 * wrapped * std.sqrt(wrapped);
  // Darker toward the floor, as if it kept some light off
  const low = 0.8 + 0.2 * std.smoothstep(0, 0.12, pixel.local.y - FLOOR);
  return 1 - pixel.tone * light * low;
};

export interface SolidOptions {
  readonly corners: TgpuBufferReadonly<d.WgslArray<typeof Corner>>;
  readonly parts: TgpuBufferReadonly<d.WgslArray<typeof Part>>;
  readonly look: TgpuUniform<typeof Look>;
}

export function createSolids(paper: Paper, { corners, parts, look }: SolidOptions) {
  const { near, sheets, printedAt } = paper;

  /** How deep the picture on a sheet stands at `z`: behind the paper or before it. */
  const depthOf = (sheet: number, z: number) => {
    'use gpu';
    const at = Strip(sheets.$[sheet]);
    return SHUT + (1 - SHUT) * std.select(at.open, at.reach, z > 0);
  };

  /** Where a point of a picture is in the world. */
  const stand = (sheet: number, local: d.v3f) => {
    'use gpu';
    const high = local.z * depthOf(sheet, local.z);
    const spot = near(sheet, local.x, WINDOW.middle - local.y, high);
    return spot.position + spot.out * high;
  };

  /** Places a vertex `lines` line widths out along its normal. */
  const placed = (vertexIndex: number, instanceIndex: number, lines: number) => {
    'use gpu';
    const corner = Corner(corners.$[vertexIndex]);
    const part = Part(parts.$[instanceIndex]);
    const sheet = d.u32(part.sheet);
    const local = localOf(part, corner.position);
    const n = corner.normal;
    const normal = std.normalize(
      part.x * (n.x / std.max(std.dot(part.x, part.x), 1e-12)) +
        part.y * (n.y / std.max(std.dot(part.y, part.y), 1e-12)) +
        part.z * (n.z / std.max(std.dot(part.z, part.z), 1e-12)),
    );
    const depth = depthOf(sheet, local.z);
    const spot = near(sheet, local.x, WINDOW.middle - local.y, local.z * depth);
    const eye = std.length(cameras.current.$.position - spot.position);
    const wide = look.$.line * look.$.pixel * eye * lines;
    const world =
      spot.position +
      spot.out * (local.z * depth) +
      (spot.right * normal.x + spot.up * normal.y + spot.out * (normal.z * depth)) * wide;
    const size = d.vec3f(std.length(part.x), std.length(part.y), std.length(part.z)) * part.rest;
    let uv =
      d.vec2f(corner.u * size[d.u32(corner.axes.x)], corner.v * size[d.u32(corner.axes.y)]) * GRAIN;
    if (part.look === LOOKS.stage) uv = d.vec2f(local.x, local.y - local.z) * GRAIN;
    return Vertex({
      position: cameras.toClip(world),
      local,
      normal,
      uv,
      world: spot.position,
      out: spot.out,
      tone: part.tone,
      look: part.look,
      sheet,
    });
  };

  const body = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return placed(vertexIndex, instanceIndex, d.f32(0));
  };
  const hull = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return placed(vertexIndex, instanceIndex, d.f32(1));
  };

  const shade = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    const across = std.dpdx(pixel.uv);
    const down = std.dpdy(pixel.uv);
    const cover =
      dots(pixel.uv, across, down, inkOf(pixel), look.$.spacing, look.$.stipple) *
      printedAt(pixel.sheet, pixel.local.x, WINDOW.middle - pixel.local.y);
    const color = lit(pixel.world, std.normalize(pixel.out));
    const ink = std.select(INK, PEN, pixel.look === LOOKS.red);
    return d.vec4f(color * std.mix(d.vec3f(1), ink, cover), 1);
  };
  const outline = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    const color = lit(pixel.world, std.normalize(pixel.out));
    const cover = printedAt(pixel.sheet, pixel.local.x, WINDOW.middle - pixel.local.y);
    return d.vec4f(color * std.mix(d.vec3f(1), INK, cover), 1);
  };
  /** Whether a point stays in the window: it is past the paper, or its picture is still flat. */
  const kept = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    return pixel.local.z < 0 || sheets.$[pixel.sheet].reach < 0.02;
  };

  /** Drops a part's shadow on the stage, down to the floor or back to the wall. */
  const onStage = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const part = Part(parts.$[instanceIndex]);
    const sheet = d.u32(part.sheet);
    const from = localOf(part, corners.$[vertexIndex].position);
    const fall = std.max(from.y - FLOOR - 0.002, 0) / LIGHT.y;
    const back = std.max(from.z + BACK - 0.008, 0) / LIGHT.z;
    let local = from - LIGHT * std.min(fall, back);
    // What is too light or thin throws none
    if (part.look !== LOOKS.shaded) local = d.vec3f(0, 0, 9);
    return Vertex({
      position: cameras.toClip(stand(sheet, local)),
      local,
      normal: d.vec3f(0, 1, 0),
      uv: d.vec2f(local.x, local.y - local.z) * GRAIN,
      world: d.vec3f(),
      out: d.vec3f(0, 0, 1),
      tone: part.tone,
      look: part.look,
      sheet,
    });
  };

  /** Drops the shadow of what stands out of the paper on the paper. */
  const onPaper = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const part = Part(parts.$[instanceIndex]);
    const sheet = d.u32(part.sheet);
    const from = localOf(part, corners.$[vertexIndex].position);
    // Whiskers and other lines are too thin to shade the paper
    const high = std.select(d.f32(-1), from.z * sheets.$[sheet].reach, part.look === LOOKS.shaded);
    const shift = LIGHT.xy * (std.max(high, 0) / LIGHT.z);
    const at = from.xy - shift;
    return Vertex({
      position: cameras.toClip(stand(sheet, d.vec3f(at, 0.003 / depthOf(sheet, 1)))),
      local: d.vec3f(at, high),
      normal: d.vec3f(0, 0, 1),
      uv: at * GRAIN,
      world: d.vec3f(),
      out: d.vec3f(0, 0, 1),
      tone: part.tone,
      look: part.look,
      sheet,
    });
  };
  const offPaper = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    const s = WINDOW.middle - pixel.local.y;
    return (
      pixel.local.z < 0.004 ||
      std.abs(pixel.local.x) > 0.5 ||
      s < 0 ||
      s > Strip(sheets.$[pixel.sheet]).length
    );
  };
  const darken = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    const across = std.dpdx(pixel.uv);
    const down = std.dpdy(pixel.uv);
    // Faint on the wall and on the title, which must stay easy to read
    const depth = pixel.local.z;
    const ink = 0.3 + 0.2 * std.smoothstep(-BACK, 0.12 - BACK, depth) * (1 - std.step(0, depth));
    const cover =
      dots(pixel.uv, across, down, ink, look.$.spacing, look.$.stipple) *
      printedAt(pixel.sheet, pixel.local.x, WINDOW.middle - pixel.local.y);
    return d.vec4f(std.mix(d.vec3f(1), INK, cover), 1);
  };

  return { body, hull, shade, outline, kept, onStage, onPaper, offPaper, darken };
}

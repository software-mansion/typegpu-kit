// Draws each sheet's picture into the window in its paper: the stencil keeps the room behind the
// print, and what reaches out of the paper is drawn over it

import { cameras, passes, pipelines } from '@typegpu/kit';
import { d, std, type TgpuRenderCommands, type TgpuRenderPass, type TgpuRoot } from 'typegpu';
import { dots } from './dots.ts';
import { createForms, STRIDE } from './forms.ts';
import { INK, Sheet, SHEETS, type Paper } from './paper.ts';
import { createPen, LOOKS, type Run } from './pen.ts';
import { FLOOR } from './pictures.ts';
import { WINDOW } from './ticket.ts';

const CAPACITY = 640;
/** Where the light in the pictures comes from. */
const LIGHT = std.normalize(d.vec3f(-0.62, 0.78, 0.62));
/** How deep a closed picture still is, which keeps near things in front of far ones. */
const SHUT = 0.012;
/** Units the window's stencil stands in front of the paper, over the difference of their meshes. */
const PROUD = 0.0016;
const WINDOW_CELLS = d.vec2u(10, 56);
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

const Corner = d.struct({
  position: d.vec3f,
  u: d.f32,
  normal: d.vec3f,
  v: d.f32,
  /** Which axes u and v run along. */
  axes: d.vec2f,
  spare: d.vec2f,
});
const Part = d.struct({
  x: d.vec3f,
  tone: d.f32,
  y: d.vec3f,
  look: d.f32,
  z: d.vec3f,
  spare: d.f32,
  place: d.vec3f,
  sheet: d.f32,
});

const Vertex = d.struct({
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
const Mask = d.struct({ position: d.vec4f });

/** Blends ink as a share of the light already there. */
const MULTIPLY: GPUBlendState = {
  color: { srcFactor: 'dst', dstFactor: 'zero' },
  alpha: { srcFactor: 'zero', dstFactor: 'one' },
};
/** Leaves the colour as it is, for what draws only into the stencil or depth. */
const unseen = {
  pixelOf: () => {
    'use gpu';
    return d.vec4f();
  },
  blend: {
    color: { srcFactor: 'zero', dstFactor: 'one' },
    alpha: { srcFactor: 'zero', dstFactor: 'one' },
  },
} as const;
const FLAT = { tone: 'flat', look: 'flat', sheet: 'flat' } as const;
const stencil = (
  compare: GPUCompareFunction,
  passOp: GPUStencilOperation = 'keep',
): Partial<GPUDepthStencilState> => {
  const face = { compare, passOp, failOp: 'keep', depthFailOp: 'keep' } as const;
  return { stencilFront: face, stencilBack: face };
};
const LESS = { depthWriteEnabled: true, depthCompare: 'less-equal' } as const;

export function createDiorama(root: TgpuRoot, paper: Paper) {
  const { spotAt, sheets, lit, printedAt } = paper;
  const { forms, vertices, indices } = createForms();
  const solid = root
    .createBuffer(d.arrayOf(Corner, vertices.length / STRIDE))
    .$usage('storage')
    .$name('corners');
  solid.write(vertices.buffer);
  const corners = solid.as('readonly');
  const order = root
    .createBuffer(d.arrayOf(d.u32, indices.length))
    .$usage('index');
  order.write(indices.buffer);
  const placedParts = root.createBuffer(d.arrayOf(Part, CAPACITY)).$usage('storage').$name('parts');
  const parts = placedParts.as('readonly');
  const look = root.createUniform(Look);
  const album = createPen(forms, CAPACITY);
  const { pen } = album;
  const drawn = Array.from({ length: SHEETS }, () => album.runs());

  /** How deep the picture on a sheet stands. */
  const depthOf = (sheet: number) => {
    'use gpu';
    return SHUT + (1 - SHUT) * sheets.$[sheet].open;
  };

  /** Where a point of a picture is in the world. */
  const stand = (sheet: number, local: d.v3f) => {
    'use gpu';
    const spot = spotAt(sheet, local.x, WINDOW.middle - local.y);
    return spot.position + spot.out * (local.z * depthOf(sheet));
  };

  const localOf = (part: d.Infer<typeof Part>, at: d.v3f) => {
    'use gpu';
    return part.x * at.x + part.y * at.y + part.z * at.z + part.place;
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
    const spot = spotAt(sheet, local.x, WINDOW.middle - local.y);
    const depth = depthOf(sheet);
    const eye = std.length(cameras.current.$.position - spot.position);
    const wide = look.$.line * look.$.pixel * eye * lines;
    const world =
      spot.position +
      spot.out * (local.z * depth) +
      (spot.right * normal.x + spot.up * normal.y + spot.out * (normal.z * depth)) * wide;
    const size = d.vec3f(std.length(part.x), std.length(part.y), std.length(part.z));
    let uv =
      d.vec2f(corner.u * size[d.u32(corner.axes.x)], corner.v * size[d.u32(corner.axes.y)]) *
      GRAIN;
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

  /** Ink on a solid, from how the picture's lamp lights it. */
  const inkOf = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    if (pixel.look === LOOKS.flat) return 1 - pixel.tone;
    const normal = std.normalize(pixel.normal);
    const facing = std.dot(normal, LIGHT);
    if (pixel.look === LOOKS.stage) {
      // Light falls off into the room's far corners and up its wall
      const up = pixel.local.y - FLOOR;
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

  const shade = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    const across = std.dpdx(pixel.uv);
    const down = std.dpdy(pixel.uv);
    const cover =
      dots(pixel.uv, across, down, inkOf(pixel), look.$.spacing, look.$.stipple) *
      printedAt(pixel.sheet, pixel.local.x, WINDOW.middle - pixel.local.y);
    const color = lit(pixel.world, std.normalize(pixel.out));
    return d.vec4f(color * std.mix(d.vec3f(1), INK, cover), 1);
  };
  const outline = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    const color = lit(pixel.world, std.normalize(pixel.out));
    const cover = printedAt(pixel.sheet, pixel.local.x, WINDOW.middle - pixel.local.y);
    return d.vec4f(color * std.mix(d.vec3f(1), INK, cover), 1);
  };
  const behind = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    return pixel.local.z < 0;
  };

  /** Drops a part's shadow on the stage, down to the floor or back to the wall. */
  const onStage = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const part = Part(parts.$[instanceIndex]);
    const sheet = d.u32(part.sheet);
    const from = localOf(part, corners.$[vertexIndex].position);
    const fall = std.max(from.y - FLOOR - 0.002, 0) / LIGHT.y;
    const back = std.max(from.z + 0.612, 0) / LIGHT.z;
    let local = from - LIGHT * std.min(fall, back);
    // Nothing in front of the paper has a floor to fall on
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
    const high = from.z * sheets.$[sheet].open;
    const shift = LIGHT.xy * (std.max(high, 0) / LIGHT.z);
    const at = from.xy - shift;
    return Vertex({
      position: cameras.toClip(stand(sheet, d.vec3f(at, 0.003 / depthOf(sheet)))),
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
      s > Sheet(sheets.$[pixel.sheet]).length
    );
  };
  const darken = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    const across = std.dpdx(pixel.uv);
    const down = std.dpdy(pixel.uv);
    const cover =
      dots(pixel.uv, across, down, 0.56, look.$.spacing, look.$.stipple) *
      printedAt(pixel.sheet, pixel.local.x, WINDOW.middle - pixel.local.y);
    return d.vec4f(std.mix(d.vec3f(1), INK, cover), 1);
  };

  const windowAt = (vertexIndex: number, instanceIndex: number, high: number) => {
    'use gpu';
    const at = (paper.cornerOf(vertexIndex, WINDOW_CELLS) - 0.5) * 2 * WINDOW.half;
    const spot = spotAt(instanceIndex, at.x, WINDOW.middle + at.y);
    return cameras.toClip(spot.position + spot.out * high);
  };

  const drawing: passes.Drawing = (pass) => {
    const cull = (cullMode: GPUCullMode): GPUPrimitiveState => ({
      topology: 'triangle-list',
      cullMode,
    });
    const mark = pass.pipeline({
      label: 'window',
      Vertex: Mask,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        return Mask({ position: windowAt(vertexIndex, instanceIndex, PROUD) });
      },
      ...unseen,
      depthStencil: {
        depthWriteEnabled: false,
        depthCompare: 'less-equal',
        ...stencil('always', 'replace'),
      },
      primitive: cull('back'),
    });
    const clear = pass.pipeline({
      label: 'window depth',
      Vertex: Mask,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        const at = windowAt(vertexIndex, instanceIndex, PROUD);
        return Mask({ position: d.vec4f(at.xy, at.w * 0.999999, at.w) });
      },
      ...unseen,
      depthStencil: { depthWriteEnabled: true, depthCompare: 'always', ...stencil('equal') },
      primitive: cull('back'),
    });
    const indexed = (shaders: Parameters<typeof pass.pipeline<typeof Vertex, d.v4f>>[0]) =>
      pass.pipeline({ interpolate: FLAT, ...shaders, Vertex }).withIndexBuffer(order);
    const inside = { ...LESS, ...stencil('equal') };
    const outside = { ...LESS, ...stencil('not-equal') };
    const shadow = { depthWriteEnabled: false, depthCompare: 'less-equal' } as const;

    const solids = indexed({
      label: 'solids',
      Vertex,
      at: body,
      pixelOf: shade,
      depthStencil: inside,
      primitive: cull('back'),
    });
    const outlines = indexed({
      label: 'outlines',
      Vertex,
      at: hull,
      pixelOf: outline,
      depthStencil: inside,
      primitive: cull('front'),
    });
    const shadows = indexed({
      label: 'shadows',
      Vertex,
      at: onStage,
      pixelOf: darken,
      blend: MULTIPLY,
      depthStencil: { ...shadow, ...stencil('equal') },
      primitive: cull('none'),
    });
    const outSolids = indexed({
      label: 'solids out of the paper',
      Vertex,
      at: body,
      pixelOf: shade,
      cutout: behind,
      depthStencil: outside,
      primitive: cull('back'),
    });
    const outOutlines = indexed({
      label: 'outlines out of the paper',
      Vertex,
      at: hull,
      pixelOf: outline,
      cutout: behind,
      depthStencil: outside,
      primitive: cull('front'),
    });
    const outShadows = indexed({
      label: 'shadows on the paper',
      Vertex,
      at: onPaper,
      pixelOf: darken,
      cutout: offPaper,
      blend: MULTIPLY,
      depthStencil: { ...shadow, ...stencil('not-equal') },
      primitive: cull('none'),
    });

    const draw = (into: TgpuRenderCommands, runs: readonly Run[], stage: boolean) => {
      for (const { form, first, count } of runs) {
        if (count === 0 || (form === forms.stage) !== stage) continue;
        into.drawIndexed(form.count, count, form.first, 0, first);
      }
    };
    const cells = WINDOW_CELLS.x * WINDOW_CELLS.y * 6;

    return {
      draw(into) {
        for (const sheet of order_) {
          if (!paper.shown[sheet]) continue;
          const runs = drawn[sheet]!;
          (into as TgpuRenderPass).setStencilReference(sheet + 1);
          into.setPipeline(mark);
          into.draw(cells, 1, 0, sheet);
          into.setPipeline(clear);
          into.draw(cells, 1, 0, sheet);
          into.setPipeline(solids);
          draw(into, runs, true);
          into.setPipeline(shadows);
          draw(into, runs, false);
          into.setPipeline(solids);
          draw(into, runs, false);
          into.setPipeline(outlines);
          draw(into, runs, false);
          if (paper.states[sheet * 8 + 4]! < 0.02) continue;
          into.setPipeline(outShadows);
          draw(into, runs, false);
          into.setPipeline(outSolids);
          draw(into, runs, false);
          into.setPipeline(outOutlines);
          draw(into, runs, false);
        }
      },
      initAsync: (compile = pipelines.compile) =>
        compile([mark, clear, solids, outlines, shadows, outSolids, outOutlines, outShadows]),
    };
  };

  /** The sheets from the farthest to the nearest, so a near window opens over what is behind. */
  let order_: readonly number[] = Array.from({ length: SHEETS }, (_, k) => k);
  let from = 0;

  return {
    drawing,
    look,
    pen,
    /** Starts a frame's pictures. */
    clear() {
      album.clear();
      from = 0;
    },
    /** Takes what the pen drew since the last picture as a sheet's. */
    take(sheet: number) {
      album.sort(from, drawn[sheet]!);
      from = album.count;
    },
    /** Uploads the pictures, to draw in the order of `farthest`. */
    flush(farthest: readonly number[]) {
      order_ = farthest;
      placedParts.write(album.sorted.buffer);
    },
  };
}

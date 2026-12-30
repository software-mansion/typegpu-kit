// Draws each sheet's picture into the window in its paper: the stencil keeps the room behind the
// print, and what reaches out of the paper is drawn over it

import { cameras, passes, pipelines } from '@typegpu/kit';
import { d, type TgpuRenderCommands, type TgpuRenderPass, type TgpuRoot } from 'typegpu';
import { createForms, STRIDE } from './forms.ts';
import { cornerOf, SHEETS, unshadowed, type Paper } from './paper.ts';
import { createPen, type Run } from './pen.ts';
import { behind, Corner, createSolids, Look, Part, Vertex } from './solids.ts';
import { WINDOW } from './ticket.ts';

const CAPACITY = 640;
/** Units the window's stencil stands in front of the paper, over the difference of their meshes. */
const PROUD = 0.0016;
const WINDOW_CELLS = d.vec2u(10, 56);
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

const cull = (cullMode: GPUCullMode): GPUPrimitiveState => ({
  topology: 'triangle-list',
  cullMode,
});
/** Draws the runs that `which` picks. */
const draw = (into: TgpuRenderCommands, runs: readonly Run[], which: (run: Run) => boolean) => {
  for (const run of runs) {
    if (run.count > 0 && which(run)) {
      into.drawIndexed(run.form.count, run.count, run.form.first, 0, run.first);
    }
  }
};

export function createDiorama(root: TgpuRoot, paper: Paper) {
  const { forms, vertices, indices } = createForms();
  const solid = root
    .createBuffer(d.arrayOf(Corner, vertices.length / STRIDE))
    .$usage('storage')
    .$name('corners');
  solid.write(vertices.buffer);
  const corners = solid.as('readonly');
  const order = root.createBuffer(d.arrayOf(d.u32, indices.length)).$usage('index');
  order.write(indices.buffer);
  const placedParts = root.createBuffer(d.arrayOf(Part, CAPACITY)).$usage('storage').$name('parts');
  const parts = placedParts.as('readonly');
  const look = root.createUniform(Look);
  const { body, hull, shade, outline, onStage, onPaper, offPaper, darken } = createSolids(paper, {
    corners,
    parts,
    look,
  });
  const album = createPen(forms, CAPACITY);
  const { pen } = album;
  const drawn = Array.from({ length: SHEETS }, () => album.runs());

  const windowAt = (vertexIndex: number, instanceIndex: number, high: number) => {
    'use gpu';
    const at = (cornerOf(vertexIndex, WINDOW_CELLS) - 0.5) * 2 * WINDOW.half;
    const spot = paper.spotAt(instanceIndex, at.x, WINDOW.middle + at.y);
    return cameras.toClip(spot.position + spot.out * high);
  };

  const isStage = (run: Run) => run.form === forms.stage;
  const stands = (run: Run) => run.form !== forms.stage;

  const drawing: passes.Drawing = (scene) => {
    const pass = scene.pipe(unshadowed);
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

    const cells = WINDOW_CELLS.x * WINDOW_CELLS.y * 6;

    return {
      draw(into) {
        for (const sheet of farthestFirst) {
          if (!paper.shown[sheet]) continue;
          const runs = drawn[sheet]!;
          (into as TgpuRenderPass).setStencilReference(sheet + 1);
          into.setPipeline(mark);
          into.draw(cells, 1, 0, sheet);
          into.setPipeline(clear);
          into.draw(cells, 1, 0, sheet);
          into.setPipeline(solids);
          draw(into, runs, isStage);
          into.setPipeline(shadows);
          draw(into, runs, stands);
          into.setPipeline(solids);
          draw(into, runs, stands);
          into.setPipeline(outlines);
          draw(into, runs, stands);
          if (paper.states[sheet * 8 + 4]! < 0.02) continue;
          into.setPipeline(outShadows);
          draw(into, runs, stands);
          into.setPipeline(outSolids);
          draw(into, runs, stands);
          into.setPipeline(outOutlines);
          draw(into, runs, stands);
        }
      },
      initAsync: (compile = pipelines.compile) =>
        compile([mark, clear, solids, outlines, shadows, outSolids, outOutlines, outShadows]),
    };
  };

  /** The sheets from the farthest to the nearest, so a near window opens over what is behind. */
  let farthestFirst: readonly number[] = Array.from({ length: SHEETS }, (_, k) => k);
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
      farthestFirst = farthest;
      placedParts.write(album.sorted.buffer);
    },
  };
}

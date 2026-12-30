// The page every part of the scene shares: its size, its grid and which way it leans

import { d, std, type TgpuRoot } from 'typegpu';
import type { Layout, Point } from './layout.ts';

/** Water cells along the page's longer side. */
export const GRID = 832;
/** Most cells a page has: a wide one's 832 x 520. */
export const CELLS = GRID * 528;
/** Texels of the relief along the page's longer side. */
export const TEXELS = 2048;
/** How thick the page is, in units. */
export const THICK = 0.075;
/** How far the page leans back by itself: its slope from its top to its foot. */
export const SLOPE = 0.065;

/**
 * The page. `size` is in units and `cells` in water cells. `cell` is a cell's side in units and
 * `texel` a relief texel's. `lean` is how much the ground rises in height along x and y.
 */
export const Sheet = d.struct({
  size: d.vec2f,
  cells: d.vec2i,
  cell: d.f32,
  texel: d.f32,
  lean: d.vec2f,
  time: d.f32,
  dt: d.f32,
});

export function createSheet(root: TgpuRoot) {
  const uniform = root.createUniform(Sheet);
  const value = { size: [1.6, 1] as Point, cells: [GRID, 520] as Point, cell: 1, texel: 1 };

  return {
    uniform,
    value,
    fit({ size }: Layout) {
      const longer = Math.max(...size);
      value.size = size;
      value.cell = longer / GRID;
      value.texel = longer / TEXELS;
      value.cells = [Math.round(size[0] / value.cell), Math.round(size[1] / value.cell)];
      uniform.patch({
        size: d.vec2f(...size),
        cells: d.vec2i(...value.cells),
        cell: value.cell,
        texel: value.texel,
      });
    },
    /** Tips the page: `x` and `y` are how much it falls to the right and to the foot. */
    move(x: number, y: number, time: number, dt: number) {
      uniform.patch({ lean: d.vec2f(-x, -y), time, dt });
    },
    /** Where a page point lies in a texture of `side` texels that covers the longer side. */
    uv: (at: d.v2f) => {
      'use gpu';
      return at / std.max(uniform.$.size.x, uniform.$.size.y);
    },
    index: (cell: d.v2i) => {
      'use gpu';
      return cell.y * uniform.$.cells.x + cell.x;
    },
  };
}

export type SheetState = ReturnType<typeof createSheet>;

// The surface the solved points stand for: a cubic spline sheet at twice their grid, with normals

import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { createPoints, eachPoint, kernel, type Points } from './grid.ts';
import { DRAWN, POINTS, SHEET } from './layout.ts';

const { columns: COLUMNS, rows: ROWS, gap: GAP } = SHEET;
const DRAWN_POINTS = DRAWN.columns * DRAWN.rows;

/** Weights of a uniform cubic B-spline's four points, a share t past the second, and their slopes. */
const weightsAt = (t: number) => {
  'use gpu';
  const s = 1 - t;
  return d.vec4f(s * s * s, 4 - 3 * t * t * (1 + s), 4 - 3 * s * s * (1 + t), t * t * t) / 6;
};
const slopesAt = (t: number) => {
  'use gpu';
  const s = 1 - t;
  return d.vec4f(-s * s, t * (3 * t - 4), s * (4 - 3 * s), t * t) * 0.5;
};

/** Draws a smooth surface through the points `at`. */
export function createSurface(root: TgpuRoot, at: Points) {
  const Surface = d.arrayOf(d.vec4f, DRAWN_POINTS);
  const position = root.createBuffer(Surface).$usage('storage').$name('sheet drawn');
  const normal = root.createBuffer(Surface).$usage('storage').$name('sheet normal');
  const drawn = position.as('mutable');
  const facing = normal.as('mutable');
  const calm = createPoints(root, 'sheet calm');

  /** Irons out ripples a single thread wide, which the solver leaves and no eye should see. */
  const press = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const column = d.i32(gid.x % COLUMNS);
    const row = d.i32(std.intdiv(gid.x, COLUMNS));
    // At a hem the two neighbours along it are all there is
    const across = std.min(column, COLUMNS - 1 - column, 1);
    const along = std.min(row, ROWS - 1 - row, 1);
    let sum = d.vec3f();
    for (let j = -1; j <= 1; j++) {
      for (let i = -1; i <= 1; i++) {
        const weight = d.f32((2 - std.abs(i)) * (2 - std.abs(j))) / 16;
        sum += at.$[(row + j * along) * COLUMNS + column + i * across].xyz * weight;
      }
    }
    calm.$[gid.x] = d.vec4f(sum, 1);
  });

  /** A point of the solver's grid, which goes on straight past the hems. */
  const pointAt = (column: number, row: number) => {
    'use gpu';
    const c = std.clamp(column, 0, COLUMNS - 1);
    const r = std.clamp(row, 0, ROWS - 1);
    const p = calm.$[r * COLUMNS + c].xyz;
    if (c === column && r === row) return d.vec3f(p);
    return p * 2 - calm.$[(2 * r - row) * COLUMNS + 2 * c - column].xyz;
  };

  /**
   * Draws a cubic spline surface through the sheet, and takes its normals in xyz, with how deep
   * in a fold each point lies in w.
   */
  const iron = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= DRAWN_POINTS) return;
    const fine = d.vec2i(d.i32(gid.x % DRAWN.columns), d.i32(std.intdiv(gid.x, DRAWN.columns)));
    const base = d.vec2i(fine.x >> 1, fine.y >> 1);
    const share = d.vec2f(fine - base * 2) * 0.5;
    const wx = weightsAt(share.x);
    const wy = weightsAt(share.y);
    const sx = slopesAt(share.x);
    const sy = slopesAt(share.y);
    let p = d.vec3f();
    let across = d.vec3f();
    let along = d.vec3f();
    for (let j = 0; j < 4; j++) {
      for (let i = 0; i < 4; i++) {
        const q = pointAt(base.x + i - 1, base.y + j - 1);
        p += q * (wx[i] * wy[j]);
        across += q * (sx[i] * wy[j]);
        along += q * (wx[i] * sy[j]);
      }
    }
    const n = std.cross(across, along);
    const unit = n / std.max(std.length(n), 1e-7);
    const far = 4;
    const ring =
      pointAt(std.max(base.x - far, 0), base.y) +
      pointAt(std.min(base.x + far, COLUMNS - 1), base.y) +
      pointAt(base.x, std.max(base.y - far, 0)) +
      pointAt(base.x, std.min(base.y + far, ROWS - 1));
    const hollow = std.dot(ring * 0.25 - p, unit) / (GAP * d.f32(far));
    drawn.$[gid.x] = d.vec4f(p, 1);
    facing.$[gid.x] = d.vec4f(unit, hollow);
  });

  const stages = [kernel(root, press), kernel(root, iron, DRAWN_POINTS)];
  return {
    position,
    normal,
    record(pass: TgpuComputePass) {
      for (const stage of stages) stage(pass);
    },
  };
}

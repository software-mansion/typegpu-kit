// The ground as it is drawn: a height at every corner of every cell, which eases to what the land
// asks for, so painting it lifts and lowers everything on it. Roads and streets smooth the ground
// they lie on, as cuttings and banks do. Water has a height of its own there

import { pipelines } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { LARGEST, STEPS, type Grid } from './grid.ts';
import { WET, type Ground } from './land.ts';
import { roadsOf, SIDES } from './rules.ts';
import type { Display } from './shown.ts';

const CORNERS = (LARGEST + 1) * (LARGEST + 1);
/** How fast the ground and the water come to where they should be, in shares a second. */
const EASE_RATE = 6;
/** Seconds until the ground is as good as there. */
export const EASES = 2.4;
/** How much of its height a corner takes from those around it, by a road and in a town. */
const GRADED = { road: 0.86, town: 0.7 };
/** How far a causeway stands out of the water. */
const CAUSEWAY_RISE = 0.16;
/** How far the banks of a river go under where it meets a lake. */
const MOUTH = 0.24;
/** How far below the ground water waits where there is none. */
const DRY = 0.6;
const RIM = 0.06;

export type Relief = ReturnType<typeof createRelief>;

export function createRelief(root: TgpuRoot, grid: Grid, land: Ground, display: Display) {
  /** Height, height a frame before, warmth and water level. */
  const corners = root.createBuffer(d.arrayOf(d.vec4f, CORNERS)).$usage('storage').$name('corners');
  const eased = root.createBuffer(d.arrayOf(d.vec4f, CORNERS)).$usage('storage').$name('eased');
  /** How much the ground rises along x and z at each corner, so that light runs smoothly over cells. */
  const slopes = root.createBuffer(d.arrayOf(d.vec2f, CORNERS)).$usage('storage').$name('slopes');
  const reading = corners.as('readonly');
  const { shown } = display;

  /** The index of a corner, or of the nearest one on the map. */
  const indexOf = (at: d.v2i) => {
    'use gpu';
    const c = std.clamp(at, d.vec2i(0), d.vec2i(d.i32(grid.now.$.size)));
    return d.u32(c.y) * (grid.now.$.size + 1) + d.u32(c.x);
  };
  const cornerAt = (at: d.v2i) => {
    'use gpu';
    return d.vec4f(reading.$[indexOf(at)]);
  };

  /** What the corners hold, across a cell: `share` runs from 0 to 1 along x and z. */
  const surfaceIn = (cell: d.v2i, share: d.v2f) => {
    'use gpu';
    const near = std.mix(cornerAt(cell), cornerAt(cell + d.vec2i(1, 0)), share.x);
    const far = std.mix(cornerAt(cell + d.vec2i(0, 1)), cornerAt(cell + d.vec2i(1, 1)), share.x);
    return std.mix(near, far, share.y);
  };
  /** The same at a point of the world. */
  const surfaceAt = (world: d.v2f) => {
    'use gpu';
    const size = d.f32(grid.now.$.size);
    const at = std.clamp(grid.cellsAt(world), d.vec2f(0), d.vec2f(size));
    const cell = std.min(std.floor(at), d.vec2f(size - 1));
    return surfaceIn(d.vec2i(cell), at - cell);
  };
  const leaning = slopes.as('readonly');
  /** How much the ground rises along x and z across a cell, without the steps from cell to cell. */
  const leanIn = (cell: d.v2i, share: d.v2f) => {
    'use gpu';
    const near = std.mix(
      leaning.$[indexOf(cell)],
      leaning.$[indexOf(cell + d.vec2i(1, 0))],
      share.x,
    );
    const far = std.mix(
      leaning.$[indexOf(cell + d.vec2i(0, 1))],
      leaning.$[indexOf(cell + d.vec2i(1, 1))],
      share.x,
    );
    return std.mix(near, far, share.y);
  };
  /** How steep a cell's ground is across its middle, in tiles of height a tile. */
  const steepIn = (cell: d.v2i) => {
    'use gpu';
    return std.length(leanIn(cell, d.vec2f(0.5)));
  };

  const placeOf = (i: number) => {
    'use gpu';
    const along = grid.now.$.size + 1;
    return d.vec2i(d.i32(i % along), d.i32(std.intdiv(i, along)));
  };

  const easing = eased.as('mutable');
  const settle = grid.kernel(
    'ease relief',
    (i) => {
      'use gpu';
      const at = placeOf(i);
      const was = reading.$[i];

      let height = d.f32(0);
      let warmth = d.f32(0);
      let count = d.f32(0);
      let graded = d.f32(0);
      let paved = false;
      let flows = false;
      // How high water stands at the corner, and within two cells
      let tide = d.f32(-1e6);
      let nearby = d.f32(-1e6);
      for (let y = -2; y <= 1; y++) {
        for (let x = -2; x <= 1; x++) {
          const cell = at + d.vec2i(x, y);
          if (!grid.inside(cell)) continue;
          const j = grid.indexOf(cell);
          const site = land.sites.$[j];
          const wet = (site.kind & WET) !== 0;
          if (wet) nearby = std.max(nearby, site.level);
          if (x < -1 || x > 0 || y < -1 || y > 0) continue;
          if (wet) tide = std.max(tide, site.level);
          const road = roadsOf(shown.$[j].next & 255) !== 0;
          const town = std.smoothstep(0.1, 0.5, shown.$[j].site.town) * GRADED.town;
          graded = std.max(graded, std.select(town, GRADED.road, road));
          paved = paved || road;
          flows = flows || site.rivers !== 0;
          // A river runs level over the small hollows in its way
          height += std.select(land.land.$[j].height, site.level, site.rivers !== 0 && !wet);
          warmth += land.land.$[j].warmth;
          count += 1;
        }
      }
      height /= count;
      warmth /= count;

      let around = d.f32(0);
      for (let side = d.u32(0); side < SIDES; side++) {
        // Over a lake's water rather than its bed, which would pull a road on the shore under
        const beside = cornerAt(at + STEPS.$[side]);
        around += std.max(beside.x, beside.w) * 0.25;
      }
      let target = std.mix(height, around, graded);
      if (paved) target = std.max(target, tide + CAUSEWAY_RISE);
      else if (flows && tide > -1e5) target = std.min(target, tide - MOUTH);
      const share = 1 - std.exp(-grid.now.$.dt * EASE_RATE);
      // Water reaches under the ground around it, but never over a rim and down the other side
      let level = target - DRY;
      if (tide > -1e5) level = tide;
      else if (nearby > -1e5) level = std.min(nearby, target - RIM);
      easing.$[i] = d.vec4f(
        std.mix(was.x, target, share),
        was.x,
        std.mix(was.z, warmth, share),
        std.mix(was.w, level, share),
      );
    },
    { more: 1 },
  );

  const settled = eased.as('readonly');
  const writing = corners.as('mutable');
  const tilting = slopes.as('mutable');
  const settledAt = (at: d.v2i) => {
    'use gpu';
    return settled.$[indexOf(at)].x;
  };
  const commit = grid.kernel(
    'keep relief',
    (i) => {
      'use gpu';
      const at = placeOf(i);
      // Sobel's weights, which keep a ridge that runs across the cells from turning into teeth
      let lean = d.vec2f();
      for (let k = -1; k <= 1; k++) {
        const weight = d.f32(2 - std.abs(k)) / 8;
        const across = settledAt(at + d.vec2i(1, k)) - settledAt(at + d.vec2i(-1, k));
        const down = settledAt(at + d.vec2i(k, 1)) - settledAt(at + d.vec2i(k, -1));
        lean += d.vec2f(across, down) * weight;
      }
      tilting.$[i] = d.vec2f(lean);
      writing.$[i] = d.vec4f(settled.$[i]);
    },
    { more: 1 },
  );

  return {
    buffer: corners,
    cornerAt,
    surfaceIn,
    surfaceAt,
    steepIn,
    leanIn,

    initAsync: () => pipelines.compile([settle, commit]),

    /** Eases every corner on by a frame. */
    step(pass: TgpuComputePass) {
      settle.run(pass);
      commit.run(pass);
    },

    reset: () => corners.clear(),
    destroy() {
      for (const made of [corners, eased, slopes]) made.destroy();
    },
  };
}

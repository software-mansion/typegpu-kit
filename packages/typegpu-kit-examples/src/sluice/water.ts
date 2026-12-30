// The water: virtual pipes between neighbouring cells of the page, after O'Brien and Hodgins, in the
// compute form of Mei, Decaudin and Hu's erosion. Each face between two cells keeps its flow, and no
// cell lets out more than it holds, so water is conserved, runs downhill, levels in hollows and
// spills at the lowest lip. Pucks stand in the bed as dams

import { d, std, type TgpuComputePass, type TgpuMutable, type TgpuRoot } from 'typegpu';
import { MOST, ROWS, TOP } from './layout.ts';
import { gridKernel, outlineOf, type Stone } from './stone.ts';

/** Water steps in one tick of the scene's clock, an even number since depths change places. */
export const SUBSTEPS = 20;
export const TICK = 1 / 60;
const STEP = TICK / SUBSTEPS;
/**
 * Gravity times the square of a step, over a cell. A wave crosses √(PULL · depth) cells a step,
 * which has to stay under √½, so water deeper than `CAP` pushes no harder.
 */
const PULL = 1.8;
const CAP = 0.24;
/** Most of its water that a cell lets go in a step. */
const YIELD = 0.85;
/** Flow kept from step to step, and the depth at which the bed holds back half of it. */
const GLIDE = 0.996;
const CLING = 0.0008;
/** Depth that uncut stone drinks in a second, so that what runs over a full channel stays near it. */
const DRINK = 0.3;
/** Depth a dry bed takes in a second, and the share it takes of what stands on it. */
const SOAK = 0.0075;
const SEEP = 0.05;
/** How far a puck rises over the bed, in the way of the water. */
const DAM = 0.34;

const Commands = d.struct({
  /** The paddles in the toggles' lips: middle, half width, and how far each is shut. */
  paddles: d.arrayOf(d.vec4f, ROWS),
  /** Where each puck stands, its radius, and the half height of the board it slides across. */
  pucks: d.arrayOf(d.vec4f, ROWS),
  /** How thirsty each row is, from 1 while it is fed. */
  thirst: d.arrayOf(d.vec4f, ROWS + 1),
  /** Where the pointer pours, its radius, and the depth it adds a second. */
  pour: d.vec4f,
  /** Height the reservoir is kept at over its stone, and the share of the header that floods. */
  level: d.f32,
  flood: d.f32,
});

/** Lowest bed, for the drop around the slab. */
const VOID = -1;

/** What a face carries from the cell on its low side, limited by the one it leaves. */
const carried = (flowing: number, from: number, into: number) => {
  'use gpu';
  return std.max(flowing, 0) * from + std.min(flowing, 0) * into;
};

/** The flow through the face between two cells a step later, from their beds and depths. */
const pushed = (flowing: number, from: d.v2f, into: d.v2f) => {
  'use gpu';
  const levels = d.vec2f(from.x + from.y, into.x + into.y);
  // Water stands in the face as deep as it clears both beds
  const held = std.max(levels.x, levels.y) - std.max(from.x, into.x);
  if (held <= 0) {
    return d.f32();
  }
  const calm = 1 - 0.03 * std.smoothstep(0.16, 0.34, held);
  const next = flowing + (levels.x - levels.y) * PULL * std.min(held, CAP);
  return (next * GLIDE * calm * held) / (held + CLING);
};

export function createWater(root: TgpuRoot, stone: Stone) {
  const { page, rock } = stone;
  const controls = root.createUniform(Commands);
  const cells = d.arrayOf(d.f32, MOST.cells);
  const bed = root.createMutable(cells);
  const depth = root.createMutable(cells);
  /** Depth that crosses a cell's right and lower face in a step, below 0 the other way. */
  const flow = root.createMutable(d.arrayOf(d.vec2f, MOST.cells));
  /** Share of what wants to leave each cell that it holds. */
  const shares = root.createMutable(cells);
  /** Depths a step later, which every other step reads. */
  const later = root.createMutable(cells);

  const indexOf = (at: d.v2i) => {
    'use gpu';
    return d.u32(at.y) * page.$.grid.x + d.u32(at.x);
  };
  const inside = (at: d.v2i) => {
    'use gpu';
    const grid = d.vec2i(page.$.grid);
    return at.x >= 0 && at.y >= 0 && at.x < grid.x && at.y < grid.y;
  };

  /** Lays the bed: the stone, with the pucks standing in it. */
  const lay = gridKernel(function lay({ gid }) {
    'use gpu';
    const at = d.vec2i(gid.xy);
    if (!inside(at)) {
      return;
    }
    const p = (d.vec2f(gid.xy) + 0.5) / page.$.cells;
    const i = indexOf(at);
    let height = rock.$[i].x;
    let dam = d.f32();
    for (let k = 0; k < ROWS; k++) {
      const puck = controls.$.pucks[k]!;
      const away = std.distance(p, puck.xy) - puck.z;
      const board = std.abs(p - puck.xy) - d.vec2f(0.05, puck.w);
      dam = std.max(dam, std.smoothstep(0.03, 0, std.min(away, std.max(board.x, board.y))));
    }
    for (let k = 0; k < ROWS; k++) {
      const paddle = controls.$.paddles[k]!;
      const away = std.abs(p - paddle.xy) - d.vec2f(paddle.z, 0.05);
      dam = std.max(dam, std.step(std.max(away.x, away.y), 0) * paddle.w * 1.5);
    }
    height += dam * DAM;
    // The outermost cells drain, so that water leaves over every edge alike
    if (outlineOf(p, page.$.size) > -1 / page.$.cells) {
      height = VOID;
    }
    bed.$[i] = height;
  });

  const flowAt = (at: d.v2i) => {
    'use gpu';
    if (!inside(at)) {
      return d.vec2f();
    }
    return d.vec2f(flow.$[indexOf(at)]);
  };
  const shareAt = (at: d.v2i) => {
    'use gpu';
    if (!inside(at)) {
      return d.f32(1);
    }
    return shares.$[indexOf(at)];
  };

  /** The three kernels of a step that reads depths from `now` and writes them to `next`. */
  const stepping = (now: TgpuMutable<typeof cells>, next: TgpuMutable<typeof cells>) => {
    const bedAt = (at: d.v2i) => {
      'use gpu';
      if (!inside(at)) {
        return d.vec2f(VOID, 0);
      }
      const i = indexOf(at);
      return d.vec2f(bed.$[i], now.$[i]);
    };

    const push = gridKernel(function push({ gid }) {
      'use gpu';
      const at = d.vec2i(gid.xy);
      if (!inside(at)) {
        return;
      }
      const i = indexOf(at);
      const here = bedAt(at);
      flow.$[i] = d.vec2f(
        pushed(flow.$[i].x, here, bedAt(at + d.vec2i(1, 0))),
        pushed(flow.$[i].y, here, bedAt(at + d.vec2i(0, 1))),
      );
    });

    const limit = gridKernel(function limit({ gid }) {
      'use gpu';
      const at = d.vec2i(gid.xy);
      if (!inside(at)) {
        return;
      }
      const i = indexOf(at);
      const own = flow.$[i];
      const left = flowAt(at + d.vec2i(-1, 0)).x;
      const above = flowAt(at + d.vec2i(0, -1)).y;
      const out = std.max(own.x, 0) + std.max(own.y, 0) - std.min(left, 0) - std.min(above, 0);
      shares.$[i] = std.min(1, (YIELD * now.$[i]) / std.max(out, 1e-6));
    });

    const move = gridKernel(function move({ gid }) {
      'use gpu';
      const at = d.vec2i(gid.xy);
      if (!inside(at)) {
        return;
      }
      const i = indexOf(at);
      if (bed.$[i] < 0) {
        next.$[i] = 0;
        return;
      }
      const p = (d.vec2f(gid.xy) + 0.5) / page.$.cells;
      const mine = shares.$[i];
      const left = at + d.vec2i(-1, 0);
      const above = at + d.vec2i(0, -1);
      const own = flow.$[i];
      let held = now.$[i];
      held += carried(flowAt(left).x, shareAt(left), mine);
      held += carried(flowAt(above).y, shareAt(above), mine);
      held -= carried(own.x, mine, shareAt(at + d.vec2i(1, 0)));
      held -= carried(own.y, mine, shareAt(at + d.vec2i(0, 1)));

      // The reservoir: springs in the title's stone hold its level, and flood the whole header
      if (p.y < page.$.header - 0.1) {
        const spring = std.max(std.step(bed.$[i], TOP - 0.09), controls.$.flood);
        held += (std.max(0, TOP + controls.$.level - bed.$[i]) - held) * 0.05 * spring;
      }
      const pour = controls.$.pour;
      held += pour.w * STEP * std.smoothstep(pour.z, pour.z * 0.4, std.distance(p, pour.xy));

      const row = std.clamp(std.floor((p.y - page.$.header) / page.$.row), -1, ROWS - 1);
      const thirst = controls.$.thirst[d.u32(row + 1)]!.x;
      held -= (SOAK + SEEP * held) * thirst * STEP;
      held -= DRINK * rock.$[i].z * (1 - controls.$.flood) * STEP;
      next.$[i] = std.max(0, held);
    });

    return [push, limit, move].map((compute) => root.createComputePipeline({ compute }));
  };

  const rinse = gridKernel(function rinse({ gid }) {
    'use gpu';
    const at = d.vec2i(gid.xy);
    if (!inside(at)) {
      return;
    }
    depth.$[indexOf(at)] = 0;
    flow.$[indexOf(at)] = d.vec2f();
  });

  const [laying, rinsing] = [lay, rinse].map((compute) => root.createComputePipeline({ compute }));
  const steps = [...stepping(depth, later), ...stepping(later, depth)];
  let groups: readonly [number, number] = [1, 1];

  return {
    controls,
    bed,
    depth,
    flow,
    indexOf,
    inside,
    /** Fits the kernels to a page of `columns` by `rows` cells. */
    fit(columns: number, rows: number) {
      groups = [Math.ceil(columns / 8), Math.ceil(rows / 8)];
    },
    get groups() {
      return groups;
    },
    /** Empties the page. */
    clear(pass: TgpuComputePass) {
      rinsing!.with(pass).dispatchWorkgroups(...groups);
    },
    /** Runs one tick, in a compute pass you opened. */
    step(pass: TgpuComputePass) {
      laying!.with(pass).dispatchWorkgroups(...groups);
      for (let i = 0; i < SUBSTEPS; i += 2) {
        for (const kernel of steps) kernel.with(pass).dispatchWorkgroups(...groups);
      }
    },
  };
}

export type Water = ReturnType<typeof createWater>;

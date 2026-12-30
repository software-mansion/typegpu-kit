// Water on the relief: virtual pipes between neighbouring cells, which never lose a drop, so only
// rain, the bar's end and `dry` change how much there is; and ground the current carries along

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { BASIN, CELL, cellAt, courseAt, DAM, DEPTH, GRID, LENGTH, outside } from './relief.ts';

/** Seconds of a fixed step, and the substeps that keep the fastest wave within a cell. */
export const STEP = 1 / 60;
const SUBSTEPS = 8;
const DT = STEP / SUBSTEPS;
const GRAVITY = 24;
/**
 * Water deeper than this pushes no harder. It bounds how fast a wave runs, and so keeps the pipes
 * stable: 16 × GRAVITY × HEAVIEST × (DT / CELL)² stays below 4.
 */
const HEAVIEST = 0.17;
/** Drag in deep water, and what a thin film adds, over its depth. */
const DRAG = { deep: 0.55, film: 0.022 };
/** Below this depth a cell is dry. */
const DRY = 1e-5;
/** What a current of speed 1 carries, how fast it digs and drops, and how far from the old ground. */
const SOIL = { carry: 0.05, dig: 0.5, drop: 1.4, deepest: 0.05, highest: 0.03 };
/** Columns and rows measured. */
export const BINS = { x: 256, z: 72 } as const;
/** Logs that can stand in the water. */
export const LOGS = 6;
const COUNT = GRID.x * GRID.z;
const WORKGROUP = [16, 8] as const;

export const Edits = d.struct({
  /** Rain: middle x and z, radius, and metres of water a second. */
  rain: d.arrayOf(d.vec4f, 2),
  /** A stroke of the spade, from xy to zw. */
  dig: d.vec4f,
  /** Radius of the spade and metres it takes a step. */
  spade: d.vec2f,
  /** A slap on the water, as a height it presses with: middle x and z, radius and metres. */
  push: d.vec4f,
  /** Shares a step takes: ground back to where it was, water into thin air. */
  heal: d.f32,
  dry: d.f32,
});

const Log = d.struct({ start: d.vec4f, end: d.vec4f });

/** Fixed: the river at x columns and the last bend at z rows. */
const Gauge = d.arrayOf(d.vec4f, BINS.x + BINS.z);

const indexOf = (column: number, row: number) => {
  'use gpu';
  return d.u32(row) * GRID.x + d.u32(column);
};

/** Whether water may enter a cell. */
const open = (column: number, row: number) => {
  'use gpu';
  const at = cellAt(d.f32(column), d.f32(row));
  return outside(at.x, at.y) < 0;
};

/** The mouth, where the river leaves the bar. */
const mouth = (at: d.v2f) => {
  'use gpu';
  return at.y > DEPTH / 2 - CELL * 4 && std.abs(at.x - DAM.x) < 0.34;
};

export function createWater(root: TgpuRoot, heights: Float32Array, map: Uint8Array) {
  const Cells = d.arrayOf(d.vec4f, COUNT);
  /** Each cell's ground with what stands on it, water depth, carried soil and wetness. */
  const cells = [root.createMutable(Cells), root.createMutable(Cells)] as const;
  /** Water leaving a cell towards -x, +x, -z and +z, in square units a second. */
  const flux = root.createMutable(Cells);
  const base = root.createReadonly(d.arrayOf(d.f32, COUNT), heights);
  /** How high the logs stand above the ground. */
  const blocked = root.createMutable(d.arrayOf(d.f32, COUNT));
  const gauge = root.createMutable(Gauge);
  const edits = root.createUniform(Edits);
  const logs = root.createUniform(d.arrayOf(Log, LOGS));

  const texture = () =>
    root
      .createTexture({ size: [GRID.x, GRID.z], format: 'rgba16float' })
      .$usage('storage', 'sampled');
  const textures = { level: texture(), slope: texture(), flow: texture() };
  const chart = root
    .createTexture({ size: [GRID.x, GRID.z], format: 'rgba8unorm' })
    .$usage('sampled');
  chart.write(map as Uint8Array<ArrayBuffer>);

  const store = {
    level: textures.level.createView(d.textureStorage2d('rgba16float', 'write-only')),
    slope: textures.slope.createView(d.textureStorage2d('rgba16float', 'write-only')),
    flow: textures.flow.createView(d.textureStorage2d('rgba16float', 'write-only')),
  };

  /** How hard a slap presses on a cell, as metres of water. */
  const pressed = (column: number, row: number) => {
    'use gpu';
    const push = edits.$.push;
    if (push.w === 0) {
      return d.f32(0);
    }
    const off = std.length(cellAt(d.f32(column), d.f32(row)) - push.xy) / push.z;
    return push.w * std.exp(-off * off * 2.5);
  };

  const substep = (from: (typeof cells)[number], to: (typeof cells)[number]) => {
    /** What leaves towards a neighbour: driven by the slope of the surface, slowed by the bed. */
    const pipe = (column: number, row: number, here: d.v4f, before: number, press: number) => {
      'use gpu';
      if (!open(column, row)) {
        return d.f32(0);
      }
      const there = from.$[indexOf(column, row)];
      const surface = here.x + here.y;
      const beyond = there.x + there.y;
      const deep = std.clamp(std.max(surface, beyond) - std.max(here.x, there.x), 0, HEAVIEST);
      const driven =
        before + ((DT * GRAVITY) / CELL) * deep * (surface + press - beyond - pressed(column, row));
      return std.max(driven, 0) / (1 + DT * (DRAG.deep + DRAG.film / (deep + 0.002)));
    };

    const leave = tgpu.computeFn({
      workgroupSize: [...WORKGROUP],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= GRID.x || gid.y >= GRID.z) {
        return;
      }
      const i = gid.y * GRID.x + gid.x;
      const here = d.vec4f(from.$[i]);
      if (here.y < DRY) {
        flux.$[i] = d.vec4f();
        return;
      }
      const column = d.i32(gid.x);
      const row = d.i32(gid.y);
      const before = d.vec4f(flux.$[i]);
      const press = pressed(column, row);
      const out = d.vec4f(
        pipe(column - 1, row, here, before.x, press),
        pipe(column + 1, row, here, before.y, press),
        pipe(column, row - 1, here, before.z, press),
        pipe(column, row + 1, here, before.w, press),
      );
      // No cell gives more than it holds
      const total = (out.x + out.y + out.z + out.w) * (DT / CELL);
      // Drying the bar for a new river stops the old one
      const dried = std.select(d.f32(1), 1 - edits.$.dry / SUBSTEPS, edits.$.dry > 0.02);
      flux.$[i] = out * (dried * std.min(1, here.y / std.max(total, 1e-9)));
    });

    /** Water in from a neighbour and the soil in it. */
    const enter = (column: number, row: number, side: number) => {
      'use gpu';
      if (column < 0 || row < 0 || column >= GRID.x || row >= GRID.z) {
        return d.vec2f();
      }
      const i = indexOf(column, row);
      const out = flux.$[i];
      let water = out.x;
      if (side === 1) {
        water = out.y;
      }
      if (side === 2) {
        water = out.z;
      }
      if (side === 3) {
        water = out.w;
      }
      const there = from.$[i];
      return d.vec2f(water, water * (there.z / std.max(there.y, 1e-4)));
    };

    const arrive = tgpu.computeFn({
      workgroupSize: [...WORKGROUP],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= GRID.x || gid.y >= GRID.z) {
        return;
      }
      const i = gid.y * GRID.x + gid.x;
      const column = d.i32(gid.x);
      const row = d.i32(gid.y);
      const here = d.vec4f(from.$[i]);
      const out = flux.$[i];
      const share = DT / CELL;
      const gone = (out.x + out.y + out.z + out.w) * share;
      const come =
        (enter(column - 1, row, 1) +
          enter(column + 1, row, 0) +
          enter(column, row - 1, 3) +
          enter(column, row + 1, 2)) *
        share;
      const kept = 1 - std.min(gone / std.max(here.y, 1e-4), 1);
      const at = cellAt(d.f32(gid.x), d.f32(gid.y));
      const water = std.max(here.y + come.x - gone, 0) * std.select(d.f32(1), 0.6, mouth(at));
      const soil = (here.z * kept + come.y) * std.select(d.f32(1), 0.4, mouth(at));
      to.$[i] = d.vec4f(here.x, water, soil, here.w);
    });

    return [
      root.createComputePipeline({ compute: leave }),
      root.createComputePipeline({ compute: arrive }),
    ];
  };

  /** How fast the water in a cell moves. */
  const velocityAt = (column: number, row: number, deep: number) => {
    'use gpu';
    const out = flux.$[indexOf(column, row)];
    const west = flux.$[indexOf(std.max(column - 1, 0), row)].y;
    const east = flux.$[indexOf(std.min(column + 1, GRID.x - 1), row)].x;
    const north = flux.$[indexOf(column, std.max(row - 1, 0))].w;
    const south = flux.$[indexOf(column, std.min(row + 1, GRID.z - 1))].z;
    const through = d.vec2f(west - out.x + out.y - east, north - out.z + out.w - south) * 0.5;
    return through / std.max(deep, 0.02);
  };

  const [now] = cells;

  /** The highest the logs stand over a place, and the mud packed between them. */
  const timber = (at: d.v2f, ground: number) => {
    'use gpu';
    let top = d.f32(0);
    if (std.distance(at, d.vec2f(DAM.x, DAM.z)) > 1) {
      return top;
    }
    for (const k of tgpu.unroll(std.range(LOGS))) {
      const log = logs.$[k];
      const along = log.end.xz - log.start.xz;
      const t = std.saturate(
        std.dot(at - log.start.xz, along) / std.max(std.dot(along, along), 1e-6),
      );
      const middle = std.mix(log.start.xyz, log.end.xyz, t);
      const off = std.length(at - middle.xz) / log.start.w;
      if (log.end.w > 0 && off < 1) {
        top = std.max(top, (middle.y + log.start.w * std.sqrt(1 - off * off) - ground) * log.end.w);
      }
    }
    return top;
  };

  const edit = tgpu.computeFn({
    workgroupSize: [...WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= GRID.x || gid.y >= GRID.z) {
      return;
    }
    const i = gid.y * GRID.x + gid.x;
    const at = cellAt(d.f32(gid.x), d.f32(gid.y));
    const cell = d.vec4f(now.$[i]);
    let stood = d.f32(blocked.$[i]);
    let ground = cell.x - stood;
    let water = d.f32(cell.y);
    let soil = d.f32(cell.z);

    for (const k of tgpu.unroll([0, 1])) {
      const rain = edits.$.rain[k];
      const off = std.length(at - rain.xy) / std.max(rain.z, 1e-3);
      water += rain.w * STEP * std.saturate(1 - off * off);
    }
    // The spade throws what it takes up beside the trench
    const stroke = edits.$.dig.zw - edits.$.dig.xy;
    const t = std.saturate(
      std.dot(at - edits.$.dig.xy, stroke) / std.max(std.dot(stroke, stroke), 1e-6),
    );
    const from = std.length(at - edits.$.dig.xy - stroke * t) / edits.$.spade.x;
    const trench =
      std.smoothstep(1, 0.35, from) - std.smoothstep(0.5, 0, std.abs(from - 1.35)) * 0.09;
    // Deep enough to cut through the dam's walls, and a ditch everywhere else
    const deepest = std.mix(d.f32(0.24), 0.5, std.smoothstep(BASIN - 0.5, BASIN - 0.25, at.x));
    const lowest = std.max(base.$[i] - deepest, 0.14);
    const heaped = std.max(base.$[i] + 0.05, ground);
    const dug = std.clamp(ground - edits.$.spade.y * trench, std.min(ground, lowest), heaped);
    // Earth dug under water clouds it
    soil += std.max(ground - dug, 0) * std.min(water, 0.1);
    ground = dug;

    // A current digs until it carries all it can, and sets down what it can't
    const speed = std.length(velocityAt(d.i32(gid.x), d.i32(gid.y), water));
    const room = std.smoothstep(0.004, 0.03, water);
    const able = SOIL.carry * std.min(speed, 3) * std.min(water, 0.15) * room;
    if (able > soil) {
      const left = std.max(ground - (base.$[i] - SOIL.deepest), 0);
      const taken = std.min((able - soil) * SOIL.dig * STEP * 10, left * 0.05);
      ground -= taken;
      soil += taken;
    } else {
      const space = std.max(base.$[i] + SOIL.highest - ground, 0);
      const down = std.min((soil - able) * std.min(SOIL.drop * STEP, 1), space * 0.1);
      ground += down;
      soil -= down;
    }

    ground = std.mix(ground, base.$[i], edits.$.heal);
    water = water * (1 - edits.$.dry);
    soil = soil * (1 - edits.$.dry);
    let wet = std.max(cell.w - STEP * 0.09 - edits.$.heal * 0.5, 0);
    if (water > 0.0025) {
      wet = d.f32(1);
    }

    stood = std.mix(stood, timber(at, ground), 0.55);
    blocked.$[i] = stood;
    now.$[i] = d.vec4f(ground + stood, water, soil, wet);
  });

  /** Pictures of the state that shaders can filter. */
  const derive = tgpu.computeFn({
    workgroupSize: [...WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= GRID.x || gid.y >= GRID.z) {
      return;
    }
    const column = d.i32(gid.x);
    const row = d.i32(gid.y);
    const i = gid.y * GRID.x + gid.x;
    const here = now.$[i];
    const surface = here.x + here.y;
    // The logs are drawn as logs, so the ground is shown without them
    const bare = here.x - blocked.$[i];

    let ground = d.vec2f();
    let water = d.vec2f();
    let mean = d.f32(0);
    let weight = d.f32(0);
    for (const k of tgpu.unroll([0, 1, 2, 3])) {
      const step = [d.vec2i(-1, 0), d.vec2i(1, 0), d.vec2i(0, -1), d.vec2i(0, 1)][k];
      const c = std.clamp(column + step.x, 0, GRID.x - 1);
      const r = std.clamp(row + step.y, 0, GRID.z - 1);
      const beside = indexOf(c, r);
      const there = now.$[beside];
      ground += d.vec2f(step) * (there.x - blocked.$[beside]);
      // A dry neighbour lies level, so the shore doesn't tilt the water
      const level = std.select(surface, there.x + there.y, there.y > 0.0015);
      water += d.vec2f(step) * level;
      if (there.y > 0.0015) {
        mean += there.x + there.y;
        weight += 1;
      }
    }
    // Next to water, dry ground knows the level that would cover it
    const reach = std.select(
      here.y,
      mean / std.max(weight, 1) - here.x,
      here.y < 0.0015 && weight > 0,
    );

    // What the neighbourhood hides of the sky
    let hidden = d.f32(0);
    for (const k of tgpu.unroll(std.range(12))) {
      const angle = k * 2.399963;
      const out = 3 + k * 2.6;
      const c = std.clamp(column + d.i32(Math.cos(angle) * out), 0, GRID.x - 1);
      const r = std.clamp(row + d.i32(Math.sin(angle) * out), 0, GRID.z - 1);
      const there = now.$[indexOf(c, r)];
      hidden += std.saturate((there.x + there.y - surface) / (out * CELL));
    }

    const velocity = velocityAt(column, row, here.y);
    std.textureStore(store.level.$, gid.xy, d.vec4f(bare, reach, here.w, std.exp(hidden * -0.22)));
    std.textureStore(store.slope.$, gid.xy, d.vec4f(ground, water) / (2 * CELL));
    std.textureStore(
      store.flow.$,
      gid.xy,
      d.vec4f(velocity, here.z / std.max(here.y, 0.01), base.$[i] - bare),
    );
  });

  /** Water passing each column of the bar, and each row of the last bend, a second. */
  const measure = tgpu.computeFn({
    workgroupSize: [16],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    let passing = d.f32(0);
    if (gid.x < BINS.x) {
      const column = gid.x * d.u32(GRID.x / BINS.x) + 1;
      for (let row = d.u32(0); row < GRID.z; row++) {
        const i = row * GRID.x + column;
        passing += (flux.$[i].y - flux.$[i + 1].x) * CELL;
      }
      const at = cellAt(d.f32(column), d.f32(0));
      const middle = d.u32((courseAt(at.x) + DEPTH / 2) / CELL);
      const river = now.$[middle * GRID.x + column];
      gauge.$[gid.x] = d.vec4f(passing, river.y, river.x + river.y, 0);
      return;
    }
    if (gid.x < BINS.x + BINS.z) {
      const row = (gid.x - BINS.x) * d.u32(GRID.z / BINS.z) + 1;
      const middle = d.u32((DAM.x + LENGTH / 2) / CELL);
      for (let k = d.u32(0); k < 144; k++) {
        const i = row * GRID.x + middle - 72 + k;
        passing += (flux.$[i].w - flux.$[i + GRID.x].z) * CELL;
      }
      const river = now.$[row * GRID.x + middle];
      gauge.$[gid.x] = d.vec4f(passing, river.y, river.x + river.y, 0);
    }
  });

  /** Fills the bed as far as `x` for a scene that opens with the river on its way. */
  const start = root.createUniform(d.f32, -9);
  const pour = tgpu.computeFn({
    workgroupSize: [...WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= GRID.x || gid.y >= GRID.z) {
      return;
    }
    const i = gid.y * GRID.x + gid.x;
    const at = cellAt(d.f32(gid.x), d.f32(gid.y));
    const off = std.abs(at.y - courseAt(at.x)) / 0.2;
    const filled = at.x < start.$ && off < 1;
    const water = std.select(d.f32(0), 0.115 * (1 - off * off), filled);
    now.$[i] = d.vec4f(base.$[i], water, 0, std.select(d.f32(0), 1, water > 0.002));
    flux.$[i] = d.vec4f(0, water * 2.1, 0, 0);
    blocked.$[i] = 0;
  });

  const both = [...substep(cells[0], cells[1]), ...substep(cells[1], cells[0])];
  const editing = root.createComputePipeline({ compute: edit });
  const deriving = root.createComputePipeline({ compute: derive });
  const measuring = root.createComputePipeline({ compute: measure });
  const pouring = root.createComputePipeline({ compute: pour });

  const over = (pass: TgpuComputePass, pipeline: typeof editing) => {
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(Math.ceil(GRID.x / WORKGROUP[0]), Math.ceil(GRID.z / WORKGROUP[1]));
  };

  return {
    cells: cells[0],
    blocked,
    textures,
    chart,
    edits,
    logs,
    gauge,

    /** Puts the ground back, with water in the bed as far as `x`. */
    reset(pass: TgpuComputePass, x: number) {
      start.write(x);
      over(pass, pouring);
    },

    step(pass: TgpuComputePass) {
      over(pass, editing);
      for (let k = 0; k < SUBSTEPS / 2; k++) {
        for (const pipeline of both) over(pass, pipeline);
      }
    },

    /** Prepares what the frame draws and what the CPU reads back. */
    finish(pass: TgpuComputePass) {
      over(pass, deriving);
      pass.setPipeline(measuring);
      pass.dispatchWorkgroups(Math.ceil((BINS.x + BINS.z) / 16));
    },
  };
}

export type Water = ReturnType<typeof createWater>;

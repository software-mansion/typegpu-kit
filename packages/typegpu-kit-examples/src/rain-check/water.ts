import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot } from 'typegpu';
import { dropAt, indexOf, inPage, placeOf, TICK, uvOf, Weather } from './cells.ts';
import { groundAt } from './ground.ts';
import { CELL, CELLS, PAGE } from './week.ts';

const COUNT = CELLS.x * CELLS.z;
const WG = 8;

/** Water steps in a tick. Even, so that the flow ends a tick in the buffer it began in. */
const STEPS = 6;
const DT = TICK / STEPS;

/** The model is small, so water falls faster in it than at life size. */
const GRAVITY = 13;
/** Waves get no faster below this depth, which keeps a step from outrunning a cell. */
const DEEPEST = 0.32;
/** Drag on thin films, and on everything. */
const DRAG = 0.16;
const CALM = 0.45;
/** What is left of the flow after a step, while it storms and once the lake settles. */
const LOSS = { storm: 0.999, still: 0.9935 };
/** The fastest speed a cell reports, in day columns a second. */
const TOP_SPEED = 4;
/** Below this a cell counts as dry. */
export const DRY = 0.0015;
const FINGER = 0.2;
/** What the waterfall remembers of the front edge: its columns, and how many ticks. */
export const EDGE = { columns: CELLS.x / 2, ages: 64 } as const;

type Flow = TgpuMutable<d.WgslArray<d.Vec4f>>;

/**
 * What stands on a cell: how far it raises the bed, how hard it presses on the water, and the
 * height above which it hides the water, or below 0 the depth under which it does.
 */
export type Standing = (at: d.v2f) => d.v3f;

/** What the bodies read of the water at a point. */
export const Reading = d.struct({
  /** Height of the water's surface, or of the bed where it is dry. */
  level: d.f32,
  depth: d.f32,
  /** How far the bed is raised above the page by what stands there. */
  raised: d.f32,
  /** Head that something floating presses down with there. */
  pressed: d.f32,
  velocity: d.vec2f,
});

/**
 * Water on the page with virtual pipes: every cell pushes water to its four neighbours by the
 * difference in head, never more than it holds, so none is lost or made. What floats presses on
 * the head of the cells under it, which is how a meeting displaces water and makes a wake.
 */
export function createWater(
  root: TgpuRoot,
  standing: Standing,
  /** The meeting in the hand, or below 0: then the finger leaves the water alone. */
  held: () => number,
) {
  const weather = root.createUniform(Weather);
  /** Depth of each cell, and how much it rose in the last step. */
  const depth = root.createMutable(d.arrayOf(d.vec2f, COUNT));
  /** Outflow of each cell towards -x, +x, -z and +z, per unit of its edge. */
  const flows = [0, 1].map(() => root.createMutable(d.arrayOf(d.vec4f, COUNT)));
  const flow = flows[0]!;
  /**
   * Bed height, the head pressed onto it, the height it is hidden above and the rain on it, in
   * height a second, refreshed once a tick.
   */
  const bed = root.createMutable(d.arrayOf(d.vec4f, COUNT));

  /** Height, depth and speed of what went over the front edge, a row for each of the last ticks. */
  const edges = root.createBuffer(d.arrayOf(d.vec4f, EDGE.columns * EDGE.ages)).$usage('storage');
  const edge = edges.as('mutable');
  const edgeSeen = edges.as('readonly');
  /** The row of the last tick. */
  const turns = root.createBuffer(d.u32).$usage('storage');
  const turn = turns.as('mutable');
  const turnSeen = turns.as('readonly');

  const size = [CELLS.x, CELLS.z] as [number, number];
  const texture = () =>
    root.createTexture({ size, format: 'rgba16float' }).$usage('sampled', 'storage');
  /** Surface height, depth and the surface's slope in x and z. */
  const surface = texture();
  /** Foam, wetness, caustic light and speed, and what they were a tick ago. */
  const trace = texture();
  const last = texture();
  const store = d.textureStorage2d('rgba16float', 'write-only');
  const surfaceOut = surface.createView(store);
  const traceOut = trace.createView(store);
  const lastOut = last.createView(store);
  const surfaceView = surface.createView();
  const traceView = trace.createView();
  const lastView = last.createView();
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const each = tgpu.computeFn({
    workgroupSize: [WG, WG],
    in: { gid: d.builtin.globalInvocationId },
  });
  const groups = [Math.ceil(CELLS.x / WG), Math.ceil(CELLS.z / WG)] as const;

  /** Rain on a cell, in height a second. */
  const rainOn = (cell: d.v2i, at: d.v2f) => {
    'use gpu';
    const wind = weather.$;
    const spread = std.length(at - wind.at) / std.max(wind.radius, 0.01);
    const under = std.smoothstep(1.15, 0.55, spread);
    if (wind.rain * under <= 0) {
      return d.f32(0);
    }
    const area = Math.PI * 0.72 * wind.radius * wind.radius;
    return (wind.rain / area) * under * dropAt(cell, wind.seconds);
  };

  const lay = each(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    if (!inPage(cell)) {
      return;
    }
    const at = placeOf(cell);
    const stands = standing(at);
    bed.$[indexOf(cell)] = d.vec4f(
      groundAt(at, weather.$.open) + stands.x,
      stands.yz,
      rainOn(cell, at),
    );
  });

  /** The flow from a cell towards one neighbour after a step. */
  const pushed = (from: d.v4f, to: d.v4f, before: number) => {
    'use gpu';
    // Water stands as deep between the two as the higher surface over the higher bed
    const between = std.max(from.x + from.z, to.x + to.z) - std.max(from.x, to.x);
    if (between <= 0) {
      return d.f32(0);
    }
    const drop = from.x + from.y + from.z + from.w - (to.x + to.y + to.z + to.w);
    const flowing = before + ((DT * GRAVITY) / CELL) * std.min(between, DEEPEST) * drop;
    return std.max(
      (flowing * std.mix(LOSS.storm, LOSS.still, weather.$.still)) /
        (1 + (DT * DRAG) / (between + 0.002)),
      0,
    );
  };

  /** Bed, load and depth of a cell, and the head its rising adds, which calms the finest waves. */
  const columnAt = (cell: d.v2i) => {
    'use gpu';
    const i = indexOf(cell);
    const now = depth.$[i];
    return d.vec4f(bed.$[i].xy, now.x, now.y * CALM);
  };

  /** Pushes water from the flow in one buffer to the flow in the other. */
  const pushing = (from: Flow, to: Flow) =>
    each(({ gid }) => {
      'use gpu';
      const cell = d.vec2i(gid.xy);
      if (!inPage(cell)) {
        return;
      }
      const i = indexOf(cell);
      const here = columnAt(cell);
      // What crosses an edge is one flow, not one each way
      const before = d.vec4f(from.$[i]);
      let out = d.vec4f();
      if (cell.x > 0) {
        out.x = pushed(here, columnAt(cell - d.vec2i(1, 0)), before.x - from.$[i - 1].y);
      }
      if (cell.x < CELLS.x - 1) {
        out.y = pushed(here, columnAt(cell + d.vec2i(1, 0)), before.y - from.$[i + 1].x);
      }
      if (cell.y > 0) {
        out.z = pushed(here, columnAt(cell - d.vec2i(0, 1)), before.z - from.$[i - CELLS.x].w);
      }
      if (cell.y < CELLS.z - 1) {
        out.w = pushed(here, columnAt(cell + d.vec2i(0, 1)), before.w - from.$[i + CELLS.x].z);
      } else {
        // Over the front edge there is nothing to push back
        out.w = pushed(here, d.vec4f(here.x - 0.3, 0, 0, 0), before.w);
      }

      // The finger drags the water along
      const wind = weather.$;
      const reach = std.length(placeOf(cell) - wind.finger) / FINGER;
      if (reach < 1 && held() < 0) {
        const shove = wind.push * ((1 - reach) * here.z * DT * 8);
        // The rim on three sides stays shut
        const shut = d.vec4f(
          std.step(1, d.f32(cell.x)),
          std.step(d.f32(cell.x), CELLS.x - 2),
          std.step(1, d.f32(cell.y)),
          1,
        );
        out += std.max(d.vec4f(-shove.x, shove.x, -shove.y, shove.y), d.vec4f()) * shut;
      }

      const leaving = (out.x + out.y + out.z + out.w) * DT * CELL;
      const holds = here.z * CELL * CELL;
      to.$[i] = out * std.min(holds / std.max(leaving, 1e-9), 1);
    });

  const settling = (now: Flow) =>
    each(({ gid }) => {
      'use gpu';
      const cell = d.vec2i(gid.xy);
      if (!inPage(cell)) {
        return;
      }
      const i = indexOf(cell);
      const out = now.$[i];
      let gained = -(out.x + out.y + out.z + out.w);
      if (cell.x > 0) {
        gained += now.$[i - 1].y;
      }
      if (cell.x < CELLS.x - 1) {
        gained += now.$[i + 1].x;
      }
      if (cell.y > 0) {
        gained += now.$[i - CELLS.x].w;
      }
      if (cell.y < CELLS.z - 1) {
        gained += now.$[i + CELLS.x].z;
      }

      const wind = weather.$;
      const at = placeOf(cell);
      let falls = bed.$[i].w;
      const reach = std.length(at - wind.finger) / FINGER;
      if (held() < 0) {
        falls += (wind.pour / (Math.PI * FINGER * FINGER * 0.5)) * std.saturate(1 - reach * reach);
      }

      const before = depth.$[i].x;
      const after = std.max(before + (gained * DT) / CELL + (falls - wind.drying) * DT, 0);
      depth.$[i] = d.vec2f(after, (gained * DT) / CELL);
    });

  /** Mean velocity of the water in a cell. */
  const velocityOf = (cell: d.v2i) => {
    'use gpu';
    const i = indexOf(cell);
    const out = flow.$[i];
    let through = d.vec2f(out.y - out.x, out.w - out.z);
    if (cell.x > 0) {
      through.x += flow.$[i - 1].y;
    }
    if (cell.x < CELLS.x - 1) {
      through.x -= flow.$[i + 1].x;
    }
    if (cell.y > 0) {
      through.y += flow.$[i - CELLS.x].w;
    }
    if (cell.y < CELLS.z - 1) {
      through.y -= flow.$[i + CELLS.x].z;
    }
    const velocity = through / (2 * std.max(depth.$[i].x, 0.004));
    const speed = std.length(velocity);
    return velocity * (std.min(speed, TOP_SPEED) / std.max(speed, 1e-5));
  };

  /** Surface height as drawn: a dry cell takes the bed's. */
  const headAt = (cell: d.v2i) => {
    'use gpu';
    const inside = std.clamp(cell, d.vec2i(), d.vec2i(CELLS.x - 1, CELLS.z - 1));
    const column = columnAt(inside);
    return d.vec2f(column.x + column.y + column.z, column.z);
  };

  /** Head of a neighbour for slopes: a dry or raised one counts as level with this cell. */
  const levelOr = (cell: d.v2i, here: number) => {
    'use gpu';
    const there = headAt(cell);
    const level = std.select(here, there.x, there.y > DRY);
    return std.clamp(level, here - 0.05, here + 0.05);
  };

  const skin = each(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    if (!inPage(cell)) {
      return;
    }
    const here = headAt(cell);
    const left = levelOr(cell - d.vec2i(1, 0), here.x);
    const right = levelOr(cell + d.vec2i(1, 0), here.x);
    const back = levelOr(cell - d.vec2i(0, 1), here.x);
    const front = levelOr(cell + d.vec2i(0, 1), here.x);
    const slope = d.vec2f(right - left, front - back) / (2 * CELL);
    const above = bed.$[indexOf(cell)].z;
    const shown = here.y * std.select(std.step(here.x, above), std.step(-above, here.y), above < 0);
    std.textureStore(surfaceOut.$, cell, d.vec4f(here.x, shown, slope));

    const velocity = velocityOf(cell);
    const speed = std.length(velocity) * std.smoothstep(DRY, 0.02, here.y);
    const at = placeOf(cell);
    const from = uvOf(at - velocity * TICK);
    const carried = std.textureSampleLevel(lastView.$, smooth.$, from, 0);
    const rested = std.textureSampleLevel(lastView.$, smooth.$, uvOf(at), 0);

    const curl = left + right + back + front - 4 * here.x;
    // Water that runs steeply or meets water breaks white
    const breaking =
      std.smoothstep(0.3, 1, std.length(slope)) * std.smoothstep(0.6, 1.8, speed) +
      std.smoothstep(1.7, 3.4, speed) * 0.5;
    const ragged = 0.55 + 0.9 * std.abs(perlin2d.sample(at * 9 + weather.$.seconds * 0.7));
    const foam = std.saturate(carried.x * 0.965 - 0.0015 + breaking * 0.11 * ragged);

    const damp = std.select(rested.y - TICK * 0.055, 1, here.y > 0.004);
    // Light gathers under crests and thins under troughs
    const focus = std.clamp(
      1 / std.max(1 + (curl / (CELL * CELL)) * std.min(here.y, 0.4) * 0.5, 0.25),
      0.4,
      3.2,
    );
    // Nothing gathers light in the shade of what floats
    const shaded = std.select(focus, d.f32(0.75), bed.$[indexOf(cell)].y > 0.01);
    const light = std.mix(rested.z, shaded, 0.4);
    std.textureStore(
      traceOut.$,
      cell,
      d.vec4f(foam * std.smoothstep(0.01, 0.05, here.y), std.max(damp, 0), light, speed),
    );
  });

  const keep = each(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    if (inPage(cell)) {
      std.textureStore(lastOut.$, cell, std.textureLoad(traceView.$, cell, 0));
    }
  });

  /** Turns to the next row of what went over the front edge. */
  const turnOver = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    turn.$ = (turn.$ + 1) % EDGE.ages;
  });
  const spill = tgpu.computeFn({
    workgroupSize: [16],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= EDGE.columns) {
      return;
    }
    let sum = d.vec3f();
    for (let k = -2; k <= 2; k++) {
      const x = std.clamp(d.i32(gid.x) * 2 + k, 0, CELLS.x - 1);
      const cell = d.vec2i(x, CELLS.z - 2);
      const here = headAt(cell);
      sum += d.vec3f(here, std.length(velocityOf(cell)));
    }
    edge.$[turn.$ * EDGE.columns + gid.x] = d.vec4f(sum / 5, 0);
  });

  const kernels = {
    turnOver: root.createComputePipeline({ compute: turnOver }),
    spill: root.createComputePipeline({ compute: spill }),
    lay: root.createComputePipeline({ compute: lay }),
    skin: root.createComputePipeline({ compute: skin }),
    keep: root.createComputePipeline({ compute: keep }),
  };
  const steps = flows.map((before, i) => {
    const next = flows[1 - i]!;
    return {
      push: root.createComputePipeline({ compute: pushing(before, next).$name('push') }),
      settle: root.createComputePipeline({ compute: settling(next).$name('settle') }),
    };
  });
  const run = (pass: TgpuComputePass, pipeline: typeof kernels.lay) =>
    pipeline.with(pass).dispatchWorkgroups(...groups);

  return {
    weather,
    /** Steps the water one tick over what stands on the page. */
    step(pass: TgpuComputePass) {
      run(pass, kernels.lay);
      for (let i = 0; i < STEPS; i++) {
        run(pass, steps[i % 2]!.push);
        run(pass, steps[i % 2]!.settle);
      }
    },
    /** Shapes the surface that is drawn, and carries its foam and damp along. */
    shape(pass: TgpuComputePass) {
      run(pass, kernels.skin);
      run(pass, kernels.keep);
      kernels.turnOver.with(pass).dispatchWorkgroups(1);
      kernels.spill.with(pass).dispatchWorkgroups(Math.ceil(EDGE.columns / 16));
    },
    /** Reads the water at a point of the page, from a kernel. */
    read: (at: d.v2f) => {
      'use gpu';
      const cell = d.vec2i(std.floor((at + d.vec2f(PAGE.width / 2, PAGE.depth / 2)) / CELL));
      const inside = std.clamp(cell, d.vec2i(), d.vec2i(CELLS.x - 1, CELLS.z - 1));
      const column = columnAt(inside);
      return Reading({
        level: column.x + column.y + column.z,
        depth: column.z,
        raised: column.x - groundAt(placeOf(inside), weather.$.open),
        pressed: column.y,
        velocity: velocityOf(inside),
      });
    },
    /** Surface height, depth and slope at a point of the page. */
    surfaceAt: (at: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(surfaceView.$, smooth.$, uvOf(at), 0);
    },
    /** Height, depth and speed at a column of the front edge, some ticks ago, from a vertex stage. */
    edgeAt: (column: number, ago: number) => {
      'use gpu';
      const row = (turnSeen.$ + EDGE.ages - std.min(ago, EDGE.ages - 1)) % EDGE.ages;
      return edgeSeen.$[row * EDGE.columns + std.min(column, EDGE.columns - 1)].xyz;
    },
    /** Foam, wetness, caustic light and speed at a point of the page. */
    traceAt: (at: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(traceView.$, smooth.$, uvOf(at), 0);
    },
  };
}

export type Water = ReturnType<typeof createWater>;

import { perlin2d } from '@typegpu/noise';
import {
  d,
  std,
  tgpu,
  type TgpuComputePass,
  type TgpuComputePipeline,
  type TgpuMutable,
  type TgpuRoot,
} from 'typegpu';
import { Face, FACES, reliefAt, roughAt, type Faces } from './relief.ts';

/** The square of table simulated around each face, in the face's units, and its left back corner. */
export const SPAN = 2.7;
export const CORNER = d.vec2f(-1.35, -1.08);
/** Seconds of one step, and the flow steps inside it. */
export const STEP = 1 / 60;
const SUBSTEPS = 4;
const DT = STEP / SUBSTEPS;
/**
 * Seconds ahead that flow answers to, which works as viscosity. With `s` the squared wave speed in
 * cells a substep times 8, steps stay stable while `s (1 + 2 AHEAD / DT)` is below 4: 3.8 here.
 */
const AHEAD = DT * 0.45;
const WORKGROUP = 8;

const GRAVITY = 4.2;
/** Depth above which a deeper pipe carries no more, which bounds the fastest wave. */
const PIPE = 0.075;
/** Drag per second on any flow, and what thin films add. */
const DRAG = { deep: 0.45, film: 0.0035 };
/** Depth that dry and wet ground hold before water starts to run, which gathers it in rivulets. */
const HOLD = { dry: 0.003, wet: 0.0012, table: 0.014 };
/** Depth lost each second: by films, by everything on the table, and by everything in the sun. */
const LOSS = { film: 0.0007, table: 0.003, sun: 0.004 };
/** The most that water carves, how fast, and how fast the ground heals. */
const CARVE = { most: 0.01, rate: 0.3, heal: 0.12 };

export const Weather = d.struct({
  /** From 0 to 1, how strongly the sun dries. */
  sun: d.f32,
  /** Seconds simulated. */
  time: d.f32,
});

/** What water left behind in a cell. */
const Trace = d.struct({ wet: d.f32, foam: d.f32, carved: d.f32, spare: d.f32 });

/**
 * Water on the faces, as virtual pipes: every cell pushes flow into its four neighbours by the
 * difference of their surfaces, never more than it holds, so none is made or lost on the way.
 */
export function createWater(root: TgpuRoot, faces: Faces, cells: number) {
  const CELLS = cells;
  const cell = SPAN / CELLS;
  const total = CELLS * CELLS * FACES;
  const weather = root.createUniform(Weather);
  const ground = root.createMutable(d.arrayOf(d.f32, total));
  const water = root.createMutable(d.arrayOf(d.f32, total));
  /** Flow out of each cell to the right, the left, the chin and the forehead, in depth a second. */
  const flows = [0, 1].map(() => root.createMutable(d.arrayOf(d.vec4f, total)));
  /** How fast each cell's surface rises, in depth a second. */
  const rising = root.createMutable(d.arrayOf(d.f32, total));
  /** The flow a kernel reads: the last one, or the one just written. */
  const before = tgpu.slot<TgpuMutable<d.WgslArray<d.Vec4f>>>();
  const after = tgpu.slot<TgpuMutable<d.WgslArray<d.Vec4f>>>();
  const traces = root.createMutable(d.arrayOf(Trace, total));
  const page = () =>
    root
      .createTexture({ size: [CELLS * FACES, CELLS], format: 'rgba16float' })
      .$usage('storage', 'sampled');
  /** Ground height, water depth, wetness and foam. */
  const skin = page();
  /** The slopes of the ground and of the surface on it. */
  const slopes = page();
  /** Water's velocity, open sky, and how the surface curves. */
  const drift = page();
  /** What the ground is painted with: eye, mouth, brow, and washed sand. */
  const marks = root
    .createTexture({ size: [CELLS * FACES, CELLS], format: 'rgba8unorm' })
    .$usage('storage', 'sampled');
  const marksOut = marks.createView(d.textureStorage2d('rgba8unorm'));
  const skinOut = skin.createView(d.textureStorage2d('rgba16float'));
  const slopesOut = slopes.createView(d.textureStorage2d('rgba16float'));
  const driftOut = drift.createView(d.textureStorage2d('rgba16float'));
  const noise = perlin2d.staticCache({ root, size: d.vec2u(128, 128) });

  const each = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  });
  const indexOf = (at: d.v2i, tile: number) => {
    'use gpu';
    const inside = std.clamp(at, d.vec2i(), d.vec2i(CELLS - 1));
    return d.u32(inside.x) + CELLS * (d.u32(inside.y) + CELLS * d.u32(tile));
  };
  const placeOf = (at: d.v2i) => {
    'use gpu';
    return CORNER + (d.vec2f(at) + 0.5) * cell;
  };
  const within = (at: d.v2i) => {
    'use gpu';
    return at.x >= 0 && at.y >= 0 && at.x < CELLS && at.y < CELLS;
  };

  /** Shapes the ground to each face's mood, less what water carved. */
  const shape = each(({ gid }) => {
    'use gpu';
    const at = d.vec2i(gid.xy);
    const i = indexOf(at, gid.z);
    const p = placeOf(at);
    let height = d.f32(0);
    if (std.dot(p, p) < 1) {
      const relief = reliefAt(p, Face(faces.$[gid.z]!));
      height = relief.height + roughAt(p) - traces.$[i]!.carved;
      const beach = std.smoothstep(0.075, 0.03, std.abs(relief.lip - 0.015) + roughAt(p * 3));
      const sand = std.max(beach * 0.85, relief.track * 0.55);
      std.textureStore(
        marksOut.$,
        d.vec2i(at.x + d.i32(gid.z * CELLS), at.y),
        d.vec4f(relief.eye, relief.mouth, relief.brow, sand),
      );
    }
    ground.$[i] = height;
  });

  /** What a cell clings to before the rest of its water runs. */
  const holdOf = (i: number) => {
    'use gpu';
    const film = std.mix(HOLD.dry, HOLD.wet, traces.$[i]!.wet);
    return std.select(film, HOLD.table, ground.$[i]! <= 0);
  };

  /**
   * Pushes water through each side of a cell. Both cells on a side reach the same net flow from
   * the same numbers, and the one it leaves keeps it.
   */
  const push = each(({ gid }) => {
    'use gpu';
    const at = d.vec2i(gid.xy);
    const i = indexOf(at, gid.z);
    const depth = water.$[i]!;
    // Pushing against where a surface is heading calms ripples as short as a cell
    const surface = ground.$[i]! + depth + rising.$[i]! * AHEAD;
    const loose = std.max(depth - holdOf(i), 0);
    const old = d.vec4f(before.$[i]!);

    const out = d.vec4f();
    for (const k of tgpu.unroll([0, 1, 2, 3])) {
      const way = [d.vec2i(1, 0), d.vec2i(-1, 0), d.vec2i(0, 1), d.vec2i(0, -1)][k]!;
      const back = [1, 0, 3, 2][k]!;
      const there = at + way;
      // The table ends in a drop
      let level = d.f32(-1);
      let carried = loose;
      let coming = d.f32(0);
      if (within(there)) {
        const j = indexOf(there, gid.z);
        level = ground.$[j]! + water.$[j]! + rising.$[j]! * AHEAD;
        coming = before.$[j]![back]!;
        if (level > surface) {
          carried = std.max(water.$[j]! - holdOf(j), 0);
        }
      }
      const pull = (DT * GRAVITY * std.min(carried, PIPE)) / (cell * cell);
      const drag = std.exp(-DT * (DRAG.deep + DRAG.film / (carried + 0.0012)));
      out[k] = std.max((old[k]! - coming) * drag + pull * (surface - level), 0);
    }
    const leaving = (out.x + out.y + out.z + out.w) * DT;
    after.$[i] = out * std.min(1, loose / std.max(leaving, 1e-9));
  });

  const flowOf = (at: d.v2i, tile: number) => {
    'use gpu';
    if (!within(at)) return d.vec4f();
    return d.vec4f(after.$[indexOf(at, tile)]!);
  };

  /** Adds what arrives and takes what leaves. */
  const settle = each(({ gid }) => {
    'use gpu';
    const at = d.vec2i(gid.xy);
    const i = indexOf(at, gid.z);
    const out = after.$[i]!;
    const arriving =
      flowOf(at - d.vec2i(1, 0), gid.z).x +
      flowOf(at + d.vec2i(1, 0), gid.z).y +
      flowOf(at - d.vec2i(0, 1), gid.z).z +
      flowOf(at + d.vec2i(0, 1), gid.z).w;
    const leaving = out.x + out.y + out.z + out.w;
    rising.$[i] = arriving - leaving;
    water.$[i] = std.max(water.$[i] + (arriving - leaving) * DT, 0);
  });

  /** Dries, wets, carves and writes what the drawings read. */
  const weave = each(({ gid }) => {
    'use gpu';
    const at = d.vec2i(gid.xy);
    const i = indexOf(at, gid.z);
    const bed = ground.$[i];
    const onTable = bed <= 0;
    let depth = water.$[i];
    const trace = Trace(traces.$[i]);

    const right = d.vec2i(1, 0);
    const down = d.vec2i(0, 1);
    const west = flowOf(at - right, gid.z);
    const east = flowOf(at + right, gid.z);
    const north = flowOf(at - down, gid.z);
    const south = flowOf(at + down, gid.z);
    const out = after.$[i]!;
    const through =
      d.vec2f(west.x - out.y + out.x - east.y, north.z - out.w + out.z - south.w) * (cell / 2);
    const velocity = through / (depth + 0.003);
    const speed = std.length(velocity);

    const sun = weather.$.sun;
    const film = 1 - std.smoothstep(0.002, 0.006, depth);
    depth -=
      STEP *
      (LOSS.film * film +
        (LOSS.table + depth * 0.6) * std.select(d.f32(0), 1, onTable) +
        LOSS.sun * sun * film);
    depth = std.max(depth, 0);
    water.$[i] = depth;

    const covered = std.smoothstep(0.0006, 0.002, depth);
    trace.wet = std.max(trace.wet - STEP * (0.12 + sun * 0.4), covered);
    const churn = std.smoothstep(0.35, 1.1, speed) * std.smoothstep(0.0015, 0.006, depth) * covered;
    trace.foam = std.max(trace.foam * std.exp(-STEP * 1.8), churn);
    const biting = std.smoothstep(0.15, 0.8, speed) * covered * std.select(d.f32(1), 0, onTable);
    const around =
      traces.$[indexOf(at - right, gid.z)]!.carved +
      traces.$[indexOf(at + right, gid.z)]!.carved +
      traces.$[indexOf(at - down, gid.z)]!.carved +
      traces.$[indexOf(at + down, gid.z)]!.carved;
    trace.carved = std.clamp(
      std.mix(trace.carved, around / 4, 0.5) +
        STEP * (biting * CARVE.rate * 0.05 - CARVE.heal * CARVE.most * (1 - covered)),
      0,
      CARVE.most,
    );
    traces.$[i] = Trace(trace);

    const l = indexOf(at - right, gid.z);
    const r = indexOf(at + right, gid.z);
    const u = indexOf(at - down, gid.z);
    const b = indexOf(at + down, gid.z);
    const beds = d.vec4f(ground.$[l], ground.$[r], ground.$[u], ground.$[b]);
    const depths = d.vec4f(water.$[l], water.$[r], water.$[u], water.$[b]);
    // The teeth a cell leaves along a steep shore are smoothed away, for the eye alone
    const drops = std.select(d.vec4f(depth), depths, std.gt(depths, d.vec4f(0.0012)));
    if (depth > 0.0012) {
      depth = std.mix(depth, std.dot(drops, d.vec4f(0.25)), 0.6);
    }
    const surface = bed + depth;
    // Dry ground beside water keeps its shore flat, instead of climbing the bank
    const level = std.select(d.vec4f(surface), beds + depths, std.gt(depths, d.vec4f(0.0012)));
    const texel = d.vec2i(at.x + d.i32(gid.z * CELLS), at.y);
    std.textureStore(skinOut.$, texel, d.vec4f(bed, depth, trace.wet, trace.foam));
    std.textureStore(
      slopesOut.$,
      texel,
      d.vec4f(
        d.vec2f(beds.y - beds.x, beds.w - beds.z) / (2 * cell),
        d.vec2f(level.y - level.x, level.w - level.z) / (2 * cell),
      ),
    );

    // The share of the sky that higher ground around hides
    let hidden = d.f32(0);
    for (let k = d.u32(0); k < 12; k++) {
      const turn = d.f32(k) * 2.4 + d.f32((gid.x * 7 + gid.y * 13) % 8) * 0.3;
      const reach = (d.f32(k) + 1) / 12;
      const off = d.vec2f(std.cos(turn), std.sin(turn)) * (0.02 + 0.15 * reach);
      const j = indexOf(at + d.vec2i(off / cell), gid.z);
      hidden += std.saturate((ground.$[j] + water.$[j] - surface) / std.length(off) - 0.1);
    }
    const curve =
      depths.x + depths.y + depths.z + depths.w + beds.x + beds.y + beds.z + beds.w - 4 * surface;
    std.textureStore(
      driftOut.$,
      texel,
      d.vec4f(velocity, std.saturate(1 - hidden / 9), curve / cell),
    );
  });

  const filled = root.pipe(noise.inject());
  const shaping = filled.createComputePipeline({ compute: shape });
  const ways = [
    [flows[0]!, flows[1]!],
    [flows[1]!, flows[0]!],
  ].map(([from, to]) => {
    const between = root.with(before, from!).with(after, to!);
    return {
      push: between.createComputePipeline({ compute: push }),
      settle: between.createComputePipeline({ compute: settle }),
    };
  });
  // An even number of steps leaves the newest flow in the first buffer
  const weaving = filled.with(after, flows[0]!).createComputePipeline({ compute: weave });

  const groups = Math.ceil(CELLS / WORKGROUP);
  const run = (pass: TgpuComputePass, kernel: TgpuComputePipeline) => {
    kernel.with(pass).dispatchWorkgroups(groups, groups, FACES);
  };

  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const uvOf = (p: d.v2f, tile: number) => {
    'use gpu';
    const half = 0.5 / CELLS;
    const uv = std.clamp((p - CORNER) / SPAN, d.vec2f(half), d.vec2f(1 - half));
    return d.vec2f((uv.x + d.f32(tile)) / FACES, uv.y);
  };
  const skinView = skin.createView();
  const slopesView = slopes.createView();
  const driftView = drift.createView();
  const marksView = marks.createView();

  return {
    cells: CELLS,
    cell,
    weather,
    ground,
    water,
    traces,
    noise,
    /** Shapes the ground and writes what drawings and boats read, without a step of time. */
    still(pass: TgpuComputePass) {
      run(pass, shaping);
      run(pass, weaving);
    },
    /** Steps everything by `STEP` seconds. Rain falls through `rain`, between shaping and flow. */
    step(pass: TgpuComputePass, rain: (pass: TgpuComputePass) => void) {
      run(pass, shaping);
      rain(pass);
      for (let i = 0; i < SUBSTEPS; i++) {
        const way = ways[i % 2]!;
        run(pass, way.push);
        run(pass, way.settle);
      }
      run(pass, weaving);
    },
    indexOf,
    /** Ground height, water depth, wetness and foam at `p` of face `tile`. */
    skinAt: (p: d.v2f, tile: number) => {
      'use gpu';
      return std.textureSampleLevel(skinView.$, smooth.$, uvOf(p, tile), 0);
    },
    slopesAt: (p: d.v2f, tile: number) => {
      'use gpu';
      return std.textureSampleLevel(slopesView.$, smooth.$, uvOf(p, tile), 0);
    },
    /** How much the ground at `p` is eye, mouth, brow and washed sand. */
    marksAt: (p: d.v2f, tile: number) => {
      'use gpu';
      return std.textureSampleLevel(marksView.$, smooth.$, uvOf(p, tile), 0);
    },
    driftAt: (p: d.v2f, tile: number) => {
      'use gpu';
      return std.textureSampleLevel(driftView.$, smooth.$, uvOf(p, tile), 0);
    },
  };
}

export type Water = ReturnType<typeof createWater>;

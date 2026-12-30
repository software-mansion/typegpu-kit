import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Ground } from './ground.ts';
import { type StageView, WIDTH } from './stage.ts';

/** Seconds of a step, and the substeps it takes. An even number leaves the state where it began. */
export const STEP = 1 / 120;
export const SUBSTEPS = 4;
/** Share of its neighbours' flux a cell takes on, a substep. */
const VISCOUS = 0.05;
const DT = STEP / SUBSTEPS;
const GRAVITY = 9.5;
/** Fastest that water runs, in world units a second. */
const RUSH = 5.5;
/** Depth below which a film sticks to the rock. */
const FILM = 0.0006;
/** Depth past which waves run no faster, which keeps the deep pools steady. */
const FULL = 1;
/** Places water can come in at once. */
export const SPRINGS = 6;
/** How far back from the glass candles stir the water. */
const CANDLES = 1;

/** A place where water comes out: grid x and z in world units, radius, and depth a second. */
const Spring = d.struct({ at: d.vec2f, radius: d.f32, rate: d.f32 });
const Taps = d.struct({
  springs: d.arrayOf(Spring, SPRINGS),
  /** Share of the water that stays, each substep. */
  keep: d.f32,
  /** Depth a second that falls everywhere. */
  rain: d.f32,
});

/** Water that comes in at grid x and distance z from the glass. */
export interface Pouring {
  x: number;
  z: number;
  radius: number;
  /** Depth a second in its middle. */
  rate: number;
}

/**
 * Water on the relief, by virtual pipes: every cell pushes water to its four neighbours along the
 * slope of the surface, never more than it holds, so none is made or lost.
 */
export function createWater(
  root: TgpuRoot,
  stage: Pick<StageView, 'uniform'>,
  ground: Pick<Ground, 'columns' | 'rows' | 'heights' | 'old'>,
) {
  const { columns, rows } = ground;
  const cell = WIDTH / columns;
  const { uniform } = stage;
  const springs = Array.from({ length: SPRINGS }, () => ({ at: d.vec2f(), radius: 1, rate: 0 }));
  const taps = root.createUniform(Taps, { springs, keep: 1, rain: 0 });
  const front = Math.ceil(CANDLES / cell);

  const size: [number, number] = [columns, rows];
  const depthTexture = () =>
    root.createTexture({ size, format: 'r32float' }).$usage('storage', 'sampled');
  const fluxTexture = () =>
    root.createTexture({ size, format: 'rgba16float' }).$usage('storage', 'sampled');
  const depths = [depthTexture(), depthTexture()] as const;
  const fluxes = [fluxTexture(), fluxTexture()] as const;

  const pushLayout = tgpu.bindGroupLayout({
    ground: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
    depth: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
    flux: { texture: d.texture2d(d.f32) },
    pushed: { storageTexture: d.textureStorage2d('rgba16float', 'write-only') },
  });
  const settleLayout = tgpu.bindGroupLayout({
    before: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
    moved: { texture: d.texture2d(d.f32) },
    settled: { storageTexture: d.textureStorage2d('r32float', 'write-only') },
  });

  const carryLayout = tgpu.bindGroupLayout({
    ground: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
    old: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
    before: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
    carried: { storageTexture: d.textureStorage2d('r32float', 'write-only') },
  });

  /** Flux to one side after a substep, from the fall of the surface towards it. */
  const pipe = (flux: number, fall: number, deep: number) => {
    'use gpu';
    if (deep <= 0.0001) {
      return d.f32(0);
    }
    // Thin films drag along the rock, deep water hardly
    const drag = 1 / (1 + (DT * 0.09) / (deep * deep + 0.0009) + DT * 0.25);
    return std.clamp(
      (flux + DT * GRAVITY * std.min(deep, FULL) * (fall / cell)) * drag,
      0,
      deep * RUSH,
    );
  };

  const surfaceAt = (at: d.v2i) => {
    'use gpu';
    const deep = std.textureLoad(pushLayout.$.depth, at, 0).x;
    return d.vec2f(std.textureLoad(pushLayout.$.ground, at, 0).x, deep);
  };

  const fluxAt = (at: d.v2i) => {
    'use gpu';
    const inside = std.clamp(at, d.vec2i(), d.vec2i(columns - 1, rows - 1));
    return std.textureLoad(pushLayout.$.flux, inside, 0);
  };

  /** What flows out of a cell to its left, right, front and back. */
  const push = tgpu.computeFn({
    workgroupSize: [16, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= columns || gid.y >= rows) {
      return;
    }
    const at = d.vec2i(gid.xy);
    const here = surfaceAt(at);
    if (here.y <= FILM) {
      std.textureStore(pushLayout.$.pushed, gid.xy, d.vec4f());
      return;
    }
    const level = here.x + here.y;
    // Currents rub along each other, which calms waves too short for the grid
    const beside =
      fluxAt(at - d.vec2i(1, 0)) +
      fluxAt(at + d.vec2i(1, 0)) +
      fluxAt(at - d.vec2i(0, 1)) +
      fluxAt(at + d.vec2i(0, 1));
    const flux = std.mix(fluxAt(at), beside / 4, VISCOUS);
    let out = d.vec4f();
    if (at.x > 0) {
      const side = surfaceAt(at - d.vec2i(1, 0));
      const deep = level - std.max(here.x, side.x);
      out.x = pipe(flux.x, level - side.x - side.y, std.max(deep, 0));
    }
    if (at.x < columns - 1) {
      const side = surfaceAt(at + d.vec2i(1, 0));
      const deep = level - std.max(here.x, side.x);
      out.y = pipe(flux.y, level - side.x - side.y, std.max(deep, 0));
    }
    if (at.y > 0) {
      const side = surfaceAt(at - d.vec2i(0, 1));
      const deep = level - std.max(here.x, side.x);
      out.z = pipe(flux.z, level - side.x - side.y, std.max(deep, 0));
    } else {
      // The glass holds it up to the support line. Over that it leaves the app
      const rim = std.max(here.x, std.mix(uniform.$.support, -1, uniform.$.broken));
      const over = std.max(level - rim, 0);
      out.z = std.min(over * std.sqrt(over * GRAVITY * 2), 6);
    }
    if (at.y < rows - 1) {
      const side = surfaceAt(at + d.vec2i(0, 1));
      const deep = level - std.max(here.x, side.x);
      out.w = pipe(flux.w, level - side.x - side.y, std.max(deep, 0));
    }
    const total = out.x + out.y + out.z + out.w;
    const share = std.min(1, (here.y * cell) / std.max(total * DT, 1e-9));
    std.textureStore(pushLayout.$.pushed, gid.xy, out * share);
  });

  const settle = tgpu.computeFn({
    workgroupSize: [16, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= columns || gid.y >= rows) {
      return;
    }
    const at = d.vec2i(gid.xy);
    const out = std.textureLoad(settleLayout.$.moved, at, 0);
    let gain = -(out.x + out.y + out.z + out.w);
    if (at.x > 0) {
      gain += std.textureLoad(settleLayout.$.moved, at - d.vec2i(1, 0), 0).y;
    }
    if (at.x < columns - 1) {
      gain += std.textureLoad(settleLayout.$.moved, at + d.vec2i(1, 0), 0).x;
    }
    if (at.y > 0) {
      gain += std.textureLoad(settleLayout.$.moved, at - d.vec2i(0, 1), 0).w;
    }
    if (at.y < rows - 1) {
      gain += std.textureLoad(settleLayout.$.moved, at + d.vec2i(0, 1), 0).z;
    }
    const world = (d.vec2f(at) + 0.5) * cell - d.vec2f(WIDTH / 2, 0);
    let poured = d.f32(0);
    for (const spring of taps.$.springs) {
      const off = (world - spring.at) / spring.radius;
      poured += spring.rate * std.max(1 - std.dot(off, off), 0);
    }
    const before = std.textureLoad(settleLayout.$.before, at, 0).x;
    const deep =
      std.max(before + (gain * DT) / cell + (poured + taps.$.rain) * DT, 0) * taps.$.keep;
    std.textureStore(settleLayout.$.settled, gid.xy, d.vec4f(deep, 0, 0, 1));
  });

  const wasAt = (at: d.v2i) => {
    'use gpu';
    return d.vec2f(
      std.textureLoad(carryLayout.$.old, at, 0).x,
      std.textureLoad(carryLayout.$.before, at, 0).x,
    );
  };

  /**
   * As the candles slide past, the water keeps its level: a cell that sinks takes in what the one
   * that rises beside it gives up.
   */
  const carry = tgpu.computeFn({
    workgroupSize: [16, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.y >= front) {
      return;
    }
    const at = d.vec2i(gid.xy);
    const next = std.textureLoad(carryLayout.$.ground, at, 0).x;
    const was = wasAt(at);
    let deep = d.f32(was.y);
    if (deep > FILM) {
      deep = std.max(was.x + was.y - next, 0);
    } else if (next < was.x - 0.01) {
      const left = wasAt(std.max(at - d.vec2i(1, 0), d.vec2i()));
      const right = wasAt(std.min(at + d.vec2i(1, 0), d.vec2i(columns - 1, rows - 1)));
      const level = std.max(
        std.select(d.f32(-9), left.x + left.y, left.y > FILM),
        std.select(d.f32(-9), right.x + right.y, right.y > FILM),
      );
      deep = std.max(std.min(level, was.x) - next, deep);
    }
    std.textureStore(carryLayout.$.carried, gid.xy, d.vec4f(deep, 0, 0, 1));
  });
  const carrying = root.createComputePipeline({ compute: carry });
  const carried = [
    root.createBindGroup(carryLayout, {
      ground: ground.heights,
      old: ground.old,
      before: depths[0],
      carried: depths[1],
    }),
    // The way back, over ground that no longer moves
    root.createBindGroup(carryLayout, {
      ground: ground.heights,
      old: ground.heights,
      before: depths[1],
      carried: depths[0],
    }),
  ] as const;

  const pushing = root.createComputePipeline({ compute: push });
  const settling = root.createComputePipeline({ compute: settle });
  const turns = [0, 1].map((now) => {
    const then = 1 - now;
    return {
      push: root.createBindGroup(pushLayout, {
        ground: ground.heights,
        depth: depths[now]!,
        flux: fluxes[now]!,
        pushed: fluxes[then]!,
      }),
      settle: root.createBindGroup(settleLayout, {
        before: depths[now]!,
        moved: fluxes[then]!,
        settled: depths[then]!,
      }),
    };
  });

  return {
    /** Depth of the water, and what flows out of each cell to its left, right, front and back. */
    depth: depths[0],
    flux: fluxes[0],
    cell,
    /** Rows of cells that `carry` works on. */
    front,
    /** Opens the springs, by grid x and distance from the glass, until the next call. */
    pour(pourings: readonly Pouring[], keep = 1, rain = 0) {
      for (const [i, spring] of springs.entries()) {
        const pouring = pourings[i];
        spring.rate = pouring?.rate ?? 0;
        if (!pouring) continue;
        spring.at.x = pouring.x;
        spring.at.y = pouring.z;
        spring.radius = pouring.radius;
      }
      taps.write({
        springs,
        keep: keep ** (1 / SUBSTEPS),
        rain,
      });
    },
    /** Keeps the water by the glass level while the candles in it move. */
    carry(pass: TgpuComputePass) {
      const down = Math.ceil(front / 8);
      for (const group of carried) {
        carrying
          .with(pass)
          .with(group)
          .dispatchWorkgroups(Math.ceil(columns / 16), down);
      }
    },
    step(pass: TgpuComputePass) {
      const across = Math.ceil(columns / 16);
      const down = Math.ceil(rows / 8);
      for (let i = 0; i < SUBSTEPS; i++) {
        const turn = turns[i % 2]!;
        pushing.with(pass).with(turn.push).dispatchWorkgroups(across, down);
        settling.with(pass).with(turn.settle).dispatchWorkgroups(across, down);
      }
    },
  };
}

export type Water = ReturnType<typeof createWater>;

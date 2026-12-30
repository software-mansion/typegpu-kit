import { d, std, tgpu, type TgpuBindGroup, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { BeachParts, Plan } from './beach.ts';
import { standing } from './sand.ts';

/** Metres per second squared, a little brisk, so that a wave comes and goes within a breath. */
export const GRAVITY = 13;
/** Drag of the bed on water that moves over it, and of a film's own viscosity. */
const BED_DRAG = 0.012;
const FILM_DRAG = 5e-6;
/** How much of its neighbours' speed deeper water takes on each substep, which stills short ripples. */
const EVEN = 0.14;
/** Depth in metres below which water does not flow. */
const DRY = 2e-5;
/** Metres a second that sand drinks. */
const DRINK = 0.0007;
/** Metres of the grid's sea edge that waves are pushed from. */
const PADDLE = 0.2;
/** Seconds foam lasts on thin water, on deeper water and on sand. */
const FOAM = { water: 0.85, deep: 0.32, sand: 0.3 };
/** Seconds between resets of each of the two drifts that carry the foam's pattern. */
export const DRIFT = 2.1;
const GROUP = 8;

export const Swell = d.struct({
  /** Height of the sea at the paddle, and how fast it runs up the beach. */
  level: d.f32,
  push: d.f32,
  /** Shifts the wave's uneven front along the shore. */
  phase: d.f32,
  /** Seconds in a step and in a substep. */
  step: d.f32,
  dt: d.f32,
  /** 0 for each drift that starts over in this frame, else 1. */
  keep: d.vec2f,
  /** 1 to fill the sea afresh. */
  fresh: d.u32,
});

const flowing = tgpu.bindGroupLayout({
  from: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
  to: { storageTexture: d.textureStorage2d('rgba32float', 'write-only') },
});

const carrying = tgpu.bindGroupLayout({
  foam: { texture: d.texture2d(d.f32) },
  drift: { texture: d.texture2d(d.f32) },
  foamTo: { storageTexture: d.textureStorage2d('rgba16float', 'write-only') },
  driftTo: { storageTexture: d.textureStorage2d('rgba16float', 'write-only') },
});

/** Foam in x and stirred sand in y; and how far the water has carried two patterns. */
export const floating = tgpu.bindGroupLayout({
  foam: { texture: d.texture2d(d.f32) },
  drift: { texture: d.texture2d(d.f32) },
});

/** Water through the face between `a` and `b`, at the depth of the side it comes from. */
const through = (a: d.v4f, b: d.v4f, speed: number) => {
  'use gpu';
  const level = std.select(b.x + b.w, a.x + a.w, speed > 0);
  return std.max(0, level - std.max(a.w, b.w)) * speed;
};

/**
 * Shallow water over the sand. Each cell holds its depth, the speeds through its right and upper
 * faces, and the height of the ground. A substep moves the speeds by gravity, their own momentum
 * and drag, then moves water with them. A face carries at most a quarter of the depth behind it
 * each substep, so what leaves one cell enters the next and no depth falls below zero.
 */
export function createSea(
  root: TgpuRoot,
  beach: BeachParts,
  options: {
    /** Cells along each side of the grid. */
    readonly size: number;
    readonly substeps: number;
  },
) {
  const { size, substeps } = options;
  const swell = root.createUniform(Swell);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const state = [0, 1].map(() =>
    root.createTexture({ size: [size, size], format: 'rgba32float' }).$usage('storage', 'sampled'),
  );
  const half = () =>
    root.createTexture({ size: [size, size], format: 'rgba16float' }).$usage('storage', 'sampled');
  const surface = half();
  const surfaceTo = surface.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const surfaceView = surface.createView(d.texture2d(d.f32));
  const foams = [half(), half()] as const;
  const drifts = [half(), half()] as const;

  const flow = [0, 1].map((i) =>
    root.createBindGroup(flowing, { from: state[i]!, to: state[1 - i]! }),
  );
  const carry = [0, 1].map((i) =>
    root.createBindGroup(carrying, {
      foam: foams[i as 0 | 1],
      drift: drifts[i as 0 | 1],
      foamTo: foams[(1 - i) as 0 | 1],
      driftTo: drifts[(1 - i) as 0 | 1],
    }),
  );

  const floats = [0, 1].map((i) =>
    root.createBindGroup(floating, { foam: foams[i as 0 | 1], drift: drifts[i as 0 | 1] }),
  );

  const cells = () => {
    'use gpu';
    return d.vec2i(beach.uniform.$.cells);
  };

  const load = (cell: d.v2i) => {
    'use gpu';
    return std.textureLoad(flowing.$.from, std.clamp(cell, d.vec2i(), cells() - 1), 0);
  };

  /** The world position of a cell's middle. */
  const middle = (cell: d.v2i) => {
    'use gpu';
    return beach.uniform.$.origin + (d.vec2f(cell) + 0.5) * beach.uniform.$.cell;
  };

  /** Lets the water feel the sand's new shape, drink it, and pushes waves in from the sea. */
  const settle = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    if (std.any(std.ge(cell, cells()))) {
      return;
    }
    const p = middle(cell);
    const uv = (d.vec2f(cell) + 0.5) / size;
    const relief = std.textureSampleLevel(standing.$.sand, smooth.$, uv, 0).x;
    const bed = beach.bed(p) + relief;
    const old = load(cell);
    let depth = old.x;
    let speed = d.vec2f(old.yz);

    if (swell.$.fresh === 1) {
      depth = std.max(0, -bed);
      speed = d.vec2f();
    }
    // The sea's own bed is full and drinks nothing
    depth = std.max(0, depth - DRINK * swell.$.step * std.smoothstep(-0.01, 0.002, bed));

    const near = 1 - std.saturate((p.y - beach.uniform.$.origin.y) / PADDLE);
    const uneven =
      1 +
      0.24 * std.sin(p.x * 2.7 + swell.$.phase) +
      0.2 * std.sin(p.x * 6.3 - swell.$.phase * 1.7) +
      0.12 * std.sin(p.x * 13.1 + swell.$.phase * 2.3);
    const level = swell.$.level * uneven;
    depth = std.mix(depth, std.max(0, level - bed), near * near);
    speed.y = std.mix(speed.y, swell.$.push * uneven, near * near);
    std.textureStore(flowing.$.to, gid.xy, d.vec4f(depth, speed, bed));
  });

  /** One face's new speed, from its cells `a` and `b`, both ways across, and drag. */
  const accelerate = (
    a: d.v4f,
    b: d.v4f,
    speed: number,
    across: number,
    along: number,
    beside: number,
    around: number,
  ) => {
    'use gpu';
    const deep = std.max(a.x + a.w, b.x + b.w) - std.max(a.w, b.w);
    if (deep < DRY) {
      return d.f32(0);
    }
    const dt = swell.$.dt;
    const per = dt / beach.uniform.$.cell;
    const evened =
      EVEN * std.smoothstep(0.004, 0.014, deep) + 0.1 * std.smoothstep(0.03, 0.06, deep);
    const pushed =
      std.mix(speed, around, evened) -
      per * (speed * along + across * beside) -
      per * GRAVITY * (b.x + b.w - a.x - a.w);
    const drag =
      (BED_DRAG * std.sqrt(speed * speed + across * across)) / deep + FILM_DRAG / (deep * deep);
    const limit = 0.25 / per;
    return std.clamp(pushed / (1 + dt * drag), -limit, limit);
  };

  const push = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    const most = cells();
    if (std.any(std.ge(cell, most))) {
      return;
    }
    const here = load(cell);
    const right = load(cell + d.vec2i(1, 0));
    const above = load(cell + d.vec2i(0, 1));
    // Most of the beach is dry, and nothing moves there
    if (std.max(here.x, std.max(right.x, above.x)) < DRY) {
      std.textureStore(flowing.$.to, gid.xy, d.vec4f(here.x, 0, 0, here.w));
      return;
    }
    const left = load(cell - d.vec2i(1, 0));
    const below = load(cell - d.vec2i(0, 1));
    const corner = load(cell + d.vec2i(1, -1));
    const other = load(cell + d.vec2i(-1, 1));

    const u = here.y;
    const v = here.z;
    const acrossU = (here.z + right.z + below.z + corner.z) * 0.25;
    const acrossV = (here.y + above.y + left.y + other.y) * 0.25;
    // Each speed carries itself from upstream
    let nextU = accelerate(
      here,
      right,
      u,
      acrossU,
      std.select(right.y - u, u - left.y, u > 0),
      std.select(above.y - u, u - below.y, acrossU > 0),
      (right.y + left.y + above.y + below.y) * 0.25,
    );
    let nextV = accelerate(
      here,
      above,
      v,
      acrossV,
      std.select(above.z - v, v - below.z, v > 0),
      std.select(right.z - v, v - left.z, acrossV > 0),
      (right.z + left.z + above.z + below.z) * 0.25,
    );
    if (cell.x === most.x - 1) {
      nextU = 0;
    }
    if (cell.y === most.y - 1) {
      nextV = 0;
    }
    std.textureStore(flowing.$.to, gid.xy, d.vec4f(here.x, nextU, nextV, here.w));
  });

  const move = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    if (std.any(std.ge(cell, cells()))) {
      return;
    }
    const here = load(cell);
    const right = load(cell + d.vec2i(1, 0));
    const above = load(cell + d.vec2i(0, 1));
    const left = load(cell - d.vec2i(1, 0));
    const below = load(cell - d.vec2i(0, 1));
    let gained = -through(here, right, here.y) - through(here, above, here.z);
    if (cell.x > 0) {
      gained += through(left, here, left.y);
    }
    if (cell.y > 0) {
      gained += through(below, here, below.z);
    }
    const depth = here.x + (gained * swell.$.dt) / beach.uniform.$.cell;
    std.textureStore(flowing.$.to, gid.xy, d.vec4f(std.max(0, depth), here.yzw));
  });

  /**
   * The picture's water: its level over the bed or the still sea, carried on under the dry cells beside it so that
   * the shoreline falls between cells, its depth and speed; and foam and its pattern, carried.
   */
  const carryOn = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const cell = d.vec2i(gid.xy);
    if (std.any(std.ge(cell, cells()))) {
      return;
    }
    const here = load(cell);
    const p = middle(cell);
    const wide = beach.uniform.$.cell;

    const base = beach.bed(p) + beach.sunk(p);
    let level = d.f32(0);
    let weights = d.f32(0);
    for (const y of std.range(-1, 2)) {
      for (const x of std.range(-1, 2)) {
        const near = load(cell + d.vec2i(x, y));
        // Binomial weights cancel what alternates from cell to cell
        const share = (2 - std.abs(x)) * (2 - std.abs(y));
        const weight = std.smoothstep(0.0001, 0.0014, near.x) * d.f32(share);
        level += (near.x + near.w) * weight;
        weights += weight;
      }
    }
    const dry = 0.04;
    level = (level + (here.w - 0.0016) * dry) / (weights + dry) - base;

    const left = load(cell - d.vec2i(1, 0));
    const below = load(cell - d.vec2i(0, 1));
    const wet = std.smoothstep(0.0002, 0.0012, here.x);
    const speed = d.vec2f(here.y + left.y, here.z + below.z) * 0.5 * wet;
    std.textureStore(surfaceTo.$, gid.xy, d.vec4f(level, here.x, speed));

    // Foam rises where the water piles into itself and at a running edge
    const step = swell.$.step;
    const uv = (d.vec2f(cell) + 0.5 - (speed * step) / wide) / size;
    const old = std.textureSampleLevel(carrying.$.foam, smooth.$, uv, 0);
    const squeeze = std.max(0, (left.y - here.y + below.z - here.z) / wide);
    const fast = std.length(speed);
    const edge = 1 - std.smoothstep(0.002, 0.014, here.x);
    // Where the wave meets dry sand
    const front = std.saturate(1.15 - weights / 16) * std.smoothstep(0.12, 0.5, speed.y);
    const churn =
      wet *
      (front * 9 +
        std.smoothstep(6, 26, squeeze) * std.smoothstep(0.004, 0.012, here.x) * 4.5 +
        edge * std.smoothstep(0.3, 0.9, speed.y) * 3);
    // Deep water behind the front swallows its foam
    const kept = std.mix(d.f32(FOAM.water), d.f32(FOAM.deep), std.smoothstep(0.01, 0.026, here.x));
    const lasting = std.mix(d.f32(FOAM.sand), kept, wet);
    let foam = old.x * std.exp(-step / lasting);
    foam += (1 - foam) * (1 - std.exp(-churn * step));
    // Sand the water has stirred up, and lets fall as it slows
    let silt = old.y * std.exp(-step / 0.9);
    silt += (1 - silt) * (1 - std.exp(-step * wet * std.smoothstep(0.25, 1, fast) * 5));

    const moved = std.textureSampleLevel(carrying.$.drift, smooth.$, uv, 0);
    let drift = moved - d.vec4f(speed, speed) * step;
    drift *= d.vec4f(swell.$.keep.xx, swell.$.keep.yy);
    if (swell.$.fresh === 1) {
      foam = 0;
      silt = 0;
      drift = d.vec4f();
    }
    std.textureStore(carrying.$.foamTo, gid.xy, d.vec4f(foam, silt * wet, 0, 0));
    std.textureStore(carrying.$.driftTo, gid.xy, drift);
  });

  const settling = root.createComputePipeline({ compute: settle });
  const pushing = root.createComputePipeline({ compute: push });
  const moving = root.createComputePipeline({ compute: move });
  const carryingOn = root.createComputePipeline({ compute: carryOn });

  let groups: readonly [number, number] = [1, 1];
  let current = 0;
  let foamAt = 0;

  return {
    swell,
    /** Level over the bed or the still sea in x, depth in y and speed in z and w, at a cell a texel. */
    surface: surfaceView,
    /** The newest foam and the drift of its pattern, a group of the `floating` layout. */
    get floating() {
      return floats[foamAt]!;
    },

    fit(plan: Plan) {
      groups = [Math.ceil(plan.cells[0] / GROUP), Math.ceil(plan.cells[1] / GROUP)];
    },

    /** Runs one step over the sand `sand` holds, a group of the `standing` layout. */
    step(pass: TgpuComputePass, sand: TgpuBindGroup<typeof standing.entries>) {
      pass.setBindGroup(standing, sand);
      const run = (pipeline: typeof settling) => {
        pass.setPipeline(pipeline);
        pass.setBindGroup(flowing, flow[current]!);
        pass.dispatchWorkgroups(groups[0], groups[1]);
        current = 1 - current;
      };
      run(settling);
      for (let i = 0; i < substeps; i++) {
        run(pushing);
        run(moving);
      }
      pass.setPipeline(carryingOn);
      pass.setBindGroup(flowing, flow[current]!);
      pass.setBindGroup(carrying, carry[foamAt]!);
      pass.dispatchWorkgroups(groups[0], groups[1]);
      foamAt = 1 - foamAt;
    },
  };
}

export type Sea = ReturnType<typeof createSea>;

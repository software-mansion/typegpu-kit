// The milk in the glass: a drop breaks up, sinks and settles in a 3D Navier-Stokes flow

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  centerOf,
  dispatch,
  EXTENT,
  GRID,
  INNER,
  kernel,
  SEA,
  uvwOf,
  volume,
  type Noise,
} from './glass.ts';

/** Seconds a step takes. */
export const STEP = 1 / 60;
const CELLS = GRID.flow;
const MILK_CELLS = GRID.milk;
/** Jacobi iterations a step. The pressure starts from the last step's. */
const ITERATIONS = 19;
/** How fast milk sinks, per unit of density over its surroundings. */
const WEIGHT = 1.5;
/** The most a dense drop's weight counts, so it doesn't fall like a stone. */
const HEAVIEST = 3.4;
const VORTICITY = 0.55;
const DRAG = 0.35;
/** The settled milk: optical depth a unit at the liqueur for each drop, and its scale height. */
export const SETTLED = { depth: 4.3, height: 0.44, haze: 0.015 };

const Params = d.struct({
  /** The drop entering this step: centre and radius. */
  drop: d.vec4f,
  /** Density it brings and the velocity it lands with, 0 for none. */
  dropMilk: d.f32,
  dropMoves: d.vec3f,
  /** Drops of milk in the glass, and how fast it settles, per second. */
  milk: d.f32,
  settling: d.f32,
  /** How far it has settled where no milk has come by, from 0 to 1. */
  spread: d.f32,
  stir: d.vec3f,
  time: d.f32,
  push: d.vec3f,
  /** What is left of the milk after a step, below 1 while a glass is changed. */
  keep: d.f32,
});

const SIDES = [
  d.vec3i(1, 0, 0),
  d.vec3i(-1, 0, 0),
  d.vec3i(0, 1, 0),
  d.vec3i(0, -1, 0),
  d.vec3i(0, 0, 1),
  d.vec3i(0, 0, -1),
];

const isWall = (cell: d.v3i) => {
  'use gpu';
  const across = (d.vec2f(cell.xz) + 0.5) * (EXTENT / CELLS) - EXTENT / 2;
  return cell.y < 0 || cell.y >= CELLS || std.length(across) > INNER;
};

export function createMilk(root: TgpuRoot, noise: Noise) {
  const params = root.createUniform(Params);
  const velocity = volume(root, CELLS, 'milk velocity');
  const moved = volume(root, CELLS, 'milk moved velocity');
  const curl = volume(root, CELLS, 'milk curl');
  const pressure = ['a', 'b'].map((name) => volume(root, CELLS, `milk pressure ${name}`));
  const milk = ['a', 'b'].map((name) => volume(root, MILK_CELLS, `milk ${name}`));
  const predicted = volume(root, MILK_CELLS, 'milk predicted');
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const milkLayout = tgpu.bindGroupLayout({ milk: { texture: d.texture3d(d.f32) } });
  const intoLayout = tgpu.bindGroupLayout({
    into: { storageTexture: d.textureStorage3d('rgba16float', 'write-only') },
  });
  const solveLayout = tgpu.bindGroupLayout({
    from: { texture: d.texture3d(d.f32) },
    into: { storageTexture: d.textureStorage3d('rgba16float', 'write-only') },
  });
  const reading = milk.map((v) => root.createBindGroup(milkLayout, { milk: v.texture }));
  const writing = milk.map((v) => root.createBindGroup(intoLayout, { into: v.texture }));
  const solving = [0, 1].map((i) =>
    root.createBindGroup(solveLayout, {
      from: pressure[i]!.texture,
      into: pressure[1 - i]!.texture,
    }),
  );
  let current = 0;

  const velocityAt = (p: d.v3f) => {
    'use gpu';
    return std.textureSampleLevel(velocity.read.$, smooth.$, uvwOf(p), 0).xyz;
  };

  /** Density of the milk: optical depth of green a unit, by its fine particles. */
  const at = (p: d.v3f) => {
    'use gpu';
    return std.textureSampleLevel(milkLayout.$.milk, smooth.$, uvwOf(p), 0).x;
  };

  /** What settled milk comes to: thin above, thick on the liqueur, as air lies on a sea. */
  const settled = (p: d.v3f) => {
    'use gpu';
    const drift = d.vec3f(params.$.time * 0.006, 0, params.$.time * 0.004);
    const streak = noise.at(p * d.vec3f(0.42, 1.7, 0.42) + drift).x;
    const wisp = noise.at(p * d.vec3f(0.9, 2.1, 0.9) - drift * 2).y;
    const cloud = 0.55 + 0.9 * std.smoothstep(0.38, 0.78, streak * 0.7 + wisp * 0.3);
    const layer = std.exp(-(p.y - SEA) / SETTLED.height);
    return params.$.milk * (SETTLED.depth * layer * cloud + SETTLED.haze);
  };

  const findCurl = kernel(({ id }) => {
    'use gpu';
    const c = d.vec3i(id);
    const edge = d.vec3i(CELLS - 1);
    const x = d.vec3i(1, 0, 0);
    const y = d.vec3i(0, 1, 0);
    const z = d.vec3i(0, 0, 1);
    const dx =
      std.textureLoad(velocity.read.$, std.min(c + x, edge), 0) -
      std.textureLoad(velocity.read.$, std.max(c - x, d.vec3i()), 0);
    const dy =
      std.textureLoad(velocity.read.$, std.min(c + y, edge), 0) -
      std.textureLoad(velocity.read.$, std.max(c - y, d.vec3i()), 0);
    const dz =
      std.textureLoad(velocity.read.$, std.min(c + z, edge), 0) -
      std.textureLoad(velocity.read.$, std.max(c - z, d.vec3i()), 0);
    const spin = d.vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) * ((0.5 * CELLS) / EXTENT);
    std.textureStore(curl.write.$, id, d.vec4f(spin, std.length(spin)));
  });

  const spinAt = (cell: d.v3i) => {
    'use gpu';
    return std.textureLoad(curl.read.$, std.clamp(cell, d.vec3i(), d.vec3i(CELLS - 1)), 0).w;
  };

  const advect = kernel(({ id }) => {
    'use gpu';
    const cell = d.vec3i(id);
    if (isWall(cell)) {
      std.textureStore(moved.write.$, id, d.vec4f());
      return;
    }
    const p = centerOf(id, CELLS);
    const back = p - velocityAt(p) * STEP;
    let v = velocityAt(back) * std.exp(-DRAG * STEP);

    // Milk is heavier than the spirit round it until it has settled
    const extra = std.clamp(at(p) - settled(p), -0.6, HEAVIEST);
    v.y -= extra * WEIGHT * STEP;

    // Vorticity the coarse grid would lose, put back where the flow turns
    const rise = d.vec3f(
      spinAt(cell + d.vec3i(1, 0, 0)) - spinAt(cell - d.vec3i(1, 0, 0)),
      spinAt(cell + d.vec3i(0, 1, 0)) - spinAt(cell - d.vec3i(0, 1, 0)),
      spinAt(cell + d.vec3i(0, 0, 1)) - spinAt(cell - d.vec3i(0, 0, 1)),
    );
    const spin = std.textureLoad(curl.read.$, cell, 0).xyz;
    const confined = std.cross(rise / (std.length(rise) + 1e-4), spin);
    v += confined * (VORTICITY * (EXTENT / CELLS) * STEP * 6);

    // Eddies too small for the grid, which fray the plume's edge
    const eddy = noise.at(p * 0.95 + d.vec3f(0, params.$.time * 0.05, 0)).xyz - 0.5;
    v += eddy * (std.saturate(extra) * 11 * STEP);

    const toDrop = p - params.$.drop.xyz;
    const near = std.exp(-std.dot(toDrop, toDrop) / (params.$.drop.w ** 2 * 1.4 + 1e-4));
    v = std.mix(v, params.$.dropMoves, std.saturate(near * std.length(params.$.dropMoves)));

    const toStir = (p - params.$.stir) * d.vec3f(1, 0.55, 0.6);
    v += params.$.push * std.exp(-std.dot(toStir, toStir) * 16);
    std.textureStore(moved.write.$, id, d.vec4f(v, 0));
  });

  const movedAt = (cell: d.v3i) => {
    'use gpu';
    if (isWall(cell)) {
      return d.vec3f();
    }
    return std.textureLoad(moved.read.$, cell, 0).xyz;
  };

  /** Writes the pressure to start from, with the divergence it must cancel beside it. */
  const diverge = kernel(({ id }) => {
    'use gpu';
    const c = d.vec3i(id);
    const out =
      movedAt(c + d.vec3i(1, 0, 0)).x -
      movedAt(c - d.vec3i(1, 0, 0)).x +
      movedAt(c + d.vec3i(0, 1, 0)).y -
      movedAt(c - d.vec3i(0, 1, 0)).y +
      movedAt(c + d.vec3i(0, 0, 1)).z -
      movedAt(c - d.vec3i(0, 0, 1)).z;
    const start = std.textureLoad(solveLayout.$.from, c, 0).x;
    std.textureStore(solveLayout.$.into, id, d.vec4f(start, out * 0.5, 0, 0));
  });

  const relax = kernel(({ id }) => {
    'use gpu';
    const c = d.vec3i(id);
    const own = std.textureLoad(solveLayout.$.from, c, 0);
    let sum = d.f32(0);
    for (const side of tgpu.unroll(SIDES)) {
      if (isWall(c + side)) {
        sum += own.x;
      } else {
        sum += std.textureLoad(solveLayout.$.from, c + side, 0).x;
      }
    }
    std.textureStore(solveLayout.$.into, id, d.vec4f((sum - own.y) / 6, own.y, 0, 0));
  });

  const pressureAt = (cell: d.v3i, own: number) => {
    'use gpu';
    if (isWall(cell)) {
      return own;
    }
    return std.textureLoad(solveLayout.$.from, cell, 0).x;
  };

  const project = kernel(({ id }) => {
    'use gpu';
    const c = d.vec3i(id);
    if (isWall(c)) {
      std.textureStore(velocity.write.$, id, d.vec4f());
      return;
    }
    const own = std.textureLoad(solveLayout.$.from, c, 0).x;
    const slope = d.vec3f(
      pressureAt(c + d.vec3i(1, 0, 0), own) - pressureAt(c - d.vec3i(1, 0, 0), own),
      pressureAt(c + d.vec3i(0, 1, 0), own) - pressureAt(c - d.vec3i(0, 1, 0), own),
      pressureAt(c + d.vec3i(0, 0, 1), own) - pressureAt(c - d.vec3i(0, 0, 1), own),
    );
    let v = std.textureLoad(moved.read.$, c, 0).xyz - slope * 0.5;
    // Milk slides along the glass, never through it
    const p = centerOf(id, CELLS);
    const radius = std.length(p.xz);
    if (radius > INNER - 0.07) {
      const outward = p.xz / radius;
      const leaving = std.max(std.dot(v.xz, outward), 0);
      v = d.vec3f(v.x - outward.x * leaving, v.y, v.z - outward.y * leaving);
    }
    if (id.y === 0) {
      v.y = std.max(v.y, 0);
    }
    if (id.y === CELLS - 1) {
      v.y = std.min(v.y, 0);
    }
    std.textureStore(velocity.write.$, id, d.vec4f(v, 0));
  });

  const back = (p: d.v3f, seconds: number) => {
    'use gpu';
    const half = p - velocityAt(p) * (seconds * 0.5);
    return p - velocityAt(half) * seconds;
  };

  const predict = kernel(({ id }) => {
    'use gpu';
    const from = back(centerOf(id, MILK_CELLS), STEP);
    std.textureStore(predicted.write.$, id, d.vec4f(at(from), 0, 0, 0));
  });

  /** MacCormack's second half: adds back what the first blurred, within its neighbours' range. */
  const carry = kernel(({ id }) => {
    'use gpu';
    const p = centerOf(id, MILK_CELLS);
    const from = back(p, STEP);
    const ahead = back(p, -STEP);
    const guess = std.textureLoad(predicted.read.$, id, 0).x;
    const again = std.textureSampleLevel(predicted.read.$, smooth.$, uvwOf(ahead), 0).x;
    const own = std.textureLoad(milkLayout.$.milk, id, 0).x;
    const corner = d.vec3i(std.floor(uvwOf(from) * MILK_CELLS - 0.5));
    let low = d.f32(1e3);
    let high = d.f32(0);
    for (const k of tgpu.unroll(std.range(8))) {
      const cell = corner + d.vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
      const near = std.textureLoad(
        milkLayout.$.milk,
        std.clamp(cell, d.vec3i(), d.vec3i(MILK_CELLS - 1)),
        0,
      ).x;
      low = std.min(low, near);
      high = std.max(high, near);
    }
    let density = std.clamp(guess + (own - again) * 0.5, low, high);

    if (params.$.dropMilk > 0) {
      // A drop breaks into lobes that differ, as it is never quite round when it lands
      const lobes = 0.62 + 0.8 * noise.at(p * 0.55 + params.$.drop.x + params.$.milk * 0.3).x;
      const toDrop = std.length(p - params.$.drop.xyz) / std.max(params.$.drop.w * lobes, 1e-3);
      density += params.$.dropMilk * (1 - std.smoothstep(0.55, 1, toDrop));
    }
    if (params.$.settling > 0) {
      // The sky grows out of the plume: milk settles first where some of it already is
      let share = params.$.spread;
      if (share < 1) {
        let near = own;
        for (const side of tgpu.unroll(SIDES)) {
          near += at(p + d.vec3f(side) * 0.24);
        }
        share = std.max(share, std.saturate(near * 0.3));
      }
      density = std.mix(density, settled(p), 1 - std.exp(-params.$.settling * share * STEP));
    }
    density *= params.$.keep;
    std.textureStore(intoLayout.$.into, id, d.vec4f(density, 0, 0, 0));
  });

  const kernels = {
    curl: root.createComputePipeline({ compute: findCurl }),
    advect: root.createComputePipeline({ compute: advect }),
    diverge: root.createComputePipeline({ compute: diverge }),
    relax: root.createComputePipeline({ compute: relax }),
    project: root.createComputePipeline({ compute: project }),
    predict: root.createComputePipeline({ compute: predict }),
    carry: root.createComputePipeline({ compute: carry }),
  };
  const advecting = reading.map((group) => kernels.advect.with(group));
  // An odd count of passes leaves the pressure in the first texture, where the next step starts
  const diverging = kernels.diverge.with(solving[0]!);
  const relaxing = [1, 0].map((i) => kernels.relax.with(solving[i]!));
  const projecting = kernels.project.with(solving[0]!);
  const predicting = reading.map((group) => kernels.predict.with(group));
  const carrying = [0, 1].map((i) => kernels.carry.with(reading[i]!).with(writing[1 - i]!));

  return {
    params,
    at,
    layout: milkLayout,
    /** The two bind groups `at` reads the milk from, and which of them holds it now. */
    groups: reading,
    get current() {
      return current;
    },
    /** Binds the milk `at` reads. */
    get group() {
      return reading[current]!;
    },
    step(pass: TgpuComputePass) {
      pass.setPipeline(kernels.curl);
      dispatch(pass, CELLS);
      pass.setPipeline(advecting[current]!);
      dispatch(pass, CELLS);
      pass.setPipeline(diverging);
      dispatch(pass, CELLS);
      for (let i = 0; i < ITERATIONS; i++) {
        pass.setPipeline(relaxing[i % 2]!);
        dispatch(pass, CELLS);
      }
      pass.setPipeline(projecting);
      dispatch(pass, CELLS);
      pass.setPipeline(predicting[current]!);
      dispatch(pass, MILK_CELLS);
      pass.setPipeline(carrying[current]!);
      dispatch(pass, MILK_CELLS);
      current = 1 - current;
    },
  };
}
export type Milk = ReturnType<typeof createMilk>;

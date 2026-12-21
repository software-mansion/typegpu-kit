import { pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  dispatch,
  formatsOf,
  groups,
  inside,
  kernel,
  outside,
  STEPS,
  volume,
  WORKGROUP,
  type Box,
  type Vec3,
} from './cells.ts';
import { ALL_SOLID, createPressure } from './pressure.ts';
import type { Turbulence } from './turbulence.ts';
import type { Voxelizer } from './voxelize.ts';

const SPONGE_RATE = 5.5;
const FAINT = 1e-4;
const MOST_TRACE = 8;
const DETAIL = 2;
/** Seconds a full step takes. */
export const STEP = 1 / 60;
/** The wind along x, in metres per second. */
export const WIND = 1.08;
const SMOKE_DECAY = 0.045;
const DRAG = 0.016;

export const FluidParams = d.struct({
  emission: d.f32,
  vorticity: d.f32,
  pulse: d.f32,
  /** The scan's angular velocity about the box's centre, in radians per second. */
  spin: d.vec3f,
  time: d.f32,
});

const slotOf = (local: d.v3u) => {
  'use gpu';
  return local.x + WORKGROUP[0] * (local.y + WORKGROUP[1] * local.z);
};

const load = (texture: d.texture3d<d.F32>, cell: d.v3i) => {
  'use gpu';
  const edge = d.vec3i(std.textureDimensions(texture)) - 1;
  return std.textureLoad(texture, std.clamp(cell, d.vec3i(), edge), 0);
};

const avg6 = (texture: d.texture3d<d.F32>, cell: d.v3i) => {
  'use gpu';
  let sum = d.vec4f();
  for (const k of tgpu.unroll([0, 1, 2, 3, 4, 5])) sum += load(texture, cell + STEPS[k]);
  return sum * (1 / 6);
};

const isSolid = (mask: number, bit: number) => {
  'use gpu';
  return (mask & d.u32(bit)) !== 0;
};

const macCormackOf = (scale: number) => {
  return (
    texture: d.texture3d<d.F32>,
    predicted: d.v4f,
    originVal: d.v4f,
    back: d.v3f,
    restoredValue: d.v4f,
    correctionWeight: number,
  ) => {
    'use gpu';
    if (correctionWeight <= 0.001) return d.vec4f(predicted);
    const corrected = predicted + (originVal - restoredValue) * (0.5 * correctionWeight);
    const base = d.vec3i(std.floor(back * scale - 0.5));
    let low = load(texture, base);
    let high = d.vec4f(low);
    for (const z of tgpu.unroll([0, 1])) {
      for (const y of tgpu.unroll([0, 1])) {
        for (const x of tgpu.unroll([0, 1])) {
          const corner = load(texture, base + d.vec3i(x, y, z));
          low = std.min(low, corner);
          high = std.max(high, corner);
        }
      }
    }
    return std.clamp(corrected, low, high);
  };
};
const macCormack = macCormackOf(1);
const macCormackFine = macCormackOf(DETAIL);

/**
 * 3D Navier-Stokes smoke tunnel (`128×64×64` air, `256×128×128` fine smoke) with half-step
 * scheduling, cached obstacle masks, smooth hull-normal slip, and MacCormack monotonicity guards.
 */
export function createPlumeFluid(
  root: TgpuRoot,
  voxelizer: Voxelizer,
  turbulence: Turbulence,
  box: Box,
) {
  const { count, cell: h, low } = box;
  const [nx, ny, nz] = box.cells;
  const fine: Vec3 = [nx * DETAIL, ny * DETAIL, nz * DETAIL];
  const fineCount = d.vec3u(...fine);
  const size = d.vec3f(nx, ny, nz);
  const cells = d.vec3i(nx, ny, nz);
  const params = root.createUniform(FluidParams).$name('plume fluid params');

  const { one } = formatsOf(root);
  const velocity = volume(root, box.cells, 'rgba16float', 'plume velocity');
  const advected = volume(root, box.cells, 'rgba16float', 'plume advected');
  const curls = volume(root, box.cells, 'rgba16float', 'plume curls');
  const averaged = volume(root, box.cells, one, 'plume averaged');
  const solver = createPressure(root, box.cells);
  const written = d.textureStorage3d('r32float', 'write-only');
  const spread = solver.rhs.createView(written);
  const masks = {
    write: solver.mask.createView(written),
    read: solver.mask.createView(d.texture3d(d.f32), { sampleType: 'unfilterable-float' }),
  };
  const pressure = solver.pressure.createView(d.textureStorage3d('r32float', 'read-write'));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const solidVol = voxelizer.volume;
  const turbTex = turbulence.texture;
  const turbRep = turbulence.repeat;

  const matter = ['a', 'b'].map((name) => volume(root, fine, one, `plume matter ${name}`));
  const predictedMatter = volume(root, fine, one, 'plume predicted matter');

  const matterLayout = tgpu.bindGroupLayout({ matter: { texture: d.texture3d(d.f32) } });
  const stepLayout = tgpu.bindGroupLayout({
    from: { texture: d.texture3d(d.f32) },
    to: { storageTexture: d.textureStorage3d(one, 'write-only') },
  });
  const reading = matter.map(({ texture }) =>
    root.createBindGroup(matterLayout, { matter: texture }),
  );
  const stepping = [0, 1].map((i) =>
    root.createBindGroup(stepLayout, { from: matter[i]!.texture, to: matter[1 - i]!.texture }),
  );
  let current = 0;
  let carries = false;

  const sampled = (texture: d.texture3d<d.F32>, at: d.v3f) => {
    'use gpu';
    return std.textureSampleLevel(texture, smooth.$, at / size, 0);
  };

  const trace = (at: d.v3f, dt: number) => {
    'use gpu';
    const scale = dt / h;
    const first = sampled(velocity.read.$, at).xyz * scale;
    const len = std.length(first);
    if (len <= 1) return at - first;
    const steps = std.clamp(std.ceil(len), 2, MOST_TRACE);
    let point = at - first / steps;
    for (let i = d.i32(1); i < d.i32(steps); i++) {
      point = point - (sampled(velocity.read.$, point).xyz * scale) / steps;
    }
    return point;
  };

  const solidNear = (at: d.v3f) => {
    'use gpu';
    return std.textureSampleLevel(solidVol.$, smooth.$, at / size, 0).x;
  };

  const spongeAt = (at: d.v3f) => {
    'use gpu';
    const wall = std.min(
      std.min(at.x, at.y),
      std.min(at.z, std.min(std.min(size.x - at.x, size.y - at.y), size.z - at.z)),
    );
    const deep = 1 - std.saturate(wall / 4.5);
    return std.exp(-SPONGE_RATE * STEP * deep * deep);
  };

  /** The velocity of the scan's own surface, which the air against it shares. */
  const scanMotion = (position: d.v3f) => {
    'use gpu';
    return std.cross(params.$.spin, position);
  };

  const plumeSource = (position: d.v3f) => {
    'use gpu';
    const p = params.$;
    if (p.emission <= 0.001) return d.f32(0);
    const dx = position.x - (low.x + 0.24);
    if (std.abs(dx) > 0.18) return d.f32(0);

    const yRel = position.y - 0.024 * std.sin(p.time * 0.34);
    const zRel = position.z - (-0.052 + 0.012 * std.cos(p.time * 0.26));
    if (std.abs(yRel) > 0.42 || std.abs(zRel) > 0.26) return d.f32(0);

    const envelope = std.exp(
      -(dx * dx) / (0.062 * 0.062) -
        (zRel * zRel) / (0.08 * 0.08) -
        (yRel * yRel) / (0.165 * 0.165),
    );
    const bands = 0.92 + 0.08 * std.cos(yRel * 14 + std.sin(p.time * 0.38) * 0.9);
    const q = position * d.vec3f(0.45, 0.85, 0.85) - d.vec3f(p.time * 0.14, 0, 0);
    const broad = std.textureSampleLevel(turbTex.$, turbRep.$, q, 0) - 0.5;
    const fold = std.smoothstep(-0.24, 0.24, broad.y + 0.38 * broad.w);
    return envelope * bands * (0.48 + 0.72 * fold) * (1 + p.pulse * 1.8) * p.emission * 4.5;
  };

  const buildSolidMask = kernel(({ id }) => {
    'use gpu';
    if (std.any(std.ge(id, count))) return;
    const cell = d.vec3i(id);
    if (std.textureLoad(solidVol.$, cell, 0).y > 0.5) {
      std.textureStore(masks.write.$, id, d.vec4f(ALL_SOLID, 0, 0, 0));
      return;
    }
    let mask = d.u32(0);
    for (const k of tgpu.unroll([0, 1, 2, 3, 4, 5])) {
      const next = cell + STEPS[k];
      if (inside(next, cells) && std.textureLoad(solidVol.$, next, 0).y > 0.5) {
        mask |= d.u32(1 << k);
      }
    }
    std.textureStore(masks.write.$, id, d.vec4f(d.f32(mask), 0, 0, 0));
  });

  const findCurl = kernel(({ id }) => {
    'use gpu';
    if (std.any(std.ge(id, count))) return;
    const cell = d.vec3i(id);
    const dx = load(velocity.read.$, cell + STEPS[1]) - load(velocity.read.$, cell + STEPS[0]);
    const dy = load(velocity.read.$, cell + STEPS[3]) - load(velocity.read.$, cell + STEPS[2]);
    const dz = load(velocity.read.$, cell + STEPS[5]) - load(velocity.read.$, cell + STEPS[4]);
    const curl = d.vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) * (0.5 / h);
    std.textureStore(curls.write.$, id, d.vec4f(curl, std.length(curl)));
  });

  const advect = kernel(({ id }) => {
    'use gpu';
    if (std.any(std.ge(id, count))) return;
    const cell = d.vec3i(id);
    if (std.textureLoad(solidVol.$, cell, 0).y > 0.5) {
      std.textureStore(advected.write.$, id, d.vec4f(scanMotion(box.centerOf(id)), 1));
      return;
    }
    const p = params.$;
    const at = d.vec3f(cell) + 0.5;
    const back = trace(at, STEP);
    const forward = trace(at, -STEP);
    const wallProx = std.max(solidNear(at), std.max(solidNear(back), solidNear(forward)));
    let moved = macCormack(
      velocity.read.$,
      sampled(velocity.read.$, back),
      std.textureLoad(velocity.read.$, cell, 0),
      back,
      sampled(velocity.read.$, trace(forward, STEP)),
      1 - std.smoothstep(0.015, 0.22, wallProx),
    ).xyz;

    moved = std.mix(moved, avg6(velocity.read.$, cell).xyz, 0.06 + std.saturate(wallProx) * 0.28);

    const swirl = std.textureLoad(curls.read.$, cell, 0).xyz;
    const rise = d.vec3f(
      load(curls.read.$, cell + STEPS[1]).w - load(curls.read.$, cell + STEPS[0]).w,
      load(curls.read.$, cell + STEPS[3]).w - load(curls.read.$, cell + STEPS[2]).w,
      load(curls.read.$, cell + STEPS[5]).w - load(curls.read.$, cell + STEPS[4]).w,
    );
    const pos = box.centerOf(id);
    const confinement =
      std.cross(rise / (std.length(rise) + 1e-5), swirl) *
      (p.vorticity * h * std.smoothstep(-0.26, 0.35, pos.x));
    moved = (moved + confinement * STEP) * std.exp(-DRAG * STEP);

    const inlet = 1 - std.smoothstep(low.x + 0.08, low.x + 0.48, pos.x);
    if (inlet > 0.001) {
      const q = pos * 0.42 - d.vec3f(p.time * 0.12, 0, 0);
      const eddy = (std.textureSampleLevel(turbTex.$, turbRep.$, q, 0).xyz - 0.5) * 0.14;
      moved = std.mix(moved, (d.vec3f(1, 0, 0) + eddy) * WIND, 1 - std.exp(-inlet * 22 * STEP));
    }

    const outDist = std.min(
      size.x - at.x,
      std.min(std.min(at.y, size.y - at.y), std.min(at.z, size.z - at.z)),
    );
    const outDeep = 1 - std.saturate(outDist / 4);
    std.textureStore(
      advected.write.$,
      id,
      d.vec4f(moved * std.exp(-SPONGE_RATE * 0.5 * STEP * outDeep * outDeep), 0),
    );
  });

  const neighbour = (cell: d.v3i, offset: d.v3i, own: d.v3f) => {
    'use gpu';
    const next = cell + offset;
    if (!inside(next, cells)) return d.vec3f(own);
    return std.textureLoad(advected.read.$, next, 0).xyz;
  };

  const divergence = kernel(({ id }) => {
    'use gpu';
    if (std.any(std.ge(id, count))) return;
    const cell = d.vec3i(id);
    const here = std.textureLoad(advected.read.$, cell, 0);
    if (here.w > 0.5) {
      std.textureStore(spread.$, id, d.vec4f());
      return;
    }
    const own = here.xyz;
    const outflow =
      (neighbour(cell, STEPS[1], own).x -
        neighbour(cell, STEPS[0], own).x +
        neighbour(cell, STEPS[3], own).y -
        neighbour(cell, STEPS[2], own).y +
        neighbour(cell, STEPS[5], own).z -
        neighbour(cell, STEPS[4], own).z) *
      0.5;
    std.textureStore(spread.$, id, d.vec4f(outflow, 0, 0, 0));
  });

  const pressureNear = (cell: d.v3i, offset: d.v3i, solidNeighbour: boolean, own: number) => {
    'use gpu';
    if (solidNeighbour) return own;
    const next = cell + offset;
    if (!inside(next, cells)) return d.f32(0);
    return std.textureLoad(pressure.$, next).x;
  };

  const project = kernel(({ id }) => {
    'use gpu';
    if (std.any(std.ge(id, count))) return;
    const cell = d.vec3i(id);
    const mask = d.u32(std.textureLoad(masks.read.$, cell, 0).x);
    const world = box.centerOf(id);
    const scan = scanMotion(world);
    if (mask === ALL_SOLID) {
      std.textureStore(velocity.write.$, id, d.vec4f(scan, 0));
      return;
    }
    const own = std.textureLoad(pressure.$, cell).x;
    let moved = d.vec3f(std.textureLoad(advected.read.$, cell, 0).xyz);
    for (const axis of tgpu.unroll([0, 1, 2])) {
      const before = isSolid(mask, 1 << (axis * 2));
      const after = isSolid(mask, 2 << (axis * 2));
      const near =
        pressureNear(cell, STEPS[axis * 2 + 1], after, own) -
        pressureNear(cell, STEPS[axis * 2], before, own);
      moved[axis] = moved[axis] - near * 0.5;
      if (after) moved[axis] = std.min(moved[axis], scan[axis]);
      if (before) moved[axis] = std.max(moved[axis], scan[axis]);
    }
    const hullSample = voxelizer.hullNormalAt(world);
    const slip = std.smoothstep(0.14, 0.68, hullSample.w);
    if (slip > 0.001) {
      moved = moved - hullSample.xyz * (std.min(0, std.dot(moved - scan, hullSample.xyz)) * slip);
    }
    std.textureStore(velocity.write.$, id, d.vec4f(moved, 0));
  });

  const predictMatter = kernel(({ id }) => {
    'use gpu';
    if (std.any(std.ge(id, fineCount))) return;
    const at = (d.vec3f(id) + 0.5) / DETAIL;
    if (std.textureLoad(solidVol.$, d.vec3i(at), 0).y > 0.5) {
      std.textureStore(predictedMatter.write.$, id, d.vec4f());
      return;
    }
    const back = trace(at, STEP);
    if (sampled(averaged.read.$, back).x < FAINT * 0.5) {
      std.textureStore(predictedMatter.write.$, id, d.vec4f());
      return;
    }
    std.textureStore(predictedMatter.write.$, id, sampled(matterLayout.$.matter, back));
  });

  const carried = tgpu.workgroupVar(d.arrayOf(d.f32, WORKGROUP[0] * WORKGROUP[1] * WORKGROUP[2]));

  const advectMatter = tgpu.computeFn({
    workgroupSize: [...WORKGROUP],
    in: { id: d.builtin.globalInvocationId, local: d.builtin.localInvocationId },
  })(({ id, local }) => {
    'use gpu';
    const inBox = std.all(std.lt(id, fineCount));
    const at = (d.vec3f(id) + 0.5) / DETAIL;
    let density = d.f32(0);
    if (inBox && std.textureLoad(solidVol.$, d.vec3i(at), 0).y <= 0.5) {
      const predicted = std.textureLoad(predictedMatter.read.$, id, 0);
      const added = plumeSource(low + at * h) * STEP;
      const keep = spongeAt(at);
      if (predicted.x < FAINT) {
        density = added * keep;
      } else {
        const back = trace(at, STEP);
        const forward = trace(at, -STEP);
        const wallProx = std.max(solidNear(at), std.max(solidNear(back), solidNear(forward)));
        let moved = macCormackFine(
          stepLayout.$.from,
          predicted,
          std.textureLoad(stepLayout.$.from, d.vec3i(id), 0),
          back,
          sampled(predictedMatter.read.$, forward),
          1 - std.smoothstep(0.01, 0.2, wallProx),
        ).x;
        if (wallProx > 0.02) {
          moved = std.mix(
            moved,
            avg6(predictedMatter.read.$, d.vec3i(id)).x,
            std.saturate(wallProx * 0.28),
          );
        }
        density = std.max((moved + added) * std.exp(-SMOKE_DECAY * STEP) * keep, 0);
      }
    }
    if (inBox) std.textureStore(stepLayout.$.to, id, d.vec4f(density, 0, 0, 0));
    carried.$[slotOf(local)] = density;
    std.workgroupBarrier();
    const corner = d.vec3u(
      std.intdiv(id.x, DETAIL),
      std.intdiv(id.y, DETAIL),
      std.intdiv(id.z, DETAIL),
    );
    const first = local.x % DETAIL === 0 && local.y % DETAIL === 0 && local.z % DETAIL === 0;
    if (first && std.all(std.lt(corner, count))) {
      let sum = d.f32(0);
      for (const z of tgpu.unroll([0, 1])) {
        for (const y of tgpu.unroll([0, 1])) {
          for (const x of tgpu.unroll([0, 1])) sum += carried.$[slotOf(local + d.vec3u(x, y, z))];
        }
      }
      std.textureStore(averaged.write.$, corner, d.vec4f(sum / DETAIL ** 3, 0, 0, 0));
    }
  });

  const startWind = kernel(({ id }) => {
    'use gpu';
    if (std.any(std.ge(id, count))) return;
    std.textureStore(velocity.write.$, id, d.vec4f(WIND, 0, 0, 0));
  });

  const kernels = {
    mask: root.createComputePipeline({ compute: buildSolidMask }),
    curl: root.createComputePipeline({ compute: findCurl }),
    advect: root.createComputePipeline({ compute: advect }),
    divergence: root.createComputePipeline({ compute: divergence }),
    project: root.createComputePipeline({ compute: project }),
    predict: root.createComputePipeline({ compute: predictMatter }),
    matter: root.createComputePipeline({ compute: advectMatter }),
    start: root.createComputePipeline({ compute: startWind }),
  };

  const cellGroups = groups(box.cells);
  const fineGroups = groups(fine);
  const predicting = reading.map((group) => kernels.predict.with(group));
  const carrying = stepping.map((group) => kernels.matter.with(group));

  const stepVelocity = (pass: TgpuComputePass) => {
    for (const each of [kernels.curl, kernels.advect, kernels.divergence]) {
      pass.setPipeline(each);
      dispatch(pass, cellGroups);
    }
    solver.solve(pass);
    pass.setPipeline(kernels.project);
    dispatch(pass, cellGroups);
  };

  const stepMatter = (pass: TgpuComputePass) => {
    pass.setPipeline(predicting[current]!);
    dispatch(pass, fineGroups);
    pass.setPipeline(carrying[current]!);
    dispatch(pass, fineGroups);
    current = 1 - current;
  };

  return {
    params,
    get matter() {
      return reading[current]!;
    },
    smokeAt: (position: d.v3f) => {
      'use gpu';
      const at = box.uvwOf(position);
      if (outside(at)) return d.f32(0);
      return std.textureSampleLevel(matterLayout.$.matter, smooth.$, at, 0).x;
    },
    averaged: averaged.read,
    initAsync: (compile = pipelines.compile) => compile([...Object.values(kernels), solver]),
    updateMasks(pass: TgpuComputePass) {
      pass.setPipeline(kernels.mask);
      dispatch(pass, cellGroups);
      solver.updateMasks(pass);
    },
    /** Sets all the air moving at the wind's speed. */
    start(pass: TgpuComputePass) {
      pass.setPipeline(kernels.start);
      dispatch(pass, cellGroups);
    },
    /**
     * Records the next half of a step, the air's motion or the smoke it carries, and returns
     * whether the smoke moved.
     */
    halfStep(pass: TgpuComputePass) {
      const moves = carries;
      carries = !carries;
      (moves ? stepMatter : stepVelocity)(pass);
      return moves;
    },
    destroy() {
      for (const each of [velocity, advected, curls, averaged, predictedMatter, ...matter]) {
        each.texture.destroy();
      }
      params.buffer.destroy();
      solver.destroy();
    },
  };
}

export type PlumeFluid = ReturnType<typeof createPlumeFluid>;

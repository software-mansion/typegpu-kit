import { pipelines } from '@typegpu/kit';
import type * as splats from '@typegpu/kit/splats';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { dispatch, groups, inside, kernel, STEPS, volume } from './cells.ts';

type Vec3 = readonly [number, number, number];

const THREADS = 256;
const SOLID_WEIGHT = 190;
const NEIGHBOR_WEIGHT = 115;
const MAX_AXIS = 0.048;

const rotateVec = (q: d.v4f, v: d.v3f) => {
  'use gpu';
  const t = std.cross(q.xyz, v) * 2;
  return v + t * q.w + std.cross(q.xyz, t);
};

const mulQuat = (a: d.v4f, b: d.v4f) => {
  'use gpu';
  return d.vec4f(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  );
};

const BakeParams = d.struct({ count: d.u32 });

/**
 * GPU splat-to-voxel obstacle and smooth normal baker. Scatters oriented 3D ellipsoid footprints,
 * closes pinholes, applies a 3-axis 5-tap Gaussian blur (`solid.x` = blurred occupancy, `solid.y` =
 * hard obstacle), and precomputes outward hull normals.
 */
export function createVoxelizer(root: TgpuRoot, cells: Vec3, origin: Vec3, cell: number) {
  const [nx, ny, nz] = cells;
  const total = nx * ny * nz;
  const box = d.vec3i(nx, ny, nz);
  const maxCell = d.vec3i(nx - 1, ny - 1, nz - 1);
  const low = d.vec3f(...origin);
  const invExtent = d.vec3f(1 / (nx * cell), 1 / (ny * cell), 1 / (nz * cell));
  const pair = root.device.features.has('texture-formats-tier1') ? 'rg16float' : 'rgba16float';

  const grid = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), total))
    .$usage('storage')
    .$name('plume voxel grid');
  const gridMut = grid.as('mutable');
  const params = root.createUniform(BakeParams, { count: 0 });
  const solid = volume(root, cells, pair, 'plume solid volume');
  const scratch = volume(root, cells, pair, 'plume solid scratch');
  const normals = volume(root, cells, 'rgba16float', 'plume hull normals');
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const cellGroups = groups(cells);
  const clearGroups = Math.ceil(total / THREADS);

  const cellIndex = (c: d.v3i) => {
    'use gpu';
    return d.u32(c.x + nx * (c.y + ny * c.z));
  };

  const clearGrid = tgpu.computeFn({
    workgroupSize: [THREADS],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x < total) std.atomicStore(gridMut.$[gid.x]!, 0);
  });

  const finalize = kernel(({ id }) => {
    'use gpu';
    if (id.x >= nx || id.y >= ny || id.z >= nz) return;
    const c = d.vec3i(id);
    const own = std.atomicLoad(gridMut.$[cellIndex(c)]!);
    let neighbors = d.u32(0);
    for (const k of tgpu.unroll([0, 1, 2, 3, 4, 5])) {
      const next = c + STEPS[k];
      if (inside(next, box) && std.atomicLoad(gridMut.$[cellIndex(next)]!) >= NEIGHBOR_WEIGHT) {
        neighbors += 1;
      }
    }
    const hard = std.select(
      d.f32(0),
      d.f32(1),
      (own >= SOLID_WEIGHT && neighbors >= 1) || neighbors >= 4,
    );
    std.textureStore(
      scratch.write.$,
      id,
      d.vec4f(std.max(hard, std.saturate(d.f32(own) / SOLID_WEIGHT)), hard, 0, 0),
    );
  });

  const blurAxis = (from: ReturnType<typeof volume>, to: ReturnType<typeof volume>, step: d.v3i) =>
    kernel(({ id }) => {
      'use gpu';
      if (id.x >= nx || id.y >= ny || id.z >= nz) return;
      const p = d.vec3i(id);
      const c0 = std.textureLoad(from.read.$, p, 0);
      const sm =
        (std.textureLoad(from.read.$, std.clamp(p - step * 2, d.vec3i(), maxCell), 0).x +
          std.textureLoad(from.read.$, std.clamp(p + step * 2, d.vec3i(), maxCell), 0).x) *
          0.0625 +
        (std.textureLoad(from.read.$, std.clamp(p - step, d.vec3i(), maxCell), 0).x +
          std.textureLoad(from.read.$, std.clamp(p + step, d.vec3i(), maxCell), 0).x) *
          0.25 +
        c0.x * 0.375;
      std.textureStore(to.write.$, id, d.vec4f(sm, c0.y, 0, 0));
    });

  const axisGrad = (p: d.v3i, axis: d.v3i) => {
    'use gpu';
    const d1 =
      std.textureLoad(solid.read.$, std.clamp(p + axis, d.vec3i(), maxCell), 0).x -
      std.textureLoad(solid.read.$, std.clamp(p - axis, d.vec3i(), maxCell), 0).x;
    const d2 =
      std.textureLoad(solid.read.$, std.clamp(p + axis * 2, d.vec3i(), maxCell), 0).x -
      std.textureLoad(solid.read.$, std.clamp(p - axis * 2, d.vec3i(), maxCell), 0).x;
    return -(d1 * 0.65 + d2 * 0.35);
  };

  const buildNormals = kernel(({ id }) => {
    'use gpu';
    if (id.x >= nx || id.y >= ny || id.z >= nz) return;
    const p = d.vec3i(id);
    const g = d.vec3f(
      axisGrad(p, d.vec3i(1, 0, 0)),
      axisGrad(p, d.vec3i(0, 1, 0)),
      axisGrad(p, d.vec3i(0, 0, 1)),
    );
    const len = std.length(g);
    const world = low + (d.vec3f(id) + 0.5) * cell;
    const radial = world / std.max(std.length(world), 1e-4);
    let n = std.select(radial, g / std.max(len, 1e-4), len > 0.008);
    n = std.normalize(std.mix(radial, n, std.smoothstep(-0.25, 0.2, std.dot(n, radial))));
    std.textureStore(normals.write.$, id, d.vec4f(n, std.textureLoad(solid.read.$, p, 0).x));
  });

  const clearPipe = root
    .createComputePipeline({ compute: clearGrid })
    .$name('plume-voxelize-clear');
  const cellPipes = [
    root.createComputePipeline({ compute: finalize }).$name('plume-voxelize-close'),
    root.createComputePipeline({ compute: blurAxis(scratch, solid, d.vec3i(1, 0, 0)) }),
    root.createComputePipeline({ compute: blurAxis(solid, scratch, d.vec3i(0, 1, 0)) }),
    root.createComputePipeline({ compute: blurAxis(scratch, solid, d.vec3i(0, 0, 1)) }),
    root.createComputePipeline({ compute: buildNormals }).$name('plume-voxelize-normals'),
  ];

  const prepare = (cloud: Pick<splats.Splats, 'capacity' | 'gpu' | 'settings'>) => {
    const settingsUni = cloud.settings;
    const scatter = tgpu.computeFn({
      workgroupSize: [THREADS],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= params.$.count) return;
      const s = cloud.gpu.splat(gid.x);
      if (s.opacity < 0.18) return;

      const cfg = settingsUni.$;
      const cq = std.normalize(cfg.rotation);
      const center = rotateVec(cq, s.position * cfg.size) + cfg.position;
      const wq = mulQuat(cq, std.normalize(s.rotation));
      const invQ = d.vec4f(-wq.x, -wq.y, -wq.z, wq.w);
      const ws = std.clamp(
        s.scale * (std.abs(cfg.size) * 0.9),
        d.vec3f(cell * 0.62),
        d.vec3f(Math.max(MAX_AXIS, cell * 1.1)),
      );
      const invWs = d.vec3f(1) / ws;
      const extentVec =
        std.abs(rotateVec(wq, d.vec3f(ws.x, 0, 0))) +
        std.abs(rotateVec(wq, d.vec3f(0, ws.y, 0))) +
        std.abs(rotateVec(wq, d.vec3f(0, 0, ws.z)));

      const minC = std.max(d.vec3i(), d.vec3i(std.floor((center - extentVec - low) / cell)));
      const maxC = std.min(maxCell, d.vec3i(std.floor((center + extentVec - low) / cell)));
      if (minC.x > maxC.x || minC.y > maxC.y || minC.z > maxC.z) return;

      const weight = d.u32(std.round(std.min(s.opacity, 1) * 255));
      if (weight === 0) return;

      for (let z = minC.z; z <= maxC.z; z++) {
        for (let y = minC.y; y <= maxC.y; y++) {
          for (let x = minC.x; x <= maxC.x; x++) {
            const p = low + (d.vec3f(d.f32(x), d.f32(y), d.f32(z)) + 0.5) * cell;
            const local = rotateVec(invQ, p - center) * invWs;
            if (std.dot(local, local) <= 1.15) {
              std.atomicAdd(gridMut.$[cellIndex(d.vec3i(x, y, z))]!, weight);
            }
          }
        }
      }
    });

    const pipe = root.createComputePipeline({ compute: scatter }).$name('plume-voxelize-splats');
    return {
      pipe,
      count: cloud.capacity,
      groups: Math.ceil(cloud.capacity / THREADS),
      initAsync: (compile = pipelines.compile) => compile([pipe]),
    };
  };

  const hullNormalAt = (world: d.v3f) => {
    'use gpu';
    const uvw = (world - low) * invExtent;
    if (std.any(std.lt(uvw, d.vec3f())) || std.any(std.gt(uvw, d.vec3f(1)))) {
      return d.vec4f(std.normalize(world + d.vec3f(0, 1e-4, 0)), 0);
    }
    const sample = std.textureSampleLevel(normals.read.$, smooth.$, uvw, 0);
    const len = std.length(sample.xyz);
    const n = std.select(
      std.normalize(world + d.vec3f(0, 1e-4, 0)),
      sample.xyz / std.max(len, 1e-4),
      len > 1e-3,
    );
    return d.vec4f(n, sample.w);
  };

  const shadowRay = (world: d.v3f, normal: d.v3f, lampPos: d.v3f) => {
    'use gpu';
    const delta = lampPos - world;
    const dist = std.max(std.length(delta), 0.01);
    const dir = delta / dist;
    if (std.dot(normal, dir) < -0.15) return d.f32(1);
    const start = world + normal * (cell * 1.45) + dir * (cell * 0.85);
    let occ = d.f32(0);
    let travel = d.f32(0.025);
    for (let k = d.i32(0); k < 8; k++) {
      if (travel >= dist) break;
      const step = 0.03 + d.f32(k) * 0.012;
      const uvw = (start + dir * travel - low) * invExtent;
      if (std.any(std.lt(uvw, d.vec3f())) || std.any(std.gt(uvw, d.vec3f(1)))) break;
      const density = std.textureSampleLevel(solid.read.$, smooth.$, uvw, 0).x;
      occ += std.max(0, density - 0.16) * step * std.smoothstep(0.02, 0.09, travel) * 14;
      travel += step;
    }
    return std.exp(-occ);
  };

  return {
    volume: solid.read,
    hullNormalAt,
    shadowRay,
    prepare,
    writeCount(count: number) {
      params.write({ count });
    },
    bake(pass: TgpuComputePass, target: ReturnType<typeof prepare>) {
      pass.setPipeline(clearPipe);
      pass.dispatchWorkgroups(clearGroups);
      pass.setPipeline(target.pipe);
      pass.dispatchWorkgroups(target.groups);
      for (const pipe of cellPipes) {
        pass.setPipeline(pipe);
        dispatch(pass, cellGroups);
      }
    },
    initAsync: (compile = pipelines.compile) => compile([clearPipe, ...cellPipes]),
    destroy() {
      grid.destroy();
      params.buffer.destroy();
      solid.texture.destroy();
      scratch.texture.destroy();
      normals.texture.destroy();
    },
  };
}

export type Voxelizer = ReturnType<typeof createVoxelizer>;
export type PreparedVoxel = ReturnType<Voxelizer['prepare']>;

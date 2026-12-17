import { frames, pipelines, readback, type Frame } from '@typegpu/kit';
import * as splats from '@typegpu/kit/splats';
import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';

// 5 cm cells, 20 cm ground tiles of 4 × 4 cells, 512 vertical 2.5 cm bins
const NX = 512;
const NZ = 384;
const CELLS = NX * NZ;
const GX = NX / 4;
const GZ = NZ / 4;
const GROUND_TILES = GX * GZ;
const Y_WORDS = 16;
const Y_BINS = Y_WORDS * 32;

const BASE_H = 0.05;
const BASE_DY = 0.025;
const RADIUS = 0.26;
const TARGET_CLEAR = RADIUS + 0.006;
const STEP = 0.11;
const HEIGHT = 1.8;
const REACH = 10;
const MAX_D2 = REACH * REACH;
const MAX_AXIS = 0.12;
// Above the 255 a single splat can add, so an isolated floater never turns solid
const SOLID_WEIGHT = 320;
const THREADS = 256;

const FieldParams = d.struct({
  origin: d.vec3f,
  h: d.f32,
  dy: d.f32,
  count: d.u32,
  step: d.f32,
  height: d.f32,
  ready: d.u32,
});

const FieldArray = d.arrayOf(d.u32, CELLS);
// Ground bitfields (GROUND_TILES × Y_WORDS) and cell weights share one size
const ScratchArray = d.arrayOf(d.atomic(d.u32), CELLS);

export interface Lattice {
  readonly originX: number;
  readonly originY: number;
  readonly originZ: number;
  readonly h: number;
  readonly dy: number;
}

/**
 * The baked collision field, made before its cloud so the cloud's hooks can read `shade` and
 * `params`. Each cell packs its squared distance to a wall in cells and its f16 floor height.
 */
export interface CollisionField extends Disposable {
  readonly lattice: Lattice;
  readonly buffer: TgpuBuffer<typeof FieldArray> & StorageFlag;
  readonly params: TgpuUniform<typeof FieldParams>;
  /** Tints walls, the floor, the clearance contour and the player's footprint near `eye`. */
  readonly shade: (color: d.v3f, worldPos: d.v3f, eye: d.v3f) => d.v3f;
  destroy(): void;
}

export interface SplatCollider extends Disposable {
  readonly ready: boolean;
  /** Solid 5 cm cells in the baked field. */
  readonly solidCount: number;
  /** Advances the one-shot bake: a ground pass and readback, then a field pass and readback. */
  record(frame: Frame): void;
  ground(x: number, z: number): number;
  /** Moves `eye` by `vel` for `dt`, sliding along walls; returns whether it touched one. */
  move(eye: [number, number, number], vel: [number, number, number], dt: number): boolean;
  /** The nearest ground-supported point with `clearance` around `target`. */
  findClear(
    target: readonly [number, number, number],
    clearance?: number,
  ): [number, number, number];
  initAsync(compile?: pipelines.Compile): Promise<void>;
  destroy(): void;
}

const snap = (v: number, step: number) => Math.floor(v / step) * step;

/** A world-snapped lattice covering `bounds` with a 12-cell border. */
function computeLattice({ min, max }: splats.Bounds): Lattice {
  const h = Math.max(BASE_H, (max[0] - min[0]) / (NX - 24), (max[2] - min[2]) / (NZ - 24));
  const dy = Math.max(BASE_DY, (max[1] - min[1]) / (Y_BINS - 8));
  return {
    originX: snap((min[0] + max[0]) * 0.5 - NX * h * 0.5, h),
    originY: snap(min[1] - 4 * dy, dy),
    originZ: snap((min[2] + max[2]) * 0.5 - NZ * h * 0.5, h),
    h,
    dy,
  };
}

/** Quadratic B-spline weights of the three cells around a sample `t` into its cell. */
const spline = (t: number) => {
  'use gpu';
  return d.vec3f(0.5 * (1 - t) * (1 - t), 0.75 - (t - 0.5) * (t - 0.5), 0.5 * t * t);
};

export function createField(
  root: TgpuRoot,
  bounds: splats.Bounds,
  label = 'splat-field',
): CollisionField {
  const lattice = computeLattice(bounds);
  const buffer = root.createBuffer(FieldArray).$usage('storage').$name(`${label}-data`);
  const read = buffer.as('readonly');
  const params = root.createUniform(FieldParams, {
    origin: d.vec3f(lattice.originX, lattice.originY, lattice.originZ),
    h: lattice.h,
    dy: lattice.dy,
    count: 0,
    step: STEP,
    height: HEIGHT,
    ready: 0,
  });

  const shade = (color: d.v3f, worldPos: d.v3f, eye: d.v3f) => {
    'use gpu';
    const fp = params.$;
    if (fp.ready === 0) return d.vec3f(color);
    const fx = (worldPos.x - fp.origin.x) / fp.h;
    const fz = (worldPos.z - fp.origin.z) / fp.h;
    if (fx < 0 || fx >= NX || fz < 0 || fz >= NZ) return d.vec3f(color);

    const cx = d.i32(std.floor(fx));
    const cz = d.i32(std.floor(fz));
    const word = read.$[d.u32(cz * NX + cx)]!;
    const floor = std.unpack2x16float(word).y;
    const horiz = std.length(d.vec2f(worldPos.x - eye.x, worldPos.z - eye.z));

    // Walls within the body's height
    if ((word & 127) === 0 && worldPos.y > floor + fp.step && worldPos.y < floor + fp.height) {
      const near = std.smoothstep(4.0, 0.45, horiz);
      const orange = std.mix(d.vec3f(0.95, 0.48, 0.1), d.vec3f(1.0, 0.24, 0.12), near);
      return std.mix(color, orange, 0.48 + near * 0.32);
    }
    if (std.abs(worldPos.y - floor) > 0.14) return d.vec3f(color);

    let out = std.mix(color, d.vec3f(0.18, 0.78, 0.9), 0.22);
    if (horiz < 3.6) {
      const wx = spline(fx - d.f32(cx));
      const wz = spline(fz - d.f32(cz));
      let dist = d.f32(0);
      for (let dz = 0; dz < 3; dz++) {
        const row = std.clamp(cz + dz - 1, 0, NZ - 1) * NX;
        for (let dx = 0; dx < 3; dx++) {
          const cell = read.$[d.u32(row + std.clamp(cx + dx - 1, 0, NX - 1))]!;
          dist = dist + wx[dx]! * wz[dz]! * fp.h * std.sqrt(d.f32(cell & 127));
        }
      }
      const contour = std.smoothstep(0.036, 0.008, std.abs(dist - TARGET_CLEAR));
      out = std.mix(out, d.vec3f(1.0, 0.18, 0.14), contour * 0.88);
      if (horiz <= RADIUS) {
        const ring = std.smoothstep(0.03, 0.005, std.abs(horiz - RADIUS));
        out = std.mix(out, d.vec3f(1), 0.35 + ring * 0.55);
      }
    }
    return out;
  };

  let destroyed = false;
  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    buffer.destroy();
    params.buffer.destroy();
  };
  return { lattice, buffer, params, shade, destroy, [Symbol.dispose]: destroy };
}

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

/**
 * Finds the walkable floor in the bins where two flat splats landed in one tile: the densest
 * height below the eye, flooded across tiles in steps of at most 3 bins so ceilings and raised
 * furniture stay out, then spread into the holes.
 */
function extractGround(
  bits: Uint32Array,
  lattice: Lattice,
  bounds: splats.Bounds,
  eye: readonly [number, number, number],
) {
  const has = (tile: number, bin: number) =>
    ((bits[tile * Y_WORDS + (bin >>> 5)]! >>> (bin & 31)) & 1) !== 0;
  const hist = new Uint32Array(Y_BINS);
  for (let w = 0; w < bits.length; w++) {
    for (let mask = bits[w]!; mask !== 0; mask &= mask - 1) {
      hist[((w % Y_WORDS) << 5) + 31 - Math.clz32(mask & -mask)]!++;
    }
  }

  const inside =
    eye[0] >= bounds.min[0] &&
    eye[0] <= bounds.max[0] &&
    eye[2] >= bounds.min[2] &&
    eye[2] <= bounds.max[2];
  // Below the eye, or the lower 65% of the capture for an eye outside it
  const top = inside ? eye[1] - 0.35 : bounds.min[1] + (bounds.max[1] - bounds.min[1]) * 0.65;
  const maxBin = Math.max(
    1,
    Math.min(Y_BINS - 2, Math.floor((top - lattice.originY) / lattice.dy)),
  );
  let best = -1;
  let bestScore = 0;
  for (let b = 1; b <= maxBin; b++) {
    const sum = hist[b - 1]! + hist[b]! + hist[b + 1]!;
    if (sum > bestScore) [best, bestScore] = [b, sum];
  }

  const heights = new Float32Array(GROUND_TILES);
  const supported = new Uint8Array(GROUND_TILES);
  if (best < 0 || bestScore < 4) {
    heights.fill(inside ? Math.max(bounds.min[1], eye[1] - 1.65) : bounds.min[1]);
    return { heights, supported };
  }

  const bins = new Int16Array(GROUND_TILES).fill(-1);
  const queue = new Int32Array(GROUND_TILES);
  let tail = 0;
  const flood = (binOf: (from: number, to: number) => number) => {
    for (let head = 0; head < tail; head++) {
      const cur = queue[head]!;
      const x = cur % GX;
      for (const next of [x > 0 ? cur - 1 : -1, x < GX - 1 ? cur + 1 : -1, cur - GX, cur + GX]) {
        if (next < 0 || next >= GROUND_TILES || bins[next]! >= 0) continue;
        const bin = binOf(cur, next);
        if (bin < 0) continue;
        bins[next] = bin;
        queue[tail++] = next;
      }
    }
  };

  for (let tile = 0; tile < GROUND_TILES; tile++) {
    const pick = [best, best - 1, best + 1].find((b) => has(tile, b));
    if (pick === undefined) continue;
    bins[tile] = pick;
    queue[tail++] = tile;
  }
  // 4-connected, at most ±3 bins (±7.5 cm) per 20 cm tile, the nearest bin first
  flood((from, to) => {
    const at = bins[from]!;
    let chosen = -1;
    for (let b = Math.max(0, at - 3); b <= Math.min(Y_BINS - 1, at + 3); b++) {
      if (has(to, b) && (chosen < 0 || Math.abs(b - at) < Math.abs(chosen - at))) chosen = b;
    }
    return chosen;
  });
  tail = 0;
  for (let tile = 0; tile < GROUND_TILES; tile++) {
    if (bins[tile]! < 0) continue;
    supported[tile] = 1;
    queue[tail++] = tile;
  }
  flood((from) => bins[from]!);

  for (let tile = 0; tile < GROUND_TILES; tile++) {
    heights[tile] = lattice.originY + (bins[tile]! + 0.5) * lattice.dy;
  }
  return { heights, supported };
}

export interface ColliderOptions {
  readonly bounds: splats.Bounds;
  readonly initialEye: readonly [number, number, number];
  readonly label?: string;
}

/**
 * Bakes a walkable ground heightfield and a 2D clearance field from a cloud's splats once, in
 * five dispatches over two passes and two readbacks, then frees its scratch buffers, so walking
 * runs on the CPU against a C¹ B-spline of the clearance.
 */
export function createCollider(
  root: TgpuRoot,
  cloud: Pick<splats.Splats, 'capacity' | 'gpu' | 'settings'>,
  field: CollisionField,
  options: ColliderOptions,
): SplatCollider {
  const { bounds, initialEye, label = 'splat-collider' } = options;
  const { lattice } = field;
  const scratchA = root.createBuffer(ScratchArray).$usage('storage');
  const scratchB = root.createBuffer(ScratchArray).$usage('storage');
  const groundBuf = root.createBuffer(d.arrayOf(d.f32, GROUND_TILES)).$usage('storage');
  const scratchAMut = scratchA.as('mutable');
  const scratchBMut = scratchB.as('mutable');
  const groundRead = groundBuf.as('readonly');
  const fieldMut = field.buffer.as('mutable');
  const paramsUni = field.params;
  const settingsUni = cloud.settings;

  const groundAt = (cx: number, cz: number) => {
    'use gpu';
    const ux = (d.f32(cx) + 0.5) * 0.25 - 0.5;
    const uz = (d.f32(cz) + 0.5) * 0.25 - 0.5;
    const x0 = std.clamp(d.i32(std.floor(ux)), 0, GX - 1);
    const z0 = std.clamp(d.i32(std.floor(uz)), 0, GZ - 1);
    const x1 = std.min(x0 + 1, GX - 1);
    const z1 = std.min(z0 + 1, GZ - 1);
    const fx = std.saturate(ux - d.f32(x0));
    const g0 = std.mix(groundRead.$[d.u32(z0 * GX + x0)]!, groundRead.$[d.u32(z0 * GX + x1)]!, fx);
    const g1 = std.mix(groundRead.$[d.u32(z1 * GX + x0)]!, groundRead.$[d.u32(z1 * GX + x1)]!, fx);
    return std.mix(g0, g1, std.saturate(uz - d.f32(z0)));
  };
  const toWorld = (p: d.v3f) => {
    'use gpu';
    const cfg = settingsUni.$;
    return rotateVec(std.normalize(cfg.rotation), p * cfg.size) + cfg.position;
  };
  const splatCount = () => {
    'use gpu';
    return paramsUni.$.count;
  };
  const cellCount = () => {
    'use gpu';
    return d.u32(CELLS);
  };
  const kernel = (name: string, limit: () => number, body: (idx: number) => void) =>
    root
      .createComputePipeline({
        compute: tgpu.computeFn({
          workgroupSize: [THREADS],
          in: { gid: d.builtin.globalInvocationId },
        })(({ gid }) => {
          'use gpu';
          if (gid.x >= limit()) return;
          body(gid.x);
        }),
      })
      .$name(`${label}-${name}`);

  // Marks each flat splat's height bin in its ground tile; a bin seen twice goes to scratch B
  const groundPipe = kernel('ground', splatCount, (idx) => {
    'use gpu';
    const fp = paramsUni.$;
    const s = cloud.gpu.splat(idx);
    if (s.opacity < 0.25) return;
    const n = rotateVec(std.normalize(settingsUni.$.rotation), splats.normalOf(s));
    if (std.abs(n.y) < 0.85) return;
    const p = toWorld(s.position);
    const tx = d.i32(std.floor((p.x - fp.origin.x) / (4 * fp.h)));
    const tz = d.i32(std.floor((p.z - fp.origin.z) / (4 * fp.h)));
    const bin = d.i32(std.floor((p.y - fp.origin.y) / fp.dy));
    if (tx < 0 || tx >= GX || tz < 0 || tz >= GZ || bin < 0 || bin >= Y_BINS) return;
    const word = d.u32(tz * GX + tx) * Y_WORDS + (d.u32(bin) >>> 5);
    const bit = d.u32(1) << (d.u32(bin) & 31);
    if ((std.atomicOr(scratchAMut.$[word]!, bit) & bit) !== 0) {
      std.atomicOr(scratchBMut.$[word]!, bit);
    }
  });

  // Adds each splat's opacity to the cells where its ellipsoid's vertical chord crosses the body
  const scatterPipe = kernel('scatter', splatCount, (idx) => {
    'use gpu';
    const fp = paramsUni.$;
    const s = cloud.gpu.splat(idx);
    if (s.opacity < 0.14) return;
    const cfg = settingsUni.$;
    const p = toWorld(s.position);
    const wq = mulQuat(std.normalize(cfg.rotation), std.normalize(s.rotation));
    const ws = std.min(s.scale * std.abs(cfg.size), d.vec3f(MAX_AXIS));
    const m = d.mat3x3f(
      rotateVec(wq, d.vec3f(ws.x, 0, 0)),
      rotateVec(wq, d.vec3f(0, ws.y, 0)),
      rotateVec(wq, d.vec3f(0, 0, ws.z)),
    );
    const cov = m * std.transpose(m);
    const reg = 0.5 * fp.h * fp.h;
    const A = cov.columns[0].x + reg;
    const B = cov.columns[0].z;
    const C = cov.columns[2].z + reg;
    const syx = cov.columns[0].y;
    const syz = cov.columns[2].y;
    const det = A * C - B * B;
    if (det <= 1e-10) return;
    const inv = 1 / det;

    const rx = std.sqrt(A);
    const rz = std.sqrt(C);
    const minX = std.max(0, d.i32(std.floor((p.x - rx - fp.origin.x) / fp.h)));
    const maxX = std.min(NX - 1, d.i32(std.floor((p.x + rx - fp.origin.x) / fp.h)));
    const minZ = std.max(0, d.i32(std.floor((p.z - rz - fp.origin.z) / fp.h)));
    const maxZ = std.min(NZ - 1, d.i32(std.floor((p.z + rz - fp.origin.z) / fp.h)));
    if (minX > maxX || minZ > maxZ) return;
    const varY = std.max(
      0,
      cov.columns[1].y - (syx * syx * C + syz * syz * A - 2 * syx * syz * B) * inv,
    );
    const weight = d.u32(std.round(std.min(s.opacity, 1) * 255));
    if (weight === 0) return;

    for (let cz = minZ; cz <= maxZ; cz++) {
      const dz = fp.origin.z + (d.f32(cz) + 0.5) * fp.h - p.z;
      for (let cx = minX; cx <= maxX; cx++) {
        const dx = fp.origin.x + (d.f32(cx) + 0.5) * fp.h - p.x;
        const ax = (C * dx - B * dz) * inv;
        const az = (A * dz - B * dx) * inv;
        const q = dx * ax + dz * az;
        if (q > 1) continue;
        const centerY = p.y + syx * ax + syz * az;
        const extY = std.sqrt(std.max(0, 1 - q) * varY);
        const floor = groundAt(cx, cz);
        if (centerY + extY <= floor + fp.step || centerY - extY >= floor + fp.height) continue;
        std.atomicAdd(scratchAMut.$[d.u32(cz * NX + cx)]!, weight);
      }
    }
  });

  // A cell is solid with enough weight and at least two solid-weight neighbours
  const filterPipe = kernel('filter', cellCount, (idx) => {
    'use gpu';
    if (std.atomicLoad(scratchAMut.$[idx]!) < SOLID_WEIGHT) {
      std.atomicStore(scratchBMut.$[idx]!, d.u32(0));
      return;
    }
    const cx = d.i32(idx % NX);
    const cz = d.i32(idx / NX);
    let neighbors = d.u32(0);
    for (let nz = std.max(cz - 1, 0); nz <= std.min(cz + 1, NZ - 1); nz++) {
      for (let nx = std.max(cx - 1, 0); nx <= std.min(cx + 1, NX - 1); nx++) {
        if (nx === cx && nz === cz) continue;
        if (std.atomicLoad(scratchAMut.$[d.u32(nz * NX + nx)]!) >= SOLID_WEIGHT) {
          neighbors = neighbors + 1;
        }
      }
    }
    std.atomicStore(scratchBMut.$[idx]!, std.select(d.u32(0), d.u32(1), neighbors >= 2));
  });

  // Squared distance in cells to the nearest solid cell, within REACH: rows, then columns
  const edtXPipe = kernel('edtx', cellCount, (idx) => {
    'use gpu';
    const cx = d.i32(idx % NX);
    const row = d.i32(idx / NX) * NX;
    let best = d.u32(MAX_D2);
    for (let nx = std.max(cx - REACH, 0); nx <= std.min(cx + REACH, NX - 1); nx++) {
      if (std.atomicLoad(scratchBMut.$[d.u32(row + nx)]!) !== 0) {
        best = std.min(best, d.u32((nx - cx) * (nx - cx)));
      }
    }
    std.atomicStore(scratchAMut.$[idx]!, best);
  });

  const edtZPipe = kernel('edtz', cellCount, (idx) => {
    'use gpu';
    const cx = d.i32(idx % NX);
    const cz = d.i32(idx / NX);
    let best = d.u32(MAX_D2);
    for (let nz = std.max(cz - REACH, 0); nz <= std.min(cz + REACH, NZ - 1); nz++) {
      const along = std.atomicLoad(scratchAMut.$[d.u32(nz * NX + cx)]!);
      best = std.min(best, along + d.u32((nz - cz) * (nz - cz)));
    }
    const floor = std.pack2x16float(d.vec2f(0, groundAt(cx, cz))) & d.u32(0xffff0000);
    fieldMut.$[idx] = best | floor;
  });

  const groundReadback = readback.create(root, scratchB, { as: Uint32Array, staging: 1 });
  const fieldReadback = readback.create(root, field.buffer, { as: Uint32Array, staging: 1 });

  let groundHeights = new Float32Array(GROUND_TILES);
  let groundSupported = new Uint8Array(GROUND_TILES);
  const distField = new Float32Array(CELLS);
  let solidCells = 0;
  let destroyed = false;
  let tempFreed = false;
  const freeTemp = () => {
    if (tempFreed) return;
    tempFreed = true;
    for (const each of [groundReadback, fieldReadback, scratchA, scratchB, groundBuf]) {
      each.destroy();
    }
  };

  const splatGroups = Math.ceil(cloud.capacity / THREADS);
  const cellGroups = Math.ceil(CELLS / THREADS);
  const stages = [
    {
      readback: groundReadback,
      dispatch(frame: Frame) {
        paramsUni.patch({ count: cloud.capacity, ready: 0 });
        const enc = root.unwrap(frame.encoder);
        enc.clearBuffer(root.unwrap(scratchA));
        enc.clearBuffer(root.unwrap(scratchB));
        const pass = frame.encoder.beginComputePass({ label: `${label}-ground` });
        pass.setPipeline(groundPipe);
        pass.dispatchWorkgroups(splatGroups);
        pass.end();
      },
      done(bits: Uint32Array) {
        const extracted = extractGround(bits, lattice, bounds, initialEye);
        groundHeights = extracted.heights;
        groundSupported = extracted.supported;
        groundBuf.write(groundHeights.buffer);
      },
    },
    {
      readback: fieldReadback,
      dispatch(frame: Frame) {
        root.unwrap(frame.encoder).clearBuffer(root.unwrap(scratchA));
        const pass = frame.encoder.beginComputePass({ label: `${label}-field` });
        for (const [pipe, groups] of [
          [scatterPipe, splatGroups],
          [filterPipe, cellGroups],
          [edtXPipe, cellGroups],
          [edtZPipe, cellGroups],
        ] as const) {
          pass.setPipeline(pipe);
          pass.dispatchWorkgroups(groups);
        }
        pass.end();
      },
      done(words: Uint32Array) {
        for (let i = 0; i < CELLS; i++) {
          const d2 = words[i]! & 127;
          if (d2 === 0) solidCells++;
          distField[i] = lattice.h * Math.sqrt(d2);
        }
        paramsUni.patch({ ready: 1 });
      },
    },
  ];
  let stage = 0;
  let waiting = false;
  let inFlight = false;
  let retries = 0;
  let pending: Uint32Array | undefined;
  const ready = () => stage === stages.length;

  const record = (frame: Frame) => {
    if (destroyed || ready()) return;
    if (waiting) {
      const { readback: waited, done } = stages[stage]!;
      waited.capture(frame);
      if (!pending) return;
      done(pending);
      pending = undefined;
      waiting = false;
      if (++stage === stages.length) return freeTemp();
    }
    if (inFlight) return;
    inFlight = true;
    const { readback: result, dispatch } = stages[stage]!;
    dispatch(frame);
    result.next().then(
      (data) => {
        if (!destroyed) pending = data;
      },
      () => {
        if (destroyed) return;
        waiting = false;
        if (++retries > 2) {
          distField.fill(TARGET_CLEAR * 2);
          stage = stages.length;
          freeTemp();
        }
      },
    );
    result.capture(frame);
    frames.onSettle(frame, (outcome) => {
      inFlight = false;
      if (!destroyed && outcome === 'submitted') waiting = true;
    });
  };

  const ground = (x: number, z: number) => {
    const ux = (x - lattice.originX) / (4 * lattice.h) - 0.5;
    const uz = (z - lattice.originZ) / (4 * lattice.h) - 0.5;
    const x0 = Math.max(0, Math.min(GX - 1, Math.floor(ux)));
    const z0 = Math.max(0, Math.min(GZ - 1, Math.floor(uz)));
    const x1 = Math.min(x0 + 1, GX - 1);
    const z1 = Math.min(z0 + 1, GZ - 1);
    const fx = Math.max(0, Math.min(1, ux - x0));
    const fz = Math.max(0, Math.min(1, uz - z0));
    const g = (cx: number, cz: number) => groundHeights[cz * GX + cx]!;
    const g0 = g(x0, z0) + (g(x1, z0) - g(x0, z0)) * fx;
    const g1 = g(x0, z1) + (g(x1, z1) - g(x0, z1)) * fx;
    return g0 + (g1 - g0) * fz;
  };

  // Clearance and its gradient from the quadratic B-spline, into reused scratch: `move` samples
  // it dozens of times a frame
  const sample = { d: 0, dx: 0, dz: 0 };
  const w = new Float64Array(12);
  const weights = (t: number, at: number) => {
    w[at] = 0.5 * (1 - t) * (1 - t);
    w[at + 1] = 0.75 - (t - 0.5) * (t - 0.5);
    w[at + 2] = 0.5 * t * t;
    w[at + 3] = t - 1;
    w[at + 4] = 1 - 2 * t;
    w[at + 5] = t;
  };
  const clearance = (x: number, z: number) => {
    const fx = (x - lattice.originX) / lattice.h;
    const fz = (z - lattice.originZ) / lattice.h;
    const cx = Math.floor(fx);
    const cz = Math.floor(fz);
    weights(fx - cx, 0);
    weights(fz - cz, 6);
    let val = 0;
    let gx = 0;
    let gz = 0;
    for (let j = 0; j < 3; j++) {
      const row = Math.max(0, Math.min(NZ - 1, cz + j - 1)) * NX;
      let rowVal = 0;
      let rowDx = 0;
      for (let i = 0; i < 3; i++) {
        const dist = distField[row + Math.max(0, Math.min(NX - 1, cx + i - 1))]!;
        rowVal += w[i]! * dist;
        rowDx += w[3 + i]! * dist;
      }
      val += w[6 + j]! * rowVal;
      gx += w[6 + j]! * rowDx;
      gz += w[9 + j]! * rowVal;
    }
    sample.d = val;
    const invH = 1 / lattice.h;
    sample.dx = gx * invH;
    sample.dz = gz * invH;
    return sample;
  };

  const supportedAt = (x: number, z: number) => {
    const tx = Math.floor((x - lattice.originX) / (4 * lattice.h));
    const tz = Math.floor((z - lattice.originZ) / (4 * lattice.h));
    return tx >= 0 && tx < GX && tz >= 0 && tz < GZ && groundSupported[tz * GX + tx] === 1;
  };

  const findClear = (
    target: readonly [number, number, number],
    wanted = TARGET_CLEAR + 0.03,
  ): [number, number, number] => {
    const [tx, ty, tz] = target;
    const fits = (x: number, z: number, support: boolean) =>
      clearance(x, z).d >= wanted && (!support || supportedAt(x, z));
    if (!ready() || fits(tx, tz, true)) return [tx, ty, tz];
    // Rings of growing radius, first on supported ground, then anywhere
    for (const support of [true, false]) {
      for (let r = 1; r <= 40; r++) {
        const dist = r * lattice.h;
        const steps = Math.max(12, r * 8);
        for (let k = 0; k < steps; k++) {
          const ang = (k / steps) * Math.PI * 2;
          const x = tx + Math.cos(ang) * dist;
          const z = tz + Math.sin(ang) * dist;
          if (fits(x, z, support)) return [x, ty, z];
        }
      }
    }
    return [tx, ty, tz];
  };

  const move = (eye: [number, number, number], vel: [number, number, number], dt: number) => {
    if (!ready() || dt <= 0) return false;
    const speed = Math.hypot(vel[0], vel[2]);
    if (speed * dt < 1e-7) return false;
    const place = (x: number, z: number, stop = false) => {
      eye[0] = x;
      eye[2] = z;
      if (stop) vel[0] = vel[2] = 0;
    };

    // Starting inside a wall lowers the bar to the clearance there until the player gets out
    const start = clearance(eye[0], eye[2]);
    let minClear = start.d >= TARGET_CLEAR ? TARGET_CLEAR : start.d - 1e-4;
    const relax = (clear: number) => {
      if (minClear < TARGET_CLEAR && clear > minClear) minClear = Math.min(TARGET_CLEAR, clear);
    };
    // Deep inside, with no gradient to follow, only moves toward the nearest free cell pass
    let escape =
      start.d < TARGET_CLEAR && Math.hypot(start.dx, start.dz) < 1e-4
        ? findClear(eye, TARGET_CLEAR)
        : undefined;

    const segments = Math.min(64, Math.max(1, Math.ceil((speed * dt) / (lattice.h * 0.25))));
    const segDt = dt / segments;
    let hit = false;
    for (let seg = 0; seg < segments; seg++) {
      const [vx, , vz] = vel;
      const inSpeed = Math.hypot(vx, vz);
      if (inSpeed * segDt < 1e-7) break;
      const sx = vx * segDt;
      const sz = vz * segDt;
      const tx = eye[0] + sx;
      const tz = eye[2] + sz;

      if (escape) {
        const [ex, , ez] = escape;
        if (Math.hypot(tx - ex, tz - ez) >= Math.hypot(eye[0] - ex, eye[2] - ez)) {
          hit = true;
          vel[0] = vel[2] = 0;
          break;
        }
        place(tx, tz);
        const now = clearance(tx, tz);
        if (now.d >= TARGET_CLEAR || Math.hypot(now.dx, now.dz) >= 1e-4) {
          minClear = now.d >= TARGET_CLEAR ? TARGET_CLEAR : now.d - 1e-4;
          escape = undefined;
        }
        continue;
      }

      const end = clearance(tx, tz).d;
      if (end >= minClear) {
        place(tx, tz);
        relax(end);
        continue;
      }
      hit = true;

      // The last safe point along the segment, then slide along the wall's normal
      let lo = 0;
      let hi = 1;
      for (let b = 0; b < 10; b++) {
        const mid = (lo + hi) * 0.5;
        if (clearance(eye[0] + sx * mid, eye[2] + sz * mid).d >= minClear) lo = mid;
        else hi = mid;
      }
      const px = eye[0] + sx * lo;
      const pz = eye[2] + sz * lo;
      let wall = clearance(px, pz);
      let gLen = Math.hypot(wall.dx, wall.dz);
      if (gLen < 1e-5) {
        const ahead = Math.min(1, lo + 0.05);
        wall = clearance(eye[0] + sx * ahead, eye[2] + sz * ahead);
        gLen = Math.hypot(wall.dx, wall.dz);
      }
      if (gLen < 1e-5) {
        place(px, pz, true);
        break;
      }
      const nx = wall.dx / gLen;
      const nz = wall.dz / gLen;
      const vn = Math.min(0, vx * nx + vz * nz);
      const tvx = vx - nx * vn;
      const tvz = vz - nz * vn;
      const tSpeed = Math.hypot(tvx, tvz);
      if (tSpeed < inSpeed * 0.02) {
        place(px, pz, true);
        break;
      }

      // Up to three Newton steps push the slid point back out to the clearance
      const leftDt = segDt * (1 - lo);
      let cx = px + tvx * leftDt;
      let cz = pz + tvz * leftDt;
      for (let iter = 0; iter < 3; iter++) {
        const cand = clearance(cx, cz);
        const g2 = cand.dx * cand.dx + cand.dz * cand.dz;
        if (cand.d >= minClear || g2 < 1e-8) break;
        const corr = (minClear - cand.d) / g2;
        cx += cand.dx * corr;
        cz += cand.dz * corr;
      }
      let mx = cx - px;
      let mz = cz - pz;
      const maxMove = tSpeed * leftDt;
      const mLen = Math.hypot(mx, mz);
      if (mLen > maxMove && mLen > 1e-8) {
        mx *= maxMove / mLen;
        mz *= maxMove / mLen;
        cx = px + mx;
        cz = pz + mz;
      }

      const final = clearance(cx, cz);
      const fLen = Math.hypot(final.dx, final.dz);
      const agrees = fLen < 1e-5 || (final.dx / fLen) * nx + (final.dz / fLen) * nz >= 0.6;
      if (final.d >= minClear - 1e-4 && mx * sx + mz * sz > 0 && agrees) {
        place(cx, cz);
        relax(final.d);
      } else {
        place(px, pz);
      }
      vel[0] = tvx;
      vel[2] = tvz;
    }
    return hit;
  };

  const handle: SplatCollider = {
    get ready() {
      return ready();
    },
    get solidCount() {
      return solidCells;
    },
    record,
    ground,
    move,
    findClear,
    async initAsync(compile = pipelines.compile) {
      await compile([groundPipe, scatterPipe, filterPipe, edtXPipe, edtZPipe]);
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      freeTemp();
    },
    [Symbol.dispose]() {
      handle.destroy();
    },
  };
  return handle;
}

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

const NX = 512;
const NZ = 384;
const CELLS = NX * NZ; // 196,608 cells (5cm × 5cm -> 25.6m × 19.2m)
const GX = NX / 4; // 128 ground tiles (20cm)
const GZ = NZ / 4; // 96 ground tiles
const GROUND_TILES = GX * GZ; // 12,288 tiles
const Y_WORDS = 16; // 512 vertical bins (2.5cm -> 12.8m)
const Y_BINS = Y_WORDS * 32;
const SCRATCH_LEN = CELLS; // matches GROUND_TILES * Y_WORDS = 196,608

const BASE_H = 0.05;
const BASE_DY = 0.025;
const RADIUS = 0.26;
const SKIN = 0.006;
const TARGET_CLEAR = RADIUS + SKIN;
const STEP = 0.11;
const HEIGHT = 1.8;
const REACH = 10; // 10 * 5cm = 50cm exact Euclidean distance range
const MAX_D2 = REACH * REACH;
const MAX_AXIS = 0.12;
const SOLID_WEIGHT = 320; // > 255 max single-splat weight, rejecting isolated floaters
const THREADS = 256;

const FieldParams = d.struct({
  origin: d.vec3f,
  h: d.f32,
  dy: d.f32,
  count: d.u32,
  step: d.f32,
  height: d.f32,
  ready: d.u32,
  pad0: d.u32,
  pad1: d.u32,
  pad2: d.u32,
});

const FieldArray = d.arrayOf(d.u32, CELLS);
const ScratchArray = d.arrayOf(d.atomic(d.u32), SCRATCH_LEN);
const GroundArray = d.arrayOf(d.f32, GROUND_TILES);

export interface Lattice {
  readonly originX: number;
  readonly originY: number;
  readonly originZ: number;
  readonly h: number;
  readonly dy: number;
}

/**
 * GPU-resident collision field storage created before its splat cloud so the cloud's `edit` hook
 * can close directly over `field.read` and `field.params` with zero per-frame copies.
 */
export interface CollisionField extends Disposable {
  readonly lattice: Lattice;
  readonly buffer: TgpuBuffer<typeof FieldArray> & StorageFlag;
  readonly params: TgpuUniform<typeof FieldParams>;
  /** Instance-bound `'use gpu'` visualizer reading this field's baked ground & clearance map. */
  readonly shade: (color: d.v3f, worldPos: d.v3f, eye: d.v3f) => d.v3f;
  destroy(): void;
}

export interface SplatCollider extends Disposable {
  /** True once both the ground map and 2D obstacle clearance field have finished baking. */
  readonly ready: boolean;
  /** Number of solid 5cm obstacle cells in the baked field. */
  readonly solidCount: number;
  /** Advances the two-phase one-shot GPU bake; instant no-op once `ready` is true. */
  record(frame: Frame): void;
  /** Bilinearly interpolated ground height at world `(x, z)`. */
  ground(x: number, z: number): number;
  /**
   * Sweeps horizontal movement for `dt` against the continuous B-spline clearance field, sliding
   * smoothly along walls and corners with zero rebound. Mutates `eye[0]`, `eye[2]`, `vel[0]`, `vel[2]`.
   */
  move(eye: [number, number, number], vel: [number, number, number], dt: number): boolean;
  /** Finds the nearest ground-supported point with at least `clearance` around `target`. */
  findClear(
    target: readonly [number, number, number],
    clearance?: number,
  ): [number, number, number];
  /** Compiles all five bake compute pipelines during loading. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Frees temporary bake buffers (if still active). */
  destroy(): void;
}

/** Computes a world-snapped lattice covering `bounds` with a 12-cell border. */
export function computeLattice(bounds: splats.Bounds): Lattice {
  const spanX = Math.max(bounds.max[0] - bounds.min[0], 1);
  const spanY = Math.max(bounds.max[1] - bounds.min[1], 1);
  const spanZ = Math.max(bounds.max[2] - bounds.min[2], 1);
  const h = Math.max(BASE_H, spanX / (NX - 24), spanZ / (NZ - 24));
  const dy = Math.max(BASE_DY, spanY / (Y_BINS - 8));
  const cx = (bounds.min[0] + bounds.max[0]) * 0.5;
  const cz = (bounds.min[2] + bounds.max[2]) * 0.5;
  return {
    originX: Math.floor((cx - NX * h * 0.5) / h) * h,
    originY: Math.floor((bounds.min[1] - 4 * dy) / dy) * dy,
    originZ: Math.floor((cz - NZ * h * 0.5) / h) * h,
    h,
    dy,
  };
}

/** Allocates the persistent GPU collision field and its uniform descriptor. */
export function createField(
  root: TgpuRoot,
  bounds: splats.Bounds,
  label = 'splat-field',
): CollisionField {
  const lattice = computeLattice(bounds);
  const buffer = root
    .createBuffer(FieldArray)
    .$usage('storage')
    .$addFlags(GPUBufferUsage.COPY_SRC)
    .$name(`${label}-data`);
  const read = buffer.as('readonly');
  const params = root.createUniform(FieldParams, {
    origin: d.vec3f(lattice.originX, lattice.originY, lattice.originZ),
    h: lattice.h,
    dy: lattice.dy,
    count: 0,
    step: STEP,
    height: HEIGHT,
    ready: 0,
    pad0: 0,
    pad1: 0,
    pad2: 0,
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
    const d2 = word & d.u32(127);
    const floor = std.unpack2x16float(word).y;

    // Solid obstacle columns inside the physical body band
    if (d2 === 0 && worldPos.y > floor + fp.step && worldPos.y < floor + fp.height) {
      const horiz = std.length(d.vec2f(worldPos.x - eye.x, worldPos.z - eye.z));
      const near = std.smoothstep(4.0, 0.45, horiz);
      const orange = std.mix(d.vec3f(0.95, 0.48, 0.1), d.vec3f(1.0, 0.24, 0.12), near);
      return std.mix(color, orange, 0.48 + near * 0.32);
    }

    // Ground surface band: cyan floor, red B-spline clearance contour, white player footprint
    if (std.abs(worldPos.y - floor) <= 0.14) {
      let out = std.mix(color, d.vec3f(0.18, 0.78, 0.9), 0.22);
      const horiz = std.length(d.vec2f(worldPos.x - eye.x, worldPos.z - eye.z));
      if (horiz < 3.6) {
        const tx = fx - d.f32(cx);
        const tz = fz - d.f32(cz);
        const wx0 = 0.5 * (1 - tx) * (1 - tx);
        const wx1 = 0.75 - (tx - 0.5) * (tx - 0.5);
        const wx2 = 0.5 * tx * tx;
        const wz0 = 0.5 * (1 - tz) * (1 - tz);
        const wz1 = 0.75 - (tz - 0.5) * (tz - 0.5);
        const wz2 = 0.5 * tz * tz;

        let dist = d.f32(0);
        for (let dz = -1; dz <= 1; dz++) {
          const iz = std.clamp(cz + dz, 0, NZ - 1);
          const wz = dz === -1 ? wz0 : dz === 0 ? wz1 : wz2;
          const row = iz * NX;
          for (let dx = -1; dx <= 1; dx++) {
            const ix = std.clamp(cx + dx, 0, NX - 1);
            const wx = dx === -1 ? wx0 : dx === 0 ? wx1 : wx2;
            const sWord = read.$[d.u32(row + ix)]!;
            dist = dist + wx * wz * fp.h * std.sqrt(d.f32(sWord & d.u32(127)));
          }
        }

        const contour = std.smoothstep(0.036, 0.008, std.abs(dist - TARGET_CLEAR));
        out = std.mix(out, d.vec3f(1.0, 0.18, 0.14), contour * 0.88);
        if (horiz <= RADIUS) {
          const ring = std.smoothstep(0.03, 0.005, std.abs(horiz - RADIUS));
          out = std.mix(out, d.vec3f(1.0, 1.0, 1.0), 0.35 + ring * 0.55);
        }
      }
      return out;
    }

    return d.vec3f(color);
  };

  let destroyed = false;
  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    buffer.destroy();
    params.buffer.destroy();
  };

  return {
    lattice,
    buffer,
    params,
    shade,
    destroy,
    [Symbol.dispose]: destroy,
  };
}

/** Rotates vector `v` by unit quaternion `q = (x, y, z, w)`. */
const rotateVec = (q: d.v4f, v: d.v3f) => {
  'use gpu';
  const t = std.cross(q.xyz, v) * 2;
  return v + t * q.w + std.cross(q.xyz, t);
};

/** Multiplies unit quaternions `a * b` in `xyzw` order. */
const mulQuat = (a: d.v4f, b: d.v4f) => {
  'use gpu';
  return d.vec4f(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  );
};

// ── CPU Ground Extraction ────────────────────────────────────────────────────

interface GroundMap {
  readonly heights: Float32Array<ArrayBuffer>;
  readonly supported: Uint8Array<ArrayBuffer>;
}

function hasBit(bits: Uint32Array, tile: number, bin: number): boolean {
  const word = bits[tile * Y_WORDS + (bin >>> 5)]!;
  return ((word >>> (bin & 31)) & 1) !== 0;
}

/**
 * Extracts a connected walkable ground heightfield from the GPU-populated 2-hit flat-splat
 * occupancy bitfield, rejecting ceilings and isolated raised furniture (tables, benches, ottomans).
 */
function extractGround(
  bits: Uint32Array,
  lattice: Lattice,
  bounds: splats.Bounds,
  initialEye: readonly [number, number, number],
): GroundMap {
  const hist = new Uint32Array(Y_BINS);
  for (let tile = 0; tile < GROUND_TILES; tile++) {
    const base = tile * Y_WORDS;
    for (let w = 0; w < Y_WORDS; w++) {
      let mask = bits[base + w]!;
      while (mask !== 0) {
        const lsb = mask & -mask;
        const bit = 31 - Math.clz32(lsb);
        hist[(w << 5) + bit]!++;
        mask ^= lsb;
      }
    }
  }

  const eyeInside =
    initialEye[0] >= bounds.min[0] &&
    initialEye[0] <= bounds.max[0] &&
    initialEye[2] >= bounds.min[2] &&
    initialEye[2] <= bounds.max[2];

  // Search below the starting eye (or lower 65% of capture height for outside-eye drops)
  const maxPeakBin = eyeInside
    ? Math.max(
        1,
        Math.min(Y_BINS - 2, Math.floor((initialEye[1] - 0.35 - lattice.originY) / lattice.dy)),
      )
    : Math.max(
        1,
        Math.min(
          Y_BINS - 2,
          Math.floor(
            (bounds.min[1] + (bounds.max[1] - bounds.min[1]) * 0.65 - lattice.originY) / lattice.dy,
          ),
        ),
      );

  let bestBin = -1;
  let bestScore = 0;
  for (let b = 1; b <= maxPeakBin; b++) {
    const sum = hist[b - 1]! + hist[b]! + hist[b + 1]!;
    // Slight preference for lower plausible floor over ceilings when scores are close
    if (sum > bestScore) {
      bestScore = sum;
      bestBin = b;
    }
  }

  const heights = new Float32Array(GROUND_TILES);
  const supported = new Uint8Array(GROUND_TILES);

  if (bestBin < 0 || bestScore < 4) {
    const fallbackY = eyeInside ? Math.max(bounds.min[1], initialEye[1] - 1.65) : bounds.min[1];
    heights.fill(fallbackY);
    return { heights, supported };
  }

  const bins = new Int16Array(GROUND_TILES).fill(-1);
  const queue = new Int32Array(GROUND_TILES);
  let head = 0;
  let tail = 0;

  // Seed tiles matching the dominant 3-bin floor peak
  for (let tile = 0; tile < GROUND_TILES; tile++) {
    let pick = -1;
    if (hasBit(bits, tile, bestBin)) pick = bestBin;
    else if (bestBin > 0 && hasBit(bits, tile, bestBin - 1)) pick = bestBin - 1;
    else if (bestBin + 1 < Y_BINS && hasBit(bits, tile, bestBin + 1)) pick = bestBin + 1;
    if (pick >= 0) {
      bins[tile] = pick;
      supported[tile] = 1;
      queue[tail++] = tile;
    }
  }

  // 4-connected BFS flood allowing at most ±3 bins (±7.5cm per 20cm tile)
  const dirs = [-1, 1, -GX, GX];
  while (head < tail) {
    const cur = queue[head++]!;
    const cx = cur % GX;
    const curBin = bins[cur]!;
    for (let dIdx = 0; dIdx < 4; dIdx++) {
      if (dIdx === 0 && cx === 0) continue;
      if (dIdx === 1 && cx === GX - 1) continue;
      const nxt = cur + dirs[dIdx]!;
      if (nxt < 0 || nxt >= GROUND_TILES || bins[nxt]! >= 0) continue;
      let chosen = -1;
      let bestDiff = 99;
      const lo = Math.max(0, curBin - 3);
      const hi = Math.min(Y_BINS - 1, curBin + 3);
      for (let b = lo; b <= hi; b++) {
        if (!hasBit(bits, nxt, b)) continue;
        const diff = Math.abs(b - curBin);
        if (diff < bestDiff) {
          bestDiff = diff;
          chosen = b;
        }
      }
      if (chosen >= 0) {
        bins[nxt] = chosen;
        supported[nxt] = 1;
        queue[tail++] = nxt;
      }
    }
  }

  // Multi-source BFS nearest-ground fill for holes/under-furniture tiles
  head = 0;
  tail = 0;
  for (let tile = 0; tile < GROUND_TILES; tile++) {
    if (bins[tile]! >= 0) queue[tail++] = tile;
  }
  while (head < tail) {
    const cur = queue[head++]!;
    const cx = cur % GX;
    const curBin = bins[cur]!;
    for (let dIdx = 0; dIdx < 4; dIdx++) {
      if (dIdx === 0 && cx === 0) continue;
      if (dIdx === 1 && cx === GX - 1) continue;
      const nxt = cur + dirs[dIdx]!;
      if (nxt < 0 || nxt >= GROUND_TILES || bins[nxt]! >= 0) continue;
      bins[nxt] = curBin;
      queue[tail++] = nxt;
    }
  }

  for (let tile = 0; tile < GROUND_TILES; tile++) {
    heights[tile] = lattice.originY + (bins[tile]! + 0.5) * lattice.dy;
  }
  return { heights, supported };
}

// ── GPU Bake + Continuous Swept Controller ───────────────────────────────────

export interface ColliderOptions {
  readonly bounds: splats.Bounds;
  readonly initialEye: readonly [number, number, number];
  readonly label?: string;
}

/**
 * One-shot GPU collision baker and continuous B-spline swept walker controller.
 *
 * Bakes an automatic walkable ground heightfield and oriented-ellipsoid 2D Euclidean clearance
 * field once per capture (5 compute dispatches across 2 passes, 2 readbacks), then releases all
 * temporary GPU buffers so steady-state walking performs zero collision GPU work.
 */
export function createCollider(
  root: TgpuRoot,
  cloud: Pick<splats.Splats, 'capacity' | 'gpu' | 'settings'>,
  field: CollisionField,
  options: ColliderOptions,
): SplatCollider {
  const { bounds, initialEye, label = 'splat-collider' } = options;
  const { lattice } = field;

  const scratchA = root
    .createBuffer(ScratchArray)
    .$usage('storage')
    .$addFlags(GPUBufferUsage.COPY_DST);
  const scratchB = root
    .createBuffer(ScratchArray)
    .$usage('storage')
    .$addFlags(GPUBufferUsage.COPY_SRC);
  const groundBuf = root.createBuffer(GroundArray).$usage('storage');

  const scratchAMut = scratchA.as('mutable');
  const scratchBMut = scratchB.as('mutable');
  const groundRead = groundBuf.as('readonly');
  const fieldMut = field.buffer.as('mutable');
  const paramsUni = field.params;
  const settingsUni = cloud.settings;

  const sampleGroundGpu = (cx: number, cz: number) => {
    'use gpu';
    const ux = (d.f32(cx) + 0.5) * 0.25 - 0.5;
    const uz = (d.f32(cz) + 0.5) * 0.25 - 0.5;
    const x0 = std.clamp(d.i32(std.floor(ux)), 0, GX - 1);
    const z0 = std.clamp(d.i32(std.floor(uz)), 0, GZ - 1);
    const x1 = std.min(x0 + 1, GX - 1);
    const z1 = std.min(z0 + 1, GZ - 1);
    const fx = std.saturate(ux - d.f32(x0));
    const fz = std.saturate(uz - d.f32(z0));
    const g00 = groundRead.$[d.u32(z0 * GX + x0)]!;
    const g10 = groundRead.$[d.u32(z0 * GX + x1)]!;
    const g01 = groundRead.$[d.u32(z1 * GX + x0)]!;
    const g11 = groundRead.$[d.u32(z1 * GX + x1)]!;
    return std.mix(std.mix(g00, g10, fx), std.mix(g01, g11, fx), fz);
  };

  // Phase A: accumulate 2-hit flat-splat height bitfield per 20cm ground tile
  const groundKernel = tgpu.computeFn({
    workgroupSize: [THREADS],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const idx = gid.x;
    const fp = paramsUni.$;
    if (idx >= fp.count) return;

    const s = cloud.gpu.splat(idx);
    if (s.opacity < 0.25) return;

    const cfg = settingsUni.$;
    const cq = std.normalize(cfg.rotation);
    const p = rotateVec(cq, s.position * cfg.size) + cfg.position;
    const n = rotateVec(cq, splats.normalOf(s));
    if (std.abs(n.y) < 0.85) return;

    const tx = d.i32(std.floor((p.x - fp.origin.x) / (4 * fp.h)));
    const tz = d.i32(std.floor((p.z - fp.origin.z) / (4 * fp.h)));
    const bin = d.i32(std.floor((p.y - fp.origin.y) / fp.dy));
    if (tx < 0 || tx >= GX || tz < 0 || tz >= GZ || bin < 0 || bin >= Y_BINS) return;

    const word = d.u32(tz * GX + tx) * Y_WORDS + (d.u32(bin) >>> 5);
    const bit = d.u32(1) << (d.u32(bin) & 31);
    const prev = std.atomicOr(scratchAMut.$[word]!, bit);
    if ((prev & bit) !== d.u32(0)) {
      std.atomicOr(scratchBMut.$[word]!, bit);
    }
  });

  // Phase B.1: exact oriented-ellipsoid vertical chord projection into 5cm XZ cells
  const scatterKernel = tgpu.computeFn({
    workgroupSize: [THREADS],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const idx = gid.x;
    const fp = paramsUni.$;
    if (idx >= fp.count) return;

    const s = cloud.gpu.splat(idx);
    if (s.opacity < 0.14) return;

    const cfg = settingsUni.$;
    const cq = std.normalize(cfg.rotation);
    const p = rotateVec(cq, s.position * cfg.size) + cfg.position;
    const wq = mulQuat(cq, std.normalize(s.rotation));
    const ws = std.min(s.scale * std.abs(cfg.size), d.vec3f(MAX_AXIS));

    // World-space rotation axes from unit quaternion wq
    const x2 = wq.x + wq.x;
    const y2 = wq.y + wq.y;
    const z2 = wq.z + wq.z;
    const xx = wq.x * x2;
    const xy = wq.x * y2;
    const xz = wq.x * z2;
    const yy = wq.y * y2;
    const yz = wq.y * z2;
    const zz = wq.z * z2;
    const wx = wq.w * x2;
    const wy = wq.w * y2;
    const wz = wq.w * z2;

    const ux = 1 - (yy + zz);
    const uy = xy + wz;
    const uz = xz - wy;
    const vx = xy - wz;
    const vy = 1 - (xx + zz);
    const vz = yz + wx;
    const kx = xz + wy;
    const ky = yz - wx;
    const kz = 1 - (xx + yy);

    const a2 = ws.x * ws.x;
    const b2 = ws.y * ws.y;
    const c2 = ws.z * ws.z;

    const sxx = a2 * ux * ux + b2 * vx * vx + c2 * kx * kx;
    const syy = a2 * uy * uy + b2 * vy * vy + c2 * ky * ky;
    const szz = a2 * uz * uz + b2 * vz * vz + c2 * kz * kz;
    const sxz = a2 * ux * uz + b2 * vx * vz + c2 * kx * kz;
    const syx = a2 * uy * ux + b2 * vy * vx + c2 * ky * kx;
    const syz = a2 * uy * uz + b2 * vy * vz + c2 * ky * kz;

    const reg = 0.5 * fp.h * fp.h;
    const A = sxx + reg;
    const B = sxz;
    const C = szz + reg;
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

    const varY = std.max(0, syy - (syx * syx * C + syz * syz * A - 2 * syx * syz * B) * inv);
    const weight = d.u32(std.round(std.min(s.opacity, 1) * 255));
    if (weight === 0) return;

    for (let cz = minZ; cz <= maxZ; cz++) {
      const dz = fp.origin.z + (d.f32(cz) + 0.5) * fp.h - p.z;
      const row = cz * NX;
      for (let cx = minX; cx <= maxX; cx++) {
        const dx = fp.origin.x + (d.f32(cx) + 0.5) * fp.h - p.x;
        const ax = (C * dx - B * dz) * inv;
        const az = (A * dz - B * dx) * inv;
        const q = dx * ax + dz * az;
        if (q > 1) continue;

        const centerY = p.y + syx * ax + syz * az;
        const extY = std.sqrt(std.max(0, 1 - q) * varY);
        const floor = sampleGroundGpu(cx, cz);
        if (centerY + extY <= floor + fp.step) continue;
        if (centerY - extY >= floor + fp.height) continue;

        std.atomicAdd(scratchAMut.$[d.u32(row + cx)]!, weight);
      }
    }
  });

  // Phase B.2: 3×3 neighborhood noise rejection (weight >= 320 AND >= 2 candidate 8-neighbors)
  const filterKernel = tgpu.computeFn({
    workgroupSize: [THREADS],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const idx = gid.x;
    if (idx >= CELLS) return;

    const w = std.atomicLoad(scratchAMut.$[idx]!);
    if (w < SOLID_WEIGHT) {
      std.atomicStore(scratchBMut.$[idx]!, d.u32(0));
      return;
    }

    const cx = d.i32(idx % NX);
    const cz = d.i32(idx / NX);
    let neighbors = d.u32(0);
    for (let dz = -1; dz <= 1; dz++) {
      const nz = cz + dz;
      if (nz < 0 || nz >= NZ) continue;
      const row = nz * NX;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dz === 0) continue;
        const nx = cx + dx;
        if (nx < 0 || nx >= NX) continue;
        if (std.atomicLoad(scratchAMut.$[d.u32(row + nx)]!) >= SOLID_WEIGHT) {
          neighbors = neighbors + 1;
        }
      }
    }
    std.atomicStore(scratchBMut.$[idx]!, std.select(d.u32(0), d.u32(1), neighbors >= 2));
  });

  // Phase B.3: bounded 1D horizontal Euclidean distance transform (dx in [-10, 10])
  const edtXKernel = tgpu.computeFn({
    workgroupSize: [THREADS],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const idx = gid.x;
    if (idx >= CELLS) return;

    const cx = d.i32(idx % NX);
    const cz = d.i32(idx / NX);
    const row = cz * NX;
    let best = d.u32(MAX_D2);
    for (let dx = -REACH; dx <= REACH; dx++) {
      const nx = cx + dx;
      if (nx < 0 || nx >= NX) continue;
      if (std.atomicLoad(scratchBMut.$[d.u32(row + nx)]!) !== 0) {
        const d2 = d.u32(dx * dx);
        if (d2 < best) best = d2;
      }
    }
    std.atomicStore(scratchAMut.$[idx]!, best);
  });

  // Phase B.4: bounded 1D vertical EDT + pack (d² | f16 floor height) into persistent field buffer
  const edtZKernel = tgpu.computeFn({
    workgroupSize: [THREADS],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const idx = gid.x;
    if (idx >= CELLS) return;

    const cx = d.i32(idx % NX);
    const cz = d.i32(idx / NX);
    let best = d.u32(MAX_D2);
    for (let dz = -REACH; dz <= REACH; dz++) {
      const nz = cz + dz;
      if (nz < 0 || nz >= NZ) continue;
      const cand = std.atomicLoad(scratchAMut.$[d.u32(nz * NX + cx)]!) + d.u32(dz * dz);
      if (cand < best) best = cand;
    }
    const floor = sampleGroundGpu(cx, cz);
    const packedFloor = std.pack2x16float(d.vec2f(0, floor)) & d.u32(0xffff0000);
    fieldMut.$[idx] = best | packedFloor;
  });

  const groundPipe = root.createComputePipeline({ compute: groundKernel }).$name(`${label}-ground`);
  const scatterPipe = root
    .createComputePipeline({ compute: scatterKernel })
    .$name(`${label}-scatter`);
  const filterPipe = root.createComputePipeline({ compute: filterKernel }).$name(`${label}-filter`);
  const edtXPipe = root.createComputePipeline({ compute: edtXKernel }).$name(`${label}-edtx`);
  const edtZPipe = root.createComputePipeline({ compute: edtZKernel }).$name(`${label}-edtz`);

  const groundReadback = readback.create(root, scratchB, { as: Uint32Array, staging: 1 });
  const fieldReadback = readback.create(root, field.buffer, { as: Uint32Array, staging: 1 });

  type Phase = 'ground-pending' | 'ground-wait' | 'field-pending' | 'field-wait' | 'ready';
  let phase: Phase = 'ground-pending';
  let inFlight = false;
  let retries = 0;
  let pendingGround: Uint32Array | undefined;
  let pendingField: Uint32Array | undefined;
  let tempFreed = false;
  let destroyed = false;

  let groundHeights = new Float32Array(GROUND_TILES);
  let groundSupported = new Uint8Array(GROUND_TILES);
  const distField = new Float32Array(CELLS);
  let solidCells = 0;

  const freeTemp = () => {
    if (tempFreed) return;
    tempFreed = true;
    groundReadback.destroy();
    fieldReadback.destroy();
    scratchA.destroy();
    scratchB.destroy();
    groundBuf.destroy();
  };

  const ground = (x: number, z: number): number => {
    const ux = (x - lattice.originX) / (4 * lattice.h) - 0.5;
    const uz = (z - lattice.originZ) / (4 * lattice.h) - 0.5;
    const x0 = Math.max(0, Math.min(GX - 1, Math.floor(ux)));
    const z0 = Math.max(0, Math.min(GZ - 1, Math.floor(uz)));
    const x1 = Math.min(x0 + 1, GX - 1);
    const z1 = Math.min(z0 + 1, GZ - 1);
    const fx = Math.max(0, Math.min(1, ux - x0));
    const fz = Math.max(0, Math.min(1, uz - z0));
    const g00 = groundHeights[z0 * GX + x0]!;
    const g10 = groundHeights[z0 * GX + x1]!;
    const g01 = groundHeights[z1 * GX + x0]!;
    const g11 = groundHeights[z1 * GX + x1]!;
    const g0 = g00 + (g10 - g00) * fx;
    const g1 = g01 + (g11 - g01) * fx;
    return g0 + (g1 - g0) * fz;
  };

  // Scratch output for zero-alloc C¹ quadratic B-spline clearance + analytic gradient
  const sampleOut = { d: 0, dx: 0, dz: 0 };

  const sampleClearance = (x: number, z: number) => {
    const fx = (x - lattice.originX) / lattice.h;
    const fz = (z - lattice.originZ) / lattice.h;
    const cx = Math.floor(fx);
    const cz = Math.floor(fz);
    const tx = fx - cx;
    const tz = fz - cz;

    const wx0 = 0.5 * (1 - tx) * (1 - tx);
    const wx1 = 0.75 - (tx - 0.5) * (tx - 0.5);
    const wx2 = 0.5 * tx * tx;
    const dwx0 = tx - 1;
    const dwx1 = 1 - 2 * tx;
    const dwx2 = tx;

    const wz0 = 0.5 * (1 - tz) * (1 - tz);
    const wz1 = 0.75 - (tz - 0.5) * (tz - 0.5);
    const wz2 = 0.5 * tz * tz;
    const dwz0 = tz - 1;
    const dwz1 = 1 - 2 * tz;
    const dwz2 = tz;

    const ix0 = Math.max(0, Math.min(NX - 1, cx - 1));
    const ix1 = Math.max(0, Math.min(NX - 1, cx));
    const ix2 = Math.max(0, Math.min(NX - 1, cx + 1));

    let val = 0;
    let gx = 0;
    let gz = 0;
    for (let j = 0; j < 3; j++) {
      const iz = Math.max(0, Math.min(NZ - 1, cz + j - 1));
      const row = iz * NX;
      const d0 = distField[row + ix0]!;
      const d1 = distField[row + ix1]!;
      const d2 = distField[row + ix2]!;
      const wz = j === 0 ? wz0 : j === 1 ? wz1 : wz2;
      const dwz = j === 0 ? dwz0 : j === 1 ? dwz1 : dwz2;

      const rowVal = wx0 * d0 + wx1 * d1 + wx2 * d2;
      const rowDx = dwx0 * d0 + dwx1 * d1 + dwx2 * d2;
      val += wz * rowVal;
      gx += wz * rowDx;
      gz += dwz * rowVal;
    }

    const invH = 1 / lattice.h;
    sampleOut.d = val;
    sampleOut.dx = gx * invH;
    sampleOut.dz = gz * invH;
    return sampleOut;
  };

  const isGroundSupported = (x: number, z: number): boolean => {
    const tx = Math.floor((x - lattice.originX) / (4 * lattice.h));
    const tz = Math.floor((z - lattice.originZ) / (4 * lattice.h));
    if (tx < 0 || tx >= GX || tz < 0 || tz >= GZ) return false;
    return groundSupported[tz * GX + tx] === 1;
  };

  const findClear = (
    target: readonly [number, number, number],
    clearance = TARGET_CLEAR + 0.03,
  ): [number, number, number] => {
    if (phase !== 'ready') return [target[0], target[1], target[2]];
    const check = (x: number, z: number, requireSupport: boolean) =>
      sampleClearance(x, z).d >= clearance && (!requireSupport || isGroundSupported(x, z));

    if (check(target[0], target[2], true)) return [target[0], target[1], target[2]];

    for (let pass = 0; pass < 2; pass++) {
      const requireSupport = pass === 0;
      for (let r = 1; r <= 40; r++) {
        const dist = r * lattice.h;
        const steps = Math.max(12, r * 8);
        for (let k = 0; k < steps; k++) {
          const ang = (k / steps) * Math.PI * 2;
          const x = target[0] + Math.cos(ang) * dist;
          const z = target[2] + Math.sin(ang) * dist;
          if (check(x, z, requireSupport)) {
            return [x, target[1], z];
          }
        }
      }
    }
    return [target[0], target[1], target[2]];
  };

  const record = (frame: Frame) => {
    if (destroyed || phase === 'ready') return;

    if (phase === 'ground-pending' && !inFlight) {
      inFlight = true;
      paramsUni.write({
        origin: d.vec3f(lattice.originX, lattice.originY, lattice.originZ),
        h: lattice.h,
        dy: lattice.dy,
        count: cloud.capacity,
        step: STEP,
        height: HEIGHT,
        ready: 0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
      });
      const enc = root.unwrap(frame.encoder);
      enc.clearBuffer(root.unwrap(scratchA));
      enc.clearBuffer(root.unwrap(scratchB));

      const pass = frame.encoder.beginComputePass({ label: `${label}-ground` });
      pass.setPipeline(groundPipe);
      pass.dispatchWorkgroups(Math.ceil(cloud.capacity / THREADS));
      pass.end();

      groundReadback.next().then(
        (bits) => {
          if (!destroyed) pendingGround = bits;
        },
        () => {
          if (destroyed) return;
          if (++retries <= 2) {
            phase = 'ground-pending';
          } else {
            distField.fill(TARGET_CLEAR * 2);
            phase = 'ready';
            freeTemp();
          }
        },
      );
      groundReadback.capture(frame);
      frames.onSettle(frame, (outcome) => {
        inFlight = false;
        if (!destroyed && outcome === 'submitted') phase = 'ground-wait';
      });
      return;
    }

    if (phase === 'ground-wait') {
      groundReadback.capture(frame);
      const bits = pendingGround;
      if (!bits) return;
      pendingGround = undefined;
      const extracted = extractGround(bits, lattice, bounds, initialEye);
      groundHeights = extracted.heights;
      groundSupported = extracted.supported;
      groundBuf.write(groundHeights.buffer);
      phase = 'field-pending';
    }

    if (phase === 'field-pending' && !inFlight) {
      inFlight = true;
      const enc = root.unwrap(frame.encoder);
      enc.clearBuffer(root.unwrap(scratchA));

      const cellGroups = Math.ceil(CELLS / THREADS);
      const pass = frame.encoder.beginComputePass({ label: `${label}-field` });
      pass.setPipeline(scatterPipe);
      pass.dispatchWorkgroups(Math.ceil(cloud.capacity / THREADS));
      pass.setPipeline(filterPipe);
      pass.dispatchWorkgroups(cellGroups);
      pass.setPipeline(edtXPipe);
      pass.dispatchWorkgroups(cellGroups);
      pass.setPipeline(edtZPipe);
      pass.dispatchWorkgroups(cellGroups);
      pass.end();

      fieldReadback.next().then(
        (words) => {
          if (!destroyed) pendingField = words;
        },
        () => {
          if (destroyed) return;
          if (++retries <= 2) {
            phase = 'field-pending';
          } else {
            distField.fill(TARGET_CLEAR * 2);
            phase = 'ready';
            freeTemp();
          }
        },
      );
      fieldReadback.capture(frame);
      frames.onSettle(frame, (outcome) => {
        inFlight = false;
        if (!destroyed && outcome === 'submitted') phase = 'field-wait';
      });
      return;
    }

    if (phase === 'field-wait') {
      fieldReadback.capture(frame);
      const words = pendingField;
      if (!words) return;
      pendingField = undefined;
      let count = 0;
      for (let i = 0; i < CELLS; i++) {
        const d2 = words[i]! & 127;
        if (d2 === 0) count++;
        distField[i] = lattice.h * Math.sqrt(d2);
      }
      solidCells = count;
      phase = 'ready';
      paramsUni.patch({ ready: 1 });
      freeTemp();
    }
  };

  const move = (
    eye: [number, number, number],
    vel: [number, number, number],
    dt: number,
  ): boolean => {
    if (phase !== 'ready' || dt <= 0) return false;
    const speed = Math.hypot(vel[0], vel[2]);
    if (speed * dt < 1e-7) return false;

    const startSample = sampleClearance(eye[0], eye[2]);
    let minClear = startSample.d >= TARGET_CLEAR ? TARGET_CLEAR : startSample.d - 1e-4;

    // Deep zero-gradient embedded recovery: allow only user-driven motion toward nearest free cell
    let escapeTarget: [number, number, number] | undefined;
    if (startSample.d < TARGET_CLEAR && Math.hypot(startSample.dx, startSample.dz) < 1e-4) {
      escapeTarget = findClear(eye, TARGET_CLEAR);
    }

    const maxSeg = lattice.h * 0.25;
    const totalDisp = speed * dt;
    const segments = Math.min(64, Math.max(1, Math.ceil(totalDisp / maxSeg)));
    const segDt = dt / segments;
    let hit = false;

    for (let s = 0; s < segments; s++) {
      const vx = vel[0];
      const vz = vel[2];
      const inSpeed = Math.hypot(vx, vz);
      if (inSpeed * segDt < 1e-7) break;

      const sx = vx * segDt;
      const sz = vz * segDt;
      const tx = eye[0] + sx;
      const tz = eye[2] + sz;

      if (escapeTarget) {
        const prevDist = Math.hypot(eye[0] - escapeTarget[0], eye[2] - escapeTarget[2]);
        const nextDist = Math.hypot(tx - escapeTarget[0], tz - escapeTarget[2]);
        if (nextDist < prevDist) {
          eye[0] = tx;
          eye[2] = tz;
          const now = sampleClearance(tx, tz);
          if (now.d >= TARGET_CLEAR) {
            minClear = TARGET_CLEAR;
            escapeTarget = undefined;
          } else if (Math.hypot(now.dx, now.dz) >= 1e-4) {
            minClear = now.d - 1e-4;
            escapeTarget = undefined;
          }
        } else {
          hit = true;
          vel[0] = 0;
          vel[2] = 0;
          break;
        }
        continue;
      }

      const endSample = sampleClearance(tx, tz);
      if (endSample.d >= minClear) {
        eye[0] = tx;
        eye[2] = tz;
        if (minClear < TARGET_CLEAR && endSample.d > minClear) {
          minClear = Math.min(TARGET_CLEAR, endSample.d);
        }
        continue;
      }

      hit = true;

      // Bisect segment 10 times for the last safe point
      let lo = 0;
      let hi = 1;
      for (let b = 0; b < 10; b++) {
        const mid = (lo + hi) * 0.5;
        if (sampleClearance(eye[0] + sx * mid, eye[2] + sz * mid).d >= minClear) lo = mid;
        else hi = mid;
      }

      const px = eye[0] + sx * lo;
      const pz = eye[2] + sz * lo;
      let cSample = sampleClearance(px, pz);
      let gLen = Math.hypot(cSample.dx, cSample.dz);
      if (gLen < 1e-5) {
        cSample = sampleClearance(
          eye[0] + sx * Math.min(1, lo + 0.05),
          eye[2] + sz * Math.min(1, lo + 0.05),
        );
        gLen = Math.hypot(cSample.dx, cSample.dz);
      }
      if (gLen < 1e-5) {
        eye[0] = px;
        eye[2] = pz;
        vel[0] = 0;
        vel[2] = 0;
        break;
      }

      const nx = cSample.dx / gLen;
      const nz = cSample.dz / gLen;
      const vn = vx * nx + vz * nz;
      const tvx = vn < 0 ? vx - nx * vn : vx;
      const tvz = vn < 0 ? vz - nz * vn : vz;
      const tSpeed = Math.hypot(tvx, tvz);

      if (tSpeed < inSpeed * 0.02) {
        eye[0] = px;
        eye[2] = pz;
        vel[0] = 0;
        vel[2] = 0;
        break;
      }

      const leftDt = segDt * (1 - lo);
      let cx = px + tvx * leftDt;
      let cz = pz + tvz * leftDt;

      // Up to 3 Newton-like clearance projections on the uncommitted tangent candidate
      for (let iter = 0; iter < 3; iter++) {
        const cand = sampleClearance(cx, cz);
        if (cand.d >= minClear) break;
        const g2 = cand.dx * cand.dx + cand.dz * cand.dz;
        if (g2 < 1e-8) break;
        const corr = (minClear - cand.d) / g2;
        cx += cand.dx * corr;
        cz += cand.dz * corr;
      }

      let mx = cx - px;
      let mz = cz - pz;
      const maxMove = tSpeed * leftDt;
      const mLen = Math.hypot(mx, mz);
      if (mLen > maxMove && mLen > 1e-8) {
        const scale = maxMove / mLen;
        mx *= scale;
        mz *= scale;
        cx = px + mx;
        cz = pz + mz;
      }

      const finalSample = sampleClearance(cx, cz);
      const fgLen = Math.hypot(finalSample.dx, finalSample.dz);
      const normalAgree =
        fgLen < 1e-5 || (finalSample.dx / fgLen) * nx + (finalSample.dz / fgLen) * nz >= 0.6;
      const forwardProgress = mx * sx + mz * sz > 0;

      if (finalSample.d >= minClear - 1e-4 && forwardProgress && normalAgree) {
        eye[0] = cx;
        eye[2] = cz;
        if (minClear < TARGET_CLEAR && finalSample.d > minClear) {
          minClear = Math.min(TARGET_CLEAR, finalSample.d);
        }
      } else {
        eye[0] = px;
        eye[2] = pz;
      }
      vel[0] = tvx;
      vel[2] = tvz;
    }

    return hit;
  };

  const handle: SplatCollider = {
    get ready() {
      return phase === 'ready';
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

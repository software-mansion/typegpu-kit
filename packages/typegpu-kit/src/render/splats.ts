/*
 * Portions of the SOG GPU decode, octagon expansion and radix-sorted splat projection are
 * adapted from TypeGPU's Gaussian splatting example (feat/gaussian-splatting@135004078).
 *
 * MIT License — Copyright (c) 2025 Software Mansion <swmansion.com>
 */

/**
 * Renders 3D Gaussian splats from SOG v2/v3, PlayCanvas streamed multi-LOD (`lod-meta.json`),
 * binary PLY, SPZ v2/v3, `.splat`, CPU columns or live GPU tables, with Mip-Splatting
 * antialiasing, degree-3 spherical harmonics, normalized plateau opacity, GPU radix sorting and
 * native pass compositing.
 *
 * @module
 * @unstable
 * @submits setup Static SOG data in `create` decodes in one setup compute pass; its staging
 * textures and decode pipeline are freed there. `stream` never submits — it records decodes into
 * the caller's `frame.encoder` during `update(frame)`.
 * @allocates when a streamed chunk is larger than any before it: reusable staging textures and
 * their bind group in `stream.update(frame)`
 * @binds 6 storage, 3 uniform: the projection kernel for `create` and `stream` (up to 3 source or
 * block buffers plus projected, keys and order; camera, cloud settings and view uniforms)
 * @binds 7 storage, 3 uniform: the projection kernel for `from` with a host+device table and live
 * list (up to 4 table/list buffers plus projected, keys and order)
 * @binds 3 storage, 1 uniform: SOG decode pass in `create` and `stream.update` (with 7 sampled
 * plane textures)
 * @binds 5 storage, 1 uniform: `sorter` radix scatter inside `sort(pass)`
 * @binds 2 storage: the colour drawing's vertex stage (`projected` and `order`); 0 in fragment
 * @binds 2 storage, 2 uniform: depth-only shadow/cutout vertex stage for packed/stream clouds; 0 in fragment
 * @owns buffers, textures, pipelines, bind groups, a sorter: the packed splat and inline SH
 * storage (or paged pools and block table for `stream`), cloud settings, and for each colour pass
 * description the projected splats, keys, order, draw arguments, view uniform, kernels, draw
 * pipeline and sorter. A `group` owns one shared projected/sort/draw set sized across all members.
 * @records `stream.update(frame)` records at most one SOG decode compute pass into `frame.encoder`
 * when a fetched unit arrives. `sort(pass)` records a projection per member, one 16-bit radix
 * sort and one count dispatch per enabled colour description. `drawing` records one indirect draw
 * of 8 vertices per visible splat in a colour pass, and one instanced 4-vertex draw per active
 * splat in a depth-only pass.
 */

import { srgbToLinear } from '@typegpu/color';
import {
  d,
  std,
  tgpu,
  type IndirectFlag,
  type StorageFlag,
  type TgpuBindGroup,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuComputePipeline,
  type TgpuRenderCommands,
  type TgpuRenderPipeline,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import * as cameras from '../cameras.ts';
import * as passes from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import type * as tone from '../post/tone.ts';
import * as sorter from '../sorter.ts';
import type { AnyTableDef, Live, RowOf, Rows } from '../table.ts';
import * as shading from './shading.ts';
import { ActiveBlock, createStreamState, decodeStaticSog, THREADS } from './splats/stream.ts';
import {
  Chunk,
  Corner,
  defaults,
  GROUP_MEMBER,
  normalOf,
  PackedSplat,
  ProjectedSplat,
  Seen,
  Settings,
  SH_WORDS,
  SOURCE,
  Splat,
  type Data,
  type Degree,
  type FromOptions,
  type Group,
  type GroupMember,
  type GroupProjection,
  type GroupTarget,
  type Lod,
  type Options,
  type Splats,
  type Streamed,
  type StreamOptions,
} from './splats/types.ts';

export { data, read, readLod, readSog } from './splats/readers.ts';
export {
  Chunk,
  Corner,
  defaults,
  normalOf,
  reactive,
  Seen,
  Settings,
  Splat,
  type Bounds,
  type Columns,
  type Data,
  type Degree,
  type FromOptions,
  type Group,
  type Load,
  type Lod,
  type LodMeta,
  type LodNode,
  type LodRange,
  type Options,
  type ReadLodOptions,
  type ReadOptions,
  type ReadSogOptions,
  type SogMeta,
  type SogPictures,
  type Splats,
  type SplatsGpu,
  type Streamed,
  type StreamOptions,
} from './splats/types.ts';

const ALPHA_CUTOFF = 1 / 255;
/** Outer Gaussian truncation in σ (`exp(-4)` floor). */
const RADIUS_CAP = Math.sqrt(8);
const GAUSS_FLOOR = Math.exp(-4);
const GAUSS_INV_SPAN = 1 / (1 - GAUSS_FLOOR);
const SORT_NEAR = 0.02;
const SORT_FAR = 1000;
const SORT_RANGE = Math.log2(SORT_FAR / SORT_NEAR);
const KEY_BITS = 16;
const CULLED_KEY = 2 ** KEY_BITS - 1;

// Spherical harmonics basis constants (degrees 1–3)
const SH_C1 = 0.4886025119029199;
const SH_C2_0 = 1.0925484305920792;
const SH_C2_1 = -1.0925484305920792;
const SH_C2_2 = 0.31539156525252005;
const SH_C2_3 = -1.0925484305920792;
const SH_C2_4 = 0.5462742152960396;
const SH_C3_0 = -0.5900435899266435;
const SH_C3_1 = 2.890611442640554;
const SH_C3_2 = -0.4570457994644658;
const SH_C3_3 = 0.3731763325901154;
const SH_C3_4 = -0.4570457994644658;
const SH_C3_5 = 1.445305721320277;
const SH_C3_6 = -0.5900435899266435;

/** Circumscribed octagon triangle strip (saves 17.2% area over an enclosing quad). */
const OCTAGON = /* @__PURE__ */ tgpu.const(d.arrayOf(d.vec2f, 8), [
  d.vec2f(1 - Math.SQRT2, -1),
  d.vec2f(Math.SQRT2 - 1, -1),
  d.vec2f(-1, 1 - Math.SQRT2),
  d.vec2f(1, 1 - Math.SQRT2),
  d.vec2f(-1, Math.SQRT2 - 1),
  d.vec2f(1, Math.SQRT2 - 1),
  d.vec2f(1 - Math.SQRT2, 1),
  d.vec2f(Math.SQRT2 - 1, 1),
]);

const QUAD = /* @__PURE__ */ tgpu.const(d.arrayOf(d.vec2f, 4), [
  d.vec2f(-1, -1),
  d.vec2f(1, -1),
  d.vec2f(-1, 1),
  d.vec2f(1, 1),
]);

const DrawArgs = /* @__PURE__ */ d.struct({
  vertexCount: d.u32,
  instanceCount: d.u32,
  firstVertex: d.u32,
  firstInstance: d.u32,
});

const ViewInfo = /* @__PURE__ */ d.struct({
  viewport: d.vec2f,
  activeCount: d.u32,
});

const countLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  keys: { storage: d.arrayOf(d.u32), access: 'readonly' },
  args: { storage: DrawArgs, access: 'mutable' },
});

const rotateVec = (q: d.v4f, v: d.v3f) => {
  'use gpu';
  const t = std.cross(q.xyz, v) * 2;
  return v + t * q.w + std.cross(q.xyz, t);
};

const rotateInv = (q: d.v4f, v: d.v3f) => {
  'use gpu';
  const inv = d.vec4f(-q.x, -q.y, -q.z, q.w);
  return rotateVec(inv, v);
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

const rotationMatrix = (q: d.v4f) => {
  'use gpu';
  const x2 = q.x + q.x;
  const y2 = q.y + q.y;
  const z2 = q.z + q.z;
  const xx = q.x * x2;
  const xy = q.x * y2;
  const xz = q.x * z2;
  const yy = q.y * y2;
  const yz = q.y * z2;
  const zz = q.z * z2;
  const wx = q.w * x2;
  const wy = q.w * y2;
  const wz = q.w * z2;
  return d.mat3x3f(
    1 - (yy + zz),
    xy + wz,
    xz - wy,
    xy - wz,
    1 - (xx + zz),
    yz + wx,
    xz + wy,
    yz - wx,
    1 - (xx + yy),
  );
};

const unpackSplat = (p: PackedSplat) => {
  'use gpu';
  const rxy = std.unpack2x16snorm(p.rotXY);
  const rzw = std.unpack2x16snorm(p.rotZW);
  const crg = std.unpack2x16float(p.colorRG);
  const cba = std.unpack2x16float(p.colorBA);
  return Splat({
    position: d.vec3f(p.x, p.y, p.z),
    opacity: cba.y,
    scale: d.vec3f(p.sx, p.sy, p.sz),
    rotation: d.vec4f(rxy, rzw),
    color: d.vec3f(crg, cba.x),
  });
};

const packColor = (rgba: d.v4f) => {
  'use gpu';
  return d.vec2u(std.pack2x16float(rgba.xy), std.pack2x16float(rgba.zw));
};

/** PlayCanvas normalized plateau core radius fraction (0 when opacity <= 1, widens up to 1.5625). */
const plateauCore = (opacity: number) => {
  'use gpu';
  const t = std.clamp(opacity - 1, 0, 0.5625);
  return std.max(0, std.sqrt(0.28986718 + 0.62504992 * t) - 0.53839315);
};

/** Exact σ radius where the normalized plateau Gaussian reaches threshold `threshold`. */
const profileRadius = (peak: number, core: number, threshold: number) => {
  'use gpu';
  const ratio = std.clamp(threshold / peak, 0, 1);
  const tail = std.sqrt(std.max(0, -2 * std.log(GAUSS_FLOOR + (1 - GAUSS_FLOOR) * ratio)));
  return RADIUS_CAP * core + (1 - core) * tail;
};

const Ellipse2D = /* @__PURE__ */ d.struct({
  major: d.vec2f,
  minor: d.vec2f,
  sig1: d.f32,
  sig2: d.f32,
  aaComp: d.f32,
});

/** Shared 3D->2D camera Jacobian, covariance and eigensystem for colour and depth projections. */
const projectEllipse = (
  cam: d.InferGPU<typeof cameras.Camera>,
  rel: d.v3f,
  fwd: d.v3f,
  eyeDepth: number,
  ortho: boolean,
  scaleX: number,
  scaleY: number,
  wq: d.v4f,
  ws: d.v3f,
  filterPx2: number,
  compensate: boolean,
) => {
  'use gpu';
  const lens = cameras.lensOf(cam);
  const rot = rotationMatrix(wq);
  let r0 = cam.right * (lens.x * scaleX);
  let r1 = cam.up * (lens.y * scaleY);
  if (!ortho) {
    const xy = d.vec2f(std.dot(rel, cam.right), std.dot(rel, cam.up));
    const lim = d.vec2f(1.3) / lens;
    const u = std.clamp(xy.x / eyeDepth, -lim.x, lim.x);
    const v = std.clamp(xy.y / eyeDepth, -lim.y, lim.y);
    const invZ = 1 / eyeDepth;
    r0 = (cam.right - fwd * u) * (lens.x * scaleX * invZ);
    r1 = (cam.up - fwd * v) * (lens.y * scaleY * invZ);
  }
  const a = r0 * rot * ws;
  const b = r1 * rot * ws;
  const c00 = std.dot(a, a);
  const c01 = std.dot(a, b);
  const c11 = std.dot(b, b);
  // `|a × b|²` equals `c00 c11 - c01²` without cancellation on thin splats
  const crossAB = std.cross(a, b);
  const detRaw = std.dot(crossAB, crossAB);
  const covX = c00 + filterPx2;
  const covZ = c11 + filterPx2;
  const detFilt = detRaw + filterPx2 * (c00 + c11) + filterPx2 * filterPx2;
  const aaComp = std.select(
    d.f32(1),
    std.sqrt(std.max(detRaw / std.max(detFilt, 1e-12), 0)),
    compensate,
  );

  const mid = 0.5 * (covX + covZ);
  const diff = 0.5 * (covX - covZ);
  const rad = std.length(d.vec2f(diff, c01));
  const lam1 = mid + rad;
  const lam2 = std.max(detFilt / std.max(lam1, 1e-12), 0);
  let major = d.vec2f(1, 0);
  if (rad >= 1e-10) {
    major =
      diff >= 0 ? std.normalize(d.vec2f(diff + rad, c01)) : std.normalize(d.vec2f(c01, rad - diff));
  }
  return Ellipse2D({
    major,
    minor: d.vec2f(-major.y, major.x),
    sig1: std.sqrt(lam1),
    sig2: std.sqrt(lam2),
    aaComp,
  });
};

/** Evaluates degree 1–3 SH from word-aligned inline quantized `u8` coefficients `(b - 128) / 128`. */
function makeShEvaluator(
  shBuf: (TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag) | undefined,
  degree: Degree,
): (rowIdx: number, dir: d.v3f) => d.v3f {
  if (!shBuf || degree === 0) {
    return () => {
      'use gpu';
      return d.vec3f(0);
    };
  }
  const shRead = shBuf.as('readonly');
  const words = SH_WORDS[degree];
  const coeffAt = (baseByte: number, k: number) => {
    'use gpu';
    const b0 = d.u32(baseByte) + d.u32(k) * d.u32(3);
    const b1 = b0 + d.u32(1);
    const b2 = b0 + d.u32(2);
    const r = (shRead.$[b0 >>> 2]! >>> ((b0 & 3) * 8)) & 255;
    const g = (shRead.$[b1 >>> 2]! >>> ((b1 & 3) * 8)) & 255;
    const b = (shRead.$[b2 >>> 2]! >>> ((b2 & 3) * 8)) & 255;
    return (d.vec3f(d.f32(r), d.f32(g), d.f32(b)) - 128) / 128;
  };
  return (rowIdx: number, dir: d.v3f) => {
    'use gpu';
    const base = rowIdx * (words * 4);
    const x = dir.x;
    const y = dir.y;
    const z = dir.z;
    let out =
      coeffAt(base, 0) * (-SH_C1 * y) +
      coeffAt(base, 1) * (SH_C1 * z) +
      coeffAt(base, 2) * (-SH_C1 * x);
    if (degree >= 2) {
      const xx = x * x;
      const yy = y * y;
      const zz = z * z;
      const xy = x * y;
      const yz = y * z;
      const xz = x * z;
      out =
        out +
        coeffAt(base, 3) * (SH_C2_0 * xy) +
        coeffAt(base, 4) * (SH_C2_1 * yz) +
        coeffAt(base, 5) * (SH_C2_2 * (2 * zz - xx - yy)) +
        coeffAt(base, 6) * (SH_C2_3 * xz) +
        coeffAt(base, 7) * (SH_C2_4 * (xx - yy));
      if (degree >= 3) {
        out =
          out +
          coeffAt(base, 8) * (SH_C3_0 * y * (3 * xx - yy)) +
          coeffAt(base, 9) * (SH_C3_1 * xy * z) +
          coeffAt(base, 10) * (SH_C3_2 * y * (4 * zz - xx - yy)) +
          coeffAt(base, 11) * (SH_C3_3 * z * (2 * zz - 3 * xx - 3 * yy)) +
          coeffAt(base, 12) * (SH_C3_4 * x * (4 * zz - xx - yy)) +
          coeffAt(base, 13) * (SH_C3_5 * z * (xx - yy)) +
          coeffAt(base, 14) * (SH_C3_6 * x * (xx - 3 * yy));
      }
    }
    return out;
  };
}

/** Counts visible splats after radix sort (first key equal to `CULLED_KEY`) via binary search. */
const countVisibleKernel = /* @__PURE__ */ tgpu.computeFn({
  workgroupSize: [1],
})(() => {
  'use gpu';
  const n = countLayout.$.keys.length;
  let lo = d.u32(0);
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (countLayout.$.keys[mid]! < CULLED_KEY) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  countLayout.$.args.vertexCount = 8;
  countLayout.$.args.instanceCount = lo;
  countLayout.$.args.firstVertex = 0;
  countLayout.$.args.firstInstance = 0;
});

interface DrawTarget {
  readonly target: GroupTarget;
  readonly sort: sorter.Sorter;
  readonly countPipe: TgpuComputePipeline;
  readonly renderPipe: TgpuRenderPipeline;
  readonly args: TgpuBuffer<typeof DrawArgs> & StorageFlag & IndirectFlag;
  readonly countBg: TgpuBindGroup<typeof countLayout.entries>;
  readonly destroy: () => void;
}

function checkStorageLimit(root: TgpuRoot, bytes: number, what: string) {
  const limit = Math.min(
    root.device.limits.maxStorageBufferBindingSize,
    root.device.limits.maxBufferSize,
  );
  if (bytes > limit) {
    throw new RangeError(
      `splats: ${what} (${bytes} B) exceeds device storage buffer limit (${limit} B). Lower count, capacity or SH degree.`,
    );
  }
}

/** Allocates shared projected/sort/count/draw resources for a colour pass description. */
function buildDrawTarget(
  root: TgpuRoot,
  into: passes.Into,
  capacity: number,
  label: string | undefined,
): DrawTarget {
  checkStorageLimit(
    root,
    capacity * d.sizeOf(ProjectedSplat),
    `projected buffer (${capacity} splats)`,
  );
  const projected = root.createBuffer(d.arrayOf(ProjectedSplat, capacity)).$usage('storage');
  const keys = root.createBuffer(d.arrayOf(d.u32, capacity)).$usage('storage');
  const order = root.createBuffer(d.arrayOf(d.u32, capacity)).$usage('storage');
  const args = root
    .createBuffer(DrawArgs, { vertexCount: 8, instanceCount: 0, firstVertex: 0, firstInstance: 0 })
    .$usage('storage', 'indirect');

  const sort = sorter.create(root, keys, {
    values: order,
    keyBits: KEY_BITS,
    ...(label ? { label: `${label}-sort` } : {}),
  });

  const countPipe = root
    .createComputePipeline({ compute: countVisibleKernel })
    .$name(label ? `${label}-count` : 'splats-count');
  const countBg = root.createBindGroup(countLayout, { keys, args });

  const projRead = projected.as('readonly');
  const orderRead = order.as('readonly');

  const renderPipe = into.pipeline(
    {
      ...(label ? { label: `${label}-draw` } : {}),
      Vertex: Corner,
      color: passes.shaded,
      primitive: { topology: 'triangle-strip' },
      translucent: true,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        const splatIdx = orderRead.$[instanceIndex]!;
        const p = projRead.$[splatIdx]!;
        const c = OCTAGON.$[vertexIndex]!;
        const a1 = std.unpack2x16float(p.axes.x);
        const a2 = std.unpack2x16float(p.axes.y);
        const pos = p.center + a1 * c.x + a2 * c.y;
        const colRG = std.unpack2x16float(p.color.x);
        const colBA = std.unpack2x16float(p.color.y);
        return Corner({
          position: d.vec4f(pos, p.depth, 1),
          gauss: c * p.radius,
          color: d.vec4f(colRG, colBA),
          world: p.world,
          core: p.core,
        });
      },
      pixelOf: (v) => {
        'use gpu';
        const r2 = std.dot(v.gauss, v.gauss);
        if (r2 > 8) std.discard();
        let alpha = d.f32(0);
        if (v.core > 0) {
          const r = std.sqrt(r2);
          const s = std.max(0, r - RADIUS_CAP * v.core) / (1 - v.core);
          alpha = v.color.w * std.max(0, std.exp(-0.5 * s * s) - GAUSS_FLOOR) * GAUSS_INV_SPAN;
        } else {
          alpha = v.color.w * std.max(0, std.exp(-0.5 * r2) - GAUSS_FLOOR) * GAUSS_INV_SPAN;
        }
        if (alpha < ALPHA_CUTOFF) std.discard();
        return Seen({
          world: v.world,
          color: d.vec4f(v.color.xyz * alpha, alpha),
        });
      },
    },
    root.pipe(into.inject()),
  );

  return {
    target: { projected, keys, order },
    sort,
    countPipe,
    renderPipe,
    args,
    countBg,
    destroy() {
      sort.destroy();
      projected.destroy();
      keys.destroy();
      order.destroy();
      args.destroy();
    },
  };
}

/** Shared colour + depth drawing orchestrator used by both single clouds and multi-cloud `group`. */
function buildGroupEngine(
  root: TgpuRoot,
  members: readonly GroupMember[],
  depthSources: readonly passes.Compound<d.Infer<typeof Seen>, d.Infer<typeof Corner>>[],
  label: string | undefined,
): Group {
  const offsets: number[] = [];
  let capacity = 0;
  for (const m of members) {
    offsets.push(capacity);
    capacity += m.capacity;
  }
  checkStorageLimit(
    root,
    capacity * d.sizeOf(ProjectedSplat),
    `projected buffer (${capacity} splats)`,
  );

  interface ColorEntry {
    readonly into: passes.Into;
    readonly projections: readonly GroupProjection[];
    readonly drawn: DrawTarget;
    readonly destroy: () => void;
  }

  const colorEntries = new Set<ColorEntry>();
  const depthBuilts = new Set<passes.Built>();

  const entryPipelines = (entry: ColorEntry): pipelines.Warmable[] => [
    ...entry.projections.map((p) => p.pipeline),
    entry.drawn.sort,
    entry.drawn.countPipe,
    entry.drawn.renderPipe,
  ];

  const buildColor = (into: passes.Into): passes.Built => {
    if (into.layers > 1) {
      throw new Error(
        'splats: layered colour passes (layers > 1) are not supported; draw splats into a single-layer colour pass.',
      );
    }
    const drawn = buildDrawTarget(root, into, capacity, label);
    const projections = members.map((m, k) => m.project(into, drawn.target, offsets[k]!));
    const entry: ColorEntry = {
      into,
      projections,
      drawn,
      destroy() {
        colorEntries.delete(entry);
        drawn.destroy();
      },
    };
    colorEntries.add(entry);
    return {
      draw(pass: TgpuRenderCommands) {
        pass.setPipeline(drawn.renderPipe);
        pass.drawIndirect(drawn.args, 0);
      },
      initAsync(compile = pipelines.compile) {
        return compile(entryPipelines(entry));
      },
      destroy: entry.destroy,
    };
  };

  const buildDepth = (into: passes.Into): passes.Built => {
    const builts = depthSources.map((src) => src.build(into));
    const built: passes.Built = {
      draw(pass: TgpuRenderCommands, layer: number) {
        for (const each of builts) each.draw(pass, layer);
      },
      async initAsync(compile = pipelines.compile) {
        await Promise.all(builts.map((each) => each.initAsync(compile)));
      },
      destroy() {
        depthBuilts.delete(built);
        for (const each of builts) each.destroy?.();
      },
    };
    depthBuilts.add(built);
    return built;
  };

  const handle: Group = {
    capacity,
    drawing: {
      build: (into) => (into.depthOnly ? buildDepth(into) : buildColor(into)),
    },
    sort(pass: TgpuComputePass) {
      for (const entry of colorEntries) {
        if (!entry.into.enabled) continue;
        for (const projection of entry.projections) {
          projection.place();
          pass.setPipeline(projection.pipeline);
          pass.dispatchWorkgroups(projection.groups);
        }
        entry.drawn.sort.sort(pass);
        pass.setPipeline(entry.drawn.countPipe);
        pass.setBindGroup(countLayout, entry.drawn.countBg);
        pass.dispatchWorkgroups(1);
      }
    },
    async initAsync(compile = pipelines.compile) {
      const warm: pipelines.Warmable[] = [];
      for (const entry of colorEntries) warm.push(...entryPipelines(entry));
      await Promise.all([
        compile(warm),
        ...[...depthBuilts].map((each) => each.initAsync(compile)),
      ]);
    },
    destroy() {
      for (const entry of Array.from(colorEntries)) entry.destroy();
      for (const built of Array.from(depthBuilts)) built.destroy?.();
    },
    [Symbol.dispose]() {
      handle.destroy();
    },
  };
  return handle;
}

/** Unified projection source interface implemented by static captures, GPU tables and streams. */
interface RenderSource {
  readonly capacity: number;
  readonly display: boolean;
  readonly antialiased: boolean;
  readonly readSplat: (index: number) => Splat;
  readonly evalSh: (index: number, dir: d.v3f) => d.v3f;
  readonly live: () => Live;
  /** Optional active-block buffer for streamed multi-LOD clouds. */
  readonly streamBlocks?: TgpuBuffer<d.WgslArray<typeof ActiveBlock>> & StorageFlag;
  readonly activeBlocksUni?: TgpuUniform<d.U32>;
  readonly activeBlocks?: () => number;
  /** Optional table row filtering. */
  readonly listIndex?: (i: number) => number;
  readonly gpuCount?: () => number;
  readonly gpuAlive?: (i: number) => boolean;
  readonly cpuSpan?: () => number;
  readonly destroy: () => void;
}

interface RendererConfig {
  readonly untone?: tone.Tone | null | undefined;
  readonly antialias: boolean;
  readonly editStatic?: (splat: Splat, index: number) => Splat;
  readonly editStream?: (splat: Splat, chunk: Chunk) => Splat;
  readonly shade?: (splat: Splat, point: shading.Point) => d.v3f;
  readonly settings?: Partial<d.InferInput<typeof Settings>> | undefined;
  readonly label?: string | undefined;
}

function buildCloud(
  root: TgpuRoot,
  source: RenderSource,
  config: RendererConfig,
  extraWarmables: readonly pipelines.Warmable[] = [],
): Splats {
  const { capacity, readSplat, evalSh } = source;
  const label = config.label;
  const settingsUni = root.createUniform(Settings, { ...defaults, ...config.settings });

  const isStream = source.streamBlocks !== undefined;
  const blocksRead = source.streamBlocks?.as('readonly');
  const activeBlocksUni = source.activeBlocksUni;
  const hasEditStatic = config.editStatic !== undefined;
  const hasEditStream = config.editStream !== undefined;
  const editStaticFn =
    config.editStatic ??
    ((s: Splat, _i: number) => {
      'use gpu';
      return s;
    });
  const editStreamFn =
    config.editStream ??
    ((s: Splat, _c: Chunk) => {
      'use gpu';
      return s;
    });
  const hasShade = config.shade !== undefined;
  const shadeFn =
    config.shade ??
    ((s: Splat, _p: shading.Point) => {
      'use gpu';
      return s.color;
    });
  const decodeDisplay = source.display && config.untone !== null;
  const hasUntone = decodeDisplay && config.untone !== undefined;
  const untoneFn =
    config.untone ??
    ((c: d.v3f) => {
      'use gpu';
      return c;
    });
  const filterPx2 = config.antialias ? 0.1 : 0.3;
  const aaCompensate = config.antialias;

  const hasList = source.listIndex !== undefined;
  const listIndexFn =
    source.listIndex ??
    ((i: number) => {
      'use gpu';
      return i;
    });
  const hasGpuCount = source.gpuCount !== undefined;
  const gpuCountFn =
    source.gpuCount ??
    (() => {
      'use gpu';
      return capacity;
    });
  const hasGpuAlive = source.gpuAlive !== undefined;
  const gpuAliveFn =
    source.gpuAlive ??
    ((_i: number) => {
      'use gpu';
      return true;
    });

  let destroyed = false;

  const projectInto = (into: passes.Into, target: GroupTarget, offset: number): GroupProjection => {
    const viewInfo = root.createUniform(ViewInfo, {
      viewport: d.vec2f(1, 1),
      activeCount: isStream ? 0 : capacity,
    });
    const projMut = target.projected.as('mutable');
    const keysMut = target.keys.as('mutable');
    const orderMut = target.order.as('mutable');
    const isReversed = into.reversed;

    let lastW = -1;
    let lastH = -1;
    let lastActive = -1;
    const place = () => {
      const { width, height } = into.region;
      const active = isStream
        ? source.activeBlocks!()
        : source.cpuSpan
          ? Math.min(capacity, source.cpuSpan())
          : capacity;
      if (width !== lastW || height !== lastH || active !== lastActive) {
        lastW = width;
        lastH = height;
        lastActive = active;
        viewInfo.write({ viewport: d.vec2f(width, height), activeCount: active });
      }
    };

    const projectKernel = tgpu.computeFn({
      workgroupSize: [THREADS],
      in: {
        gid: d.builtin.globalInvocationId,
        wid: d.builtin.workgroupId,
        lid: d.builtin.localInvocationId,
      },
    })(({ gid, wid, lid }) => {
      'use gpu';
      const idx = gid.x;
      if (idx >= capacity) return;
      const slot = offset + idx;
      // Always initialize full capacity so the radix sort never sees stale keys from prior frames
      keysMut.$[slot] = CULLED_KEY;
      orderMut.$[slot] = slot;

      const vi = viewInfo.$;
      let phys = idx;
      let chunkLevel = d.u32(0);
      let chunkShown = d.f32(1);

      if (isStream) {
        if (wid.x >= vi.activeCount) return;
        const blk = blocksRead!.$[wid.x]!;
        if (lid.x >= blk.count) return;
        phys = blk.first + lid.x;
        chunkLevel = blk.level;
        chunkShown = blk.shown;
      } else {
        if (idx >= vi.activeCount) return;
        if (hasGpuCount && idx >= gpuCountFn()) return;
        phys = hasList ? listIndexFn(idx) : idx;
        if (hasGpuAlive && !gpuAliveFn(phys)) return;
      }

      let s = readSplat(phys);
      if (isStream) {
        let opacity = s.opacity;
        if (chunkShown < d.f32(0.999)) {
          const t = std.smoothstep(d.f32(0), d.f32(1), std.saturate(chunkShown));
          const base = std.min(s.opacity, d.f32(0.995));
          const extra = std.max(s.opacity - d.f32(0.995), d.f32(0));
          opacity = d.f32(1) - std.pow(d.f32(1) - base, t) + extra * t;
        }
        s = Splat({
          position: s.position,
          opacity,
          scale: s.scale,
          rotation: s.rotation,
          color: s.color,
        });
        if (hasEditStream) s = editStreamFn(s, Chunk({ level: chunkLevel, shown: chunkShown }));
      } else if (hasEditStatic) {
        s = editStaticFn(s, phys);
      }

      const cfg = settingsUni.$;
      const baseAlpha = s.opacity * cfg.opacity;
      if (baseAlpha <= ALPHA_CUTOFF) return;

      const cq = std.normalize(cfg.rotation);
      const worldPos = rotateVec(cq, s.position * cfg.size) + cfg.position;
      const clip = cameras.toClip(worldPos);
      if (clip.w <= 1e-6 || clip.z < 0 || clip.z > clip.w) return;

      const cam = cameras.current.$;
      const fwd = cameras.forwardOf(cam);
      const rel = worldPos - cam.position;
      const eyeDepth = std.dot(rel, fwd);
      const m = cam.viewProjection;
      const ortho =
        std.abs(m.columns[0].w) + std.abs(m.columns[1].w) + std.abs(m.columns[2].w) < 1e-6;
      if (!ortho && eyeDepth <= 1e-5) return;

      const vp = vi.viewport;
      const wq = mulQuat(cq, std.normalize(s.rotation));
      const ws = std.max(s.scale * (cfg.size * cfg.splatScale), d.vec3f(1e-6));
      const el = projectEllipse(
        cam,
        rel,
        fwd,
        eyeDepth,
        ortho,
        vp.x * 0.5,
        vp.y * 0.5,
        wq,
        ws,
        filterPx2,
        aaCompensate,
      );

      const effAlpha = baseAlpha * el.aaComp;
      const peak = std.min(effAlpha, 1);
      if (peak <= ALPHA_CUTOFF) return;
      const core = plateauCore(effAlpha);
      const radius = profileRadius(peak, core, ALPHA_CUTOFF);

      const center = clip.xy / clip.w;
      const extX =
        (std.abs(el.major.x) * el.sig1 + std.abs(el.minor.x) * el.sig2) * radius * (2 / vp.x);
      const extY =
        (std.abs(el.major.y) * el.sig1 + std.abs(el.minor.y) * el.sig2) * radius * (2 / vp.y);
      if (
        center.x + extX < -1 ||
        center.x - extX > 1 ||
        center.y + extY < -1 ||
        center.y - extY > 1
      ) {
        return;
      }

      const axis1 = (el.major * (el.sig1 * radius * 2)) / vp;
      const axis2 = (el.minor * (el.sig2 * radius * 2)) / vp;

      const worldDir = std.normalize(cameras.towards(cam, worldPos) * -1);
      const localDir = rotateInv(cq, worldDir);
      let rgb = std.max(s.color + evalSh(phys, localDir), d.vec3f(0));
      if (decodeDisplay) {
        rgb = srgbToLinear(std.saturate(rgb));
        if (hasUntone) rgb = untoneFn(rgb);
      }
      rgb = rgb * cfg.intensity;

      if (hasShade) {
        const shadedSplat = Splat({
          position: worldPos,
          opacity: effAlpha,
          scale: ws,
          rotation: wq,
          color: rgb,
        });
        const rawNormal = normalOf(shadedSplat);
        const toEye = worldDir * -1;
        const facingNormal = std.select(rawNormal * -1, rawNormal, std.dot(rawNormal, toEye) >= 0);
        rgb = std.max(shadeFn(shadedSplat, shading.pointAt(worldPos, facingNormal)), d.vec3f(0));
      }

      const ndcDepth = clip.z / clip.w;
      projMut.$[slot] = ProjectedSplat({
        center,
        depth: ndcDepth,
        radius,
        axes: d.vec2u(std.pack2x16float(axis1), std.pack2x16float(axis2)),
        color: packColor(d.vec4f(rgb, peak)),
        world: worldPos,
        core,
      });

      let key = d.u32(0);
      if (ortho) {
        const zNorm = isReversed ? ndcDepth : 1 - ndcDepth;
        key = d.u32(std.saturate(zNorm) * (CULLED_KEY - 1));
      } else {
        const norm = std.saturate(std.log2(eyeDepth / SORT_NEAR) / SORT_RANGE);
        key = d.u32((1 - norm) * (CULLED_KEY - 1));
      }
      keysMut.$[slot] = key;
    });

    const pipeline = root
      .pipe(into.inject())
      .createComputePipeline({ compute: projectKernel })
      .$name(label ? `${label}-project` : 'splats-project');

    return { pipeline, groups: Math.ceil(capacity / THREADS), place };
  };

  const depthCompound: passes.Compound<d.Infer<typeof Seen>, d.Infer<typeof Corner>> = {
    build(into: passes.Into): passes.Built {
      const DepthCorner = d.struct({ position: d.vec4f, gauss: d.vec2f });

      const pipe = into.pipeline(
        {
          ...(label ? { label: `${label}-depth` } : {}),
          Vertex: DepthCorner,
          primitive: { topology: 'triangle-strip' },
          at: (vertexIndex: number, instanceIndex: number) => {
            'use gpu';
            const hidden = DepthCorner({ position: d.vec4f(0, 0, 2, 1), gauss: d.vec2f(0) });
            let phys = instanceIndex;
            let chunkLevel = d.u32(0);
            let chunkShown = d.f32(1);

            if (isStream) {
              const blk = blocksRead!.$[instanceIndex >>> 8]!;
              const lane = instanceIndex & 255;
              if (lane >= blk.count) return hidden;
              phys = blk.first + lane;
              chunkLevel = blk.level;
              chunkShown = blk.shown;
            } else {
              if (hasGpuCount && instanceIndex >= gpuCountFn()) return hidden;
              phys = hasList ? listIndexFn(instanceIndex) : instanceIndex;
              if (hasGpuAlive && !gpuAliveFn(phys)) return hidden;
            }

            let s = readSplat(phys);
            if (isStream) {
              s = Splat({
                position: s.position,
                opacity: s.opacity * chunkShown,
                scale: s.scale,
                rotation: s.rotation,
                color: s.color,
              });
              if (hasEditStream)
                s = editStreamFn(s, Chunk({ level: chunkLevel, shown: chunkShown }));
            } else if (hasEditStatic) {
              s = editStaticFn(s, phys);
            }

            const cfg = settingsUni.$;
            const effAlpha = s.opacity * cfg.opacity;
            const peak = std.min(effAlpha, 1);
            const solid = std.max(cfg.solid, ALPHA_CUTOFF);
            if (peak <= solid) return hidden;

            const cq = std.normalize(cfg.rotation);
            const worldPos = rotateVec(cq, s.position * cfg.size) + cfg.position;
            const clip = cameras.toClip(worldPos);
            if (clip.w <= 1e-6 || clip.z < 0 || clip.z > clip.w) return hidden;

            const cam = cameras.current.$;
            const fwd = cameras.forwardOf(cam);
            const rel = worldPos - cam.position;
            const eyeDepth = std.dot(rel, fwd);
            const m = cam.viewProjection;
            const ortho =
              std.abs(m.columns[0].w) + std.abs(m.columns[1].w) + std.abs(m.columns[2].w) < 1e-6;
            if (!ortho && eyeDepth <= 1e-5) return hidden;

            const wq = mulQuat(cq, std.normalize(s.rotation));
            const ws = std.max(s.scale * (cfg.size * cfg.splatScale), d.vec3f(1e-6));
            const el = projectEllipse(
              cam,
              rel,
              fwd,
              eyeDepth,
              ortho,
              d.f32(1),
              d.f32(1),
              wq,
              ws,
              d.f32(0),
              false,
            );
            const core = plateauCore(effAlpha);
            const cutRadius = profileRadius(peak, core, solid);

            const c = QUAD.$[vertexIndex]!;
            const center = clip.xy / clip.w;
            const pos =
              center +
              el.major * (el.sig1 * cutRadius * c.x) +
              el.minor * (el.sig2 * cutRadius * c.y);
            return DepthCorner({ position: d.vec4f(pos, clip.z / clip.w, 1), gauss: c });
          },
          cutout: (v) => {
            'use gpu';
            return std.dot(v.gauss, v.gauss) > 1;
          },
        },
        root.pipe(into.inject()),
      );

      return {
        draw(pass: TgpuRenderCommands) {
          const active = isStream
            ? source.activeBlocks!() * THREADS
            : source.cpuSpan
              ? Math.min(capacity, source.cpuSpan())
              : capacity;
          if (active <= 0) return;
          pass.setPipeline(pipe);
          pass.draw(4, active);
        },
        initAsync(compile = pipelines.compile) {
          return compile([pipe]);
        },
      };
    },
  };

  const member: GroupMember = {
    capacity,
    get destroyed() {
      return destroyed;
    },
    project: projectInto,
  };

  const engine = buildGroupEngine(root, [member], [depthCompound], label);

  const readPublicSplat = (index: number) => {
    'use gpu';
    if (isStream) {
      const blkIdx = index >>> 8;
      if (blkIdx >= activeBlocksUni!.$) return emptySplat();
      const blk = blocksRead!.$[blkIdx]!;
      const lane = index & 255;
      if (lane >= blk.count) return emptySplat();
      return readSplat(blk.first + lane);
    }
    return readSplat(index);
  };

  const gpu = {
    splat: (index: number) => {
      'use gpu';
      return readPublicSplat(index);
    },
    position: (index: number) => {
      'use gpu';
      const s = readPublicSplat(index);
      const cfg = settingsUni.$;
      return rotateVec(std.normalize(cfg.rotation), s.position * cfg.size) + cfg.position;
    },
    radius: (index: number) => {
      'use gpu';
      const s = readPublicSplat(index);
      const cfg = settingsUni.$;
      return std.max(s.scale.x, std.max(s.scale.y, s.scale.z)) * cfg.size * cfg.splatScale;
    },
  };

  const handle: Splats = {
    capacity,
    settings: settingsUni,
    drawing: engine.drawing,
    sort: engine.sort,
    gpu,
    live: source.live,
    async initAsync(compile = pipelines.compile) {
      await Promise.all([engine.initAsync(compile), compile([...extraWarmables])]);
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      engine.destroy();
      source.destroy();
    },
    [Symbol.dispose]() {
      handle.destroy();
    },
    [GROUP_MEMBER]: member,
  };
  return handle;
}

const emptySplat = () => {
  'use gpu';
  return Splat({
    position: d.vec3f(0),
    opacity: 0,
    scale: d.vec3f(0),
    rotation: d.vec4f(0, 0, 0, 1),
    color: d.vec3f(0),
  });
};

const alwaysAlive = () => {
  'use gpu';
  return true;
};

/**
 * Allocates GPU storage for `source` (`data`, `read` or `readSog`) and returns a `Splats` handle
 * whose `drawing` composes into Kit render passes.
 *
 * @param source opaque splat data from a reader or `data()`, which you can drop afterwards
 * @param options tone inversion, antialiasing, hooks and initial settings
 * @returns a `Splats` handle with `drawing`, `sort`, `settings`, `gpu` and `destroy`
 */
export function create(root: TgpuRoot, source: Data, options: Options = {}): Splats {
  const internal = source[SOURCE];
  const { count, degree } = source;
  const shWords = SH_WORDS[degree];

  checkStorageLimit(root, count * d.sizeOf(PackedSplat), `splat buffer (${count} splats)`);
  if (shWords > 0) {
    checkStorageLimit(root, count * shWords * 4, `SH buffer (${count} splats, degree ${degree})`);
  }
  checkStorageLimit(root, count * d.sizeOf(ProjectedSplat), `projected buffer (${count} splats)`);

  let splatsBuf: TgpuBuffer<d.WgslArray<typeof PackedSplat>> & StorageFlag;
  let shBuf: (TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag) | undefined;
  let display: boolean;
  let antialiased: boolean;

  if (internal.kind === 'sog') {
    const enc = root.createCommandEncoder();
    const decoded = decodeStaticSog(
      root,
      enc,
      internal.meta,
      internal.pictures,
      count,
      internal.sourceBands,
      degree,
    );
    enc.submit();
    decoded.release();
    splatsBuf = decoded.splats;
    shBuf = decoded.sh;
    display = true;
    antialiased = internal.antialiased;
  } else {
    splatsBuf = root.createBuffer(d.arrayOf(PackedSplat, count)).$usage('storage');
    root.device.queue.writeBuffer(
      root.unwrap(splatsBuf),
      0,
      internal.splats as Uint32Array<ArrayBuffer>,
    );
    if (internal.sh && shWords > 0) {
      shBuf = root.createBuffer(d.arrayOf(d.u32, count * shWords)).$usage('storage');
      root.device.queue.writeBuffer(root.unwrap(shBuf), 0, internal.sh as Uint32Array<ArrayBuffer>);
    }
    display = internal.display;
    antialiased = internal.antialiased;
  }

  const splatsRead = splatsBuf.as('readonly');
  const evalSh = makeShEvaluator(shBuf, degree);

  return buildCloud(
    root,
    {
      capacity: count,
      display,
      antialiased,
      readSplat: (index: number) => {
        'use gpu';
        return unpackSplat(splatsRead.$[index]!);
      },
      evalSh,
      live: () => ({ capacity: count, alive: alwaysAlive }),
      destroy() {
        splatsBuf.destroy();
        shBuf?.destroy();
      },
    },
    {
      untone: options.untone,
      antialias: options.antialias ?? antialiased,
      ...(options.edit ? { editStatic: options.edit } : {}),
      ...(options.shade ? { shade: options.shade } : {}),
      settings: options.settings,
      label: options.label,
    },
  );
}

/**
 * Borrows a GPU `table.Rows` collection and projects, sorts and draws each row as a 3D Gaussian
 * splat via the `'use gpu'` `splat(row, index)` callback.
 *
 * @param root the TypeGPU root that allocates projection and sort resources
 * @param rows borrowed table rows supplying per-splat data on the GPU
 * @param options `splat` converter callback, optional live list, shade hook and settings
 * @returns a `Splats` handle that frees its own sort and projection buffers, never `rows`
 */
export function from<T extends AnyTableDef>(
  root: TgpuRoot,
  rows: Rows<T>,
  options: FromOptions<RowOf<T>>,
): Splats {
  const capacity = rows.capacity;
  const rowReader = options.splat;
  const list = options.list;
  const live = rows.live();

  return buildCloud(
    root,
    {
      capacity: list ? list.capacity : capacity,
      display: false,
      antialiased: true,
      readSplat: (index: number) => {
        'use gpu';
        return rowReader(rows.gpu.row(index), index);
      },
      evalSh: () => {
        'use gpu';
        return d.vec3f(0);
      },
      live: () => live,
      ...(list
        ? { gpuCount: list.count, listIndex: list.slot }
        : { ...(live.span ? { cpuSpan: live.span } : {}), gpuAlive: live.alive }),
      destroy() {},
    },
    {
      untone: null,
      antialias: true,
      ...(options.shade ? { shade: options.shade } : {}),
      settings: options.settings,
      label: options.label,
    },
  );
}

/**
 * Streams a PlayCanvas multi-LOD (`lod-meta.json`) splat scene into a fixed-capacity paged GPU
 * pool. Call `update(frame)` before `sort(pass)` each frame to frustum-cull, pick LOD levels by
 * projected size, fetch missing chunks asynchronously and decode at most one newly arrived SOG
 * unit into `frame.encoder` with zero hidden submits.
 *
 * @param root the TypeGPU root that owns the paged splat and SH pools
 * @param lod opaque manifest from `readLod(meta, load, options?)`
 * @param options `camera` view, `capacity` budget, tone inversion, antialiasing, hooks and initial settings
 * @returns a `Streamed` cloud extending `Splats` with `update(frame)`, `setBudget` and stats
 */
export function stream(root: TgpuRoot, lod: Lod, options: StreamOptions): Streamed {
  let settingsView = new Float32Array(12);
  const readSettings = () => {
    const v = settingsView;
    return {
      position: [v[0]!, v[1]!, v[2]!] as const,
      size: v[3]!,
      rotation: [v[4]!, v[5]!, v[6]!, v[7]!] as const,
      splatScale: v[11]!,
    };
  };

  const state = createStreamState(
    root,
    lod,
    options.camera,
    options.capacity,
    readSettings,
    options.label,
    options.onError,
  );
  const splatsRead = state.splatsBuf.as('readonly');
  const blocksRead = state.blocksBuf.as('readonly');
  const activeBlocksUni = state.activeBlocksUni;
  const evalSh = makeShEvaluator(state.shBuf, state.degree);
  const streamAlive = (index: number) => {
    'use gpu';
    const blkIdx = index >>> 8;
    if (blkIdx >= activeBlocksUni.$) return false;
    return (index & 255) < blocksRead.$[blkIdx]!.count;
  };

  const base = buildCloud(
    root,
    {
      capacity: state.capacity,
      display: true,
      antialiased: state.antialiased,
      readSplat: (index: number) => {
        'use gpu';
        return unpackSplat(splatsRead.$[index]!);
      },
      evalSh,
      live: () => ({ capacity: state.capacity, alive: streamAlive }),
      streamBlocks: state.blocksBuf,
      activeBlocksUni: state.activeBlocksUni,
      activeBlocks: () => state.activeBlocks,
      destroy: state.destroy,
    },
    {
      untone: options.untone,
      antialias: options.antialias ?? state.antialiased,
      ...(options.edit ? { editStream: options.edit } : {}),
      ...(options.shade ? { shade: options.shade } : {}),
      settings: options.settings,
      label: options.label,
    },
    [state.decodePipe],
  );

  // Live view into the uniform's CPU backing buffer so `settings.patch` stays in sync
  // automatically. Initial values go straight to the GPU, so the view starts with them copied in.
  settingsView = new Float32Array(base.settings.buffer.arrayBuffer, 0, 12);
  const initial = { ...defaults, ...options.settings };
  settingsView.set(initial.position);
  settingsView[3] = initial.size;
  settingsView.set(initial.rotation, 4);
  settingsView[11] = initial.splatScale;

  return {
    ...base,
    update: state.update,
    setBudget: state.setBudget,
    get drawn() {
      return state.drawn;
    },
    get resident() {
      return state.resident;
    },
    get loading() {
      return state.loading;
    },
    get levels() {
      return state.levels;
    },
    [Symbol.dispose]() {
      base.destroy();
    },
  };
}

/**
 * Sorts several clouds (`create`, `from` or `stream`) as one, so their splats blend in depth
 * order where they overlap. Call `group.sort(pass)` instead of each member's `sort`, and add
 * `group.drawing` to pass descriptions instead of the members' drawings.
 *
 * @param members clouds from `create`, `from` or `stream`
 * @param options optional label for GPU captures
 * @returns a `Group` handle whose `destroy()` must be called before its members
 */
export function group(
  root: TgpuRoot,
  members: readonly Splats[],
  options: { readonly label?: string } = {},
): Group {
  if (members.length < 1) throw new RangeError('splats.group: expected at least one member.');
  return buildGroupEngine(
    root,
    members.map((m) => m[GROUP_MEMBER]),
    members.map((m) => m.drawing),
    options.label,
  );
}

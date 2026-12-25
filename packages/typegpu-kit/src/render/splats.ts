/*
 * Portions of the SOG GPU decode and radix-sorted splat projection are adapted from
 * TypeGPU's Gaussian splatting example (feat/gaussian-splatting@135004078).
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
 * @submits setup `create` bounds each run of 256 splats in a setup compute pass, after one that
 * decodes static SOG data, whose staging textures and pipeline are freed there. `stream` never submits — it records decodes into
 * the caller's `frame.encoder` during `update(frame)`.
 * @allocates when a streamed chunk is larger than any before it: reusable staging textures and
 * their bind group in `stream.update(frame)`
 * @binds 6 storage, 3 uniform: the projection kernel for `create` and `stream` (up to 3 source or
 * block buffers plus projected, keys and order; camera, cloud settings and view uniforms)
 * @binds 7 storage, 3 uniform: the projection kernel for `from` with a host+device table and live
 * list (up to 4 table/list buffers plus projected, keys and order). `order` is a buffer of its own
 * only above `sorter.MAX_ORDER` splats; below it the kernels bind one storage buffer less
 * @binds 3 storage, 3 uniform: the kernel that lists the runs on screen and compares camera,
 * settings and view with the last frame. The one that finds the runs binds 2 storage
 * @binds 3 storage, 1 uniform: SOG decode pass in `create` and `stream.update` (with 7 sampled
 * plane textures)
 * @binds 6 storage, 1 uniform: `sorter` radix scatter inside `sort(pass)`, 4 up to
 * `sorter.MAX_ORDER` splats
 * @binds 2 storage: the colour drawing's vertex stage (`projected` and `order`); 0 in fragment
 * @binds 2 storage, 2 uniform: depth-only shadow/cutout vertex stage for packed/stream clouds; 0 in fragment
 * @owns buffers, textures, pipelines, bind groups, a sorter: the packed splat and inline SH
 * storage (or paged pools and block table for `stream`), cloud settings, and for each colour pass
 * description the projected splats, keys, order, draw and dispatch arguments, the last frame's
 * inputs, view uniform, kernels, draw pipeline and sorter. A `group` owns one shared projected/sort/draw set sized across all members.
 * @records `stream.update(frame)` records at most one SOG decode compute pass into `frame.encoder`
 * when a fetched unit arrives. `sort(pass)` records per member two small dispatches, which list
 * its runs on screen and compare its inputs, and a projection of those runs, then one 16-bit radix
 * sort and one count dispatch per enabled colour description. While no member's inputs changed, the
 * projections and the sort's steps exit early or run no workgroups. `drawing` records one indirect
 * draw of 4 vertices per visible splat in a colour pass, and one instanced 4-vertex draw per active
 * splat in a depth-only pass.
 */

import { srgbToLinear } from '@typegpu/color';
import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuComputeFn,
  type TgpuComputePass,
  type TgpuRenderCommands,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import * as cameras from '../cameras.ts';
import * as passes from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import * as sorter from '../sorter.ts';
import type { Live } from '../rows.ts';
import type { AnyTableDef, RowOf, Rows } from '../table.ts';
import * as shading from './shading.ts';
import { ActiveBlock, createStreamState, decodeStaticSog, THREADS } from './splats/stream.ts';
import {
  Chunk,
  Corner,
  defaults,
  GROUP_MEMBER,
  Inputs,
  normalOf,
  PackedSplat,
  ProjectedSplat,
  Seen,
  Settings,
  SH_LIMIT,
  SH_WORDS,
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

export { close, data, read, readLod, readSog } from './splats/readers.ts';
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
const KEY_BITS = 16;
/** Nearest to farthest depth a perspective key spans at most, for a far plane at infinity. */
const MIN_NEAR_OVER_FAR = 2 ** -24;
/** The longest projected half-axis in clip units that a half float still holds. */
const AXIS_CAP = 60_000;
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

// Up to this many runs, workgroups that return at once cost less than an indirect dispatch, which
// browsers check on the CPU
const DIRECT_RUNS = 1024;
const flags = /* @__PURE__ */ tgpu.workgroupVar(d.atomic(d.u32));
const counts = /* @__PURE__ */ tgpu.workgroupVar(d.arrayOf(d.u32, THREADS));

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
  /** Changes with a stream's block table. */
  version: d.u32,
});

/** Whether a sphere, and `grow` around it, lies behind a plane. */
const beyond = (plane: d.v4f, at: d.v4f, radius: number, grow: number) => {
  'use gpu';
  return std.dot(plane, at) + std.length(plane.xyz) * radius + grow < 0;
};

/** Bounds the visible splats of each run of `THREADS`, in the rows after the last splat. */
function boundChunks(
  root: TgpuRoot,
  enc: TgpuCommandEncoder,
  splats: TgpuBuffer<d.WgslArray<typeof PackedSplat>> & StorageFlag,
  count: number,
) {
  const chunks = Math.ceil(count / THREADS);
  const rows = splats.as('mutable');
  const kernel = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= chunks) return;
    const first = gid.x * THREADS;
    const end = std.min(first + THREADS, count);
    let low = d.vec3f(1e30);
    let high = d.vec3f(-1e30);
    let scale = d.f32(0);
    for (let i = first; i < end; i++) {
      const s = unpackSplat(rows.$[i]!);
      if (s.opacity <= 0) continue;
      low = std.min(low, s.position);
      high = std.max(high, s.position);
      scale = std.max(scale, std.max(s.scale.x, std.max(s.scale.y, s.scale.z)));
    }
    const centre = (low + high) * 0.5;
    let radius = d.f32(-1);
    for (let i = first; i < end; i++) {
      const s = unpackSplat(rows.$[i]!);
      if (s.opacity > 0) radius = std.max(radius, std.distance(s.position, centre));
    }
    const out = count + gid.x;
    rows.$[out]!.x = centre.x;
    rows.$[out]!.y = centre.y;
    rows.$[out]!.z = centre.z;
    rows.$[out]!.sx = radius;
    rows.$[out]!.sy = scale;
  });
  const pass = enc.beginComputePass({ label: 'splats-bounds' });
  pass.setPipeline(root.createComputePipeline({ compute: kernel }).$name('splats-bounds'));
  pass.dispatchWorkgroups(Math.ceil(chunks / 64));
  pass.end();
}

const alwaysAlive = () => {
  'use gpu';
  return true;
};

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

/** PlayCanvas normalized plateau core radius fraction (0 when opacity <= 1, widens up to 1.5625). */
const plateauCore = (opacity: number) => {
  'use gpu';
  const t = std.clamp(opacity - 1, 0, 0.5625);
  return std.max(0, std.sqrt(0.28986718 + 0.62504992 * t) - 0.53839315);
};

/** Exact σ radius where the normalized plateau Gaussian falls to `threshold`. */
const profileRadius = (peak: number, core: number, threshold: number) => {
  'use gpu';
  const ratio = std.clamp(threshold / peak, 0, 1);
  const tail = std.sqrt(std.max(0, -2 * std.log(GAUSS_FLOOR + (1 - GAUSS_FLOOR) * ratio)));
  return RADIUS_CAP * core + (1 - core) * tail;
};

/**
 * Nearness from 0 at the far plane to 1 at the near one: even steps of depth under an orthographic
 * projection, and of its logarithm under a perspective one. Takes the transposed view-projection.
 */
const nearnessOf = (rows: d.m4x4f, clip: d.v4f, reversed: boolean) => {
  'use gpu';
  const depth = clip.z / clip.w;
  const w = rows.columns[3];
  const ww = std.dot(w.xyz, w.xyz);
  if (ww < 1e-12) return std.saturate(std.select(1 - depth, depth, reversed));
  // `clip.z = slope * clip.w + shift`, which holds the planes
  const z = rows.columns[2];
  const slope = std.dot(z.xyz, w.xyz) / ww;
  const shift = z.w - slope * w.w;
  const s = std.select(slope, 1 - slope, reversed);
  const near = std.abs(shift / s);
  // Less than the ratio by what rounding may add to it
  const nearOverFar = std.clamp((s - 1) / s - 5e-7, MIN_NEAR_OVER_FAR, 0.5);
  return std.saturate(1 - std.log2(clip.w / near) / -std.log2(nearOverFar));
};

const Ellipse2D = /* @__PURE__ */ d.struct({
  major: d.vec2f,
  minor: d.vec2f,
  sig1: d.f32,
  sig2: d.f32,
  aaComp: d.f32,
});

/**
 * Projection Jacobian, screen covariance and its eigensystem, shared by colour and depth passes.
 * Takes the transposed view-projection.
 */
const projectEllipse = (
  rows: d.m4x4f,
  clip: d.v4f,
  scaleX: number,
  scaleY: number,
  wq: d.v4f,
  ws: d.v3f,
  filterPx2: number,
  compensate: boolean,
) => {
  'use gpu';
  const rot = rotationMatrix(wq);
  // The derivative of `clip.xy / clip.w`, for any projection. Past the edge it is taken nearer
  // the view, where splats beside the eye would stretch without bound
  const at = std.clamp(clip.xy / clip.w, d.vec2f(-1.3), d.vec2f(1.3));
  const w = rows.columns[3].xyz;
  const a = (rows.columns[0].xyz - w * at.x) * (scaleX / clip.w) * rot * ws;
  const b = (rows.columns[1].xyz - w * at.y) * (scaleY / clip.w) * rot * ws;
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

/** Evaluates degree 1–3 SH from word-aligned inline `u8` coefficients, as `quantizeSh` stores them. */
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
    const v = (d.vec3f(d.f32(r), d.f32(g), d.f32(b)) - 128) / 127;
    return v * std.abs(v) * SH_LIMIT;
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
      out =
        out +
        coeffAt(base, 3) * (SH_C2_0 * xy) +
        coeffAt(base, 4) * (SH_C2_1 * y * z) +
        coeffAt(base, 5) * (SH_C2_2 * (2 * zz - xx - yy)) +
        coeffAt(base, 6) * (SH_C2_3 * x * z) +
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

function checkStorageLimit(root: TgpuRoot, bytes: number, what: string) {
  const { maxStorageBufferBindingSize, maxBufferSize } = root.device.limits;
  const limit = Math.min(maxStorageBufferBindingSize, maxBufferSize);
  if (bytes > limit) {
    throw new RangeError(
      `splats: ${what} (${bytes} B) exceeds device storage buffer limit (${limit} B). Request more of maxStorageBufferBindingSize and maxBufferSize in \`requiredLimits\`, or lower count, capacity or SH degree.`,
    );
  }
}

/** Shared projected splats, sort, visible count and indirect draw for one colour description. */
function buildColor(
  root: TgpuRoot,
  into: passes.Into,
  runs: number,
  members: readonly GroupMember[],
  label?: string,
) {
  if (into.layers > 1) {
    throw new Error('splats: draw splats into a single-layer colour pass, not a layered one.');
  }
  const capacity = runs * THREADS;
  const states = capacity + runs;
  const projected = root
    .createBuffer(d.arrayOf(ProjectedSplat, states + members.length))
    .$usage('storage');
  const keys = root.createBuffer(d.arrayOf(d.u32, capacity)).$usage('storage');
  const ownOrder =
    capacity > sorter.MAX_ORDER
      ? root.createBuffer(d.arrayOf(d.u32, capacity)).$usage('storage')
      : undefined;
  const order = ownOrder ?? keys;
  const args = root
    .createBuffer(DrawArgs, { vertexCount: 4, instanceCount: 0, firstVertex: 0, firstInstance: 0 })
    .$usage('storage', 'indirect');
  const live = members.some((m) => m.live);
  const work = root
    .createBuffer(
      d.arrayOf(d.vec4u, members.length),
      members.map(() => d.vec4u(0, 1, 1, 0)),
    )
    .$usage('storage', 'indirect');
  const seen = root.createBuffer(d.arrayOf(Inputs, members.length)).$usage('storage');
  const workRead = work.as('readonly');
  // None in a frame that keeps the last order. An indirect dispatch per step would skip more on
  // the GPU, but browsers check each one on the CPU, which costs more than the sort
  const count = () => {
    'use gpu';
    const last = workRead.$[members.length - 1]!;
    return last.y * last.w * THREADS;
  };
  const sorting = { skip: CULLED_KEY, count };
  const sort = ownOrder
    ? sorter.create(root, keys, { values: ownOrder, keyBits: KEY_BITS, ...sorting })
    : sorter.order(root, keys, sorting);
  const argsMut = args.as('mutable');
  const countVisible = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    if (workRead.$[0]!.y > 0) argsMut.$.instanceCount = sort.kept();
  });
  const countPipe = root
    .createComputePipeline({ compute: countVisible })
    .$name(label ? `${label}-count` : 'splats-count');
  const projRead = projected.as('readonly');
  const orderRead = order.as('readonly');

  const renderPipe = into.pipeline(
    {
      ...(label && { label: `${label}-draw` }),
      Vertex: Corner,
      color: passes.shaded,
      // Every corner of a splat has the same `w`, and the same of these
      flat: ['color', 'world', 'core'],
      linear: ['gauss'],
      primitive: { topology: 'triangle-strip' },
      translucent: true,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        const p = projRead.$[orderRead.$[instanceIndex]!]!;
        const c = QUAD.$[vertexIndex]!;
        const pos =
          p.center + std.unpack2x16float(p.axes.x) * c.x + std.unpack2x16float(p.axes.y) * c.y;
        return Corner({
          position: d.vec4f(pos, p.depth, 1),
          gauss: c * p.radius,
          color: d.vec4f(std.unpack2x16float(p.color.x), std.unpack2x16float(p.color.y)),
          world: p.world,
          core: p.core,
        });
      },
      pixelOf: (v) => {
        'use gpu';
        const r2 = std.dot(v.gauss, v.gauss);
        if (r2 > 8) std.discard();
        let s2 = r2;
        if (v.core > 0) {
          const s = std.max(0, std.sqrt(r2) - RADIUS_CAP * v.core) / (1 - v.core);
          s2 = s * s;
        }
        const alpha = v.color.w * std.max(0, std.exp(-0.5 * s2) - GAUSS_FLOOR) * GAUSS_INV_SPAN;
        if (alpha < ALPHA_CUTOFF) std.discard();
        return Seen({ world: v.world, color: d.vec4f(v.color.xyz * alpha, alpha) });
      },
    },
    root.pipe(into.inject()),
  );

  return {
    target: { projected, states, keys, order, work, seen, live } satisfies GroupTarget,
    sort,
    countPipe,
    warm: [sort, countPipe, renderPipe] as pipelines.Warmable[],
    draw(pass: TgpuRenderCommands) {
      pass.setPipeline(renderPipe);
      pass.drawIndirect(args, 0);
    },
    destroy() {
      sort.destroy();
      for (const buffer of [projected, keys, ownOrder, args, work, seen]) buffer?.destroy();
    },
  };
}

type Drawing = passes.Compound<d.Infer<typeof Seen>, d.Infer<typeof Corner>>;

/** Colour and depth drawing shared by single clouds and multi-cloud `group`. */
function buildGroup(
  root: TgpuRoot,
  members: readonly GroupMember[],
  depthSources: readonly Drawing[],
  label: string | undefined,
): Group {
  const starts: number[] = [];
  let [capacity, runs] = [0, 0];
  for (const m of members) {
    starts.push(runs);
    capacity += m.capacity;
    runs += Math.ceil(m.capacity / THREADS);
  }
  const bytes = (runs * (THREADS + 1) + members.length) * d.sizeOf(ProjectedSplat);
  checkStorageLimit(root, bytes, `projected buffer (${capacity})`);

  const colors = new Set<{
    readonly into: passes.Into;
    readonly color: ReturnType<typeof buildColor>;
    readonly projections: readonly GroupProjection[];
    readonly warm: pipelines.Warmable[];
  }>();
  const builts = new Set<passes.Built>();
  const track = (built: passes.Built, forget: () => void): passes.Built => {
    const tracked = {
      ...built,
      destroy() {
        forget();
        builts.delete(tracked);
        built.destroy?.();
      },
    };
    builts.add(tracked);
    return tracked;
  };

  const handle: Group = {
    capacity,
    drawing: {
      build(into) {
        if (into.depthOnly) {
          const depths = depthSources.map((src) => src.build(into));
          return track(
            {
              draw(pass: TgpuRenderCommands, layer: number) {
                for (const each of depths) each.draw(pass, layer);
              },
              async initAsync(compile = pipelines.compile) {
                await Promise.all(depths.map((each) => each.initAsync(compile)));
              },
              destroy() {
                for (const each of depths) each.destroy?.();
              },
            },
            () => {},
          );
        }
        const color = buildColor(root, into, runs, members, label);
        const projections = members.map((m, k) =>
          m.project(into, color.target, runs * THREADS + starts[k]!, k),
        );
        const warm = [
          ...projections.flatMap((p) => [...p.cull.map((step) => step.pipeline), p.pipeline]),
          ...color.warm,
        ];
        const entry = { into, color, projections, warm };
        colors.add(entry);
        return track(
          {
            draw: color.draw,
            initAsync: (compile = pipelines.compile) => compile(warm),
            destroy: color.destroy,
          },
          () => colors.delete(entry),
        );
      },
    },
    sort(pass: TgpuComputePass) {
      for (const { into, color, projections } of colors) {
        if (!into.enabled) continue;
        for (const projection of projections) {
          projection.place();
          for (const { pipeline, groups } of projection.cull) {
            pass.setPipeline(pipeline);
            pass.dispatchWorkgroups(groups);
          }
        }
        for (const [k, { pipeline, groups }] of projections.entries()) {
          pass.setPipeline(pipeline);
          if (groups) pass.dispatchWorkgroups(groups);
          else pass.dispatchWorkgroupsIndirect(color.target.work, 16 * k);
        }
        color.sort.sort(pass);
        pass.setPipeline(color.countPipe);
        pass.dispatchWorkgroups(1);
      }
    },
    async initAsync(compile = pipelines.compile) {
      await Promise.all([...builts].map((built) => built.initAsync(compile)));
    },
    destroy() {
      for (const built of builts) built.destroy?.();
    },
    [Symbol.dispose]() {
      handle.destroy();
    },
  };
  return handle;
}

/** What a cloud projects: static captures, GPU table rows or a streamed pool. */
interface Source {
  readonly capacity: number;
  /** Whether colours are display-encoded and decode to linear before shading. */
  readonly display: boolean;
  readonly readSplat: (index: number) => Splat;
  readonly evalSh: (index: number, dir: d.v3f) => d.v3f;
  readonly live: () => Live;
  /** Reads what `boundChunks` wrote: a chunk's centre, its radius as `sx` and largest scale as `sy`. */
  readonly bounds?: (chunk: number) => PackedSplat;
  /** A streamed pool's active-block table and the blocks in it. */
  readonly stream?: {
    readonly blocks: TgpuBuffer<d.WgslArray<typeof ActiveBlock>> & StorageFlag;
    readonly active: TgpuUniform<d.U32>;
    readonly count: () => number;
    readonly version: () => number;
  };
  /** Table rows: a live list's count and slots, or the rows alive and their CPU span. */
  readonly gpuCount?: () => number;
  readonly listIndex?: (i: number) => number;
  readonly gpuAlive?: (i: number) => boolean;
  readonly cpuSpan?: () => number;
  readonly destroy: () => void;
}

type Hooks = { readonly [K in Exclude<keyof Options, 'antialias'>]?: Options[K] | undefined } & {
  readonly antialias: boolean;
  readonly editChunk?: ((splat: Splat, chunk: Chunk) => Splat) | undefined;
};

function buildCloud(
  root: TgpuRoot,
  source: Source,
  hooks: Hooks,
  warmables: readonly pipelines.Warmable[] = [],
): Splats {
  const { capacity, readSplat, evalSh, stream: pool, listIndex, gpuCount, gpuAlive } = source;
  const { edit, editChunk, shade, untone, label, antialias } = hooks;
  // Comptime switches: a shader prunes the branches of hooks a cloud leaves out
  const isStream = pool !== undefined;
  const [hasEdit, hasEditChunk, hasShade] = [!!edit, !!editChunk, !!shade];
  const [hasList, hasGpuCount, hasGpuAlive] = [!!listIndex, !!gpuCount, !!gpuAlive];
  const decodeDisplay = source.display && untone !== null;
  const hasUntone = decodeDisplay && untone !== undefined;
  const filterPx2 = antialias ? 0.1 : 0.3;
  const settingsUni = root.createUniform(Settings, { ...defaults, ...hooks.settings });
  const blocksRead = pool?.blocks.as('readonly');
  // Splats a pass may read: whole blocks of a stream, else the rows the CPU knows are in use
  const active = () =>
    pool ? pool.count() * THREADS : Math.min(capacity, source.cpuSpan?.() ?? capacity);
  let destroyed = false;

  const live = hasEdit || hasEditChunk || hasShade || hasUntone || hasList || hasGpuAlive;
  const project: GroupMember['project'] = (into, target, firstRow, index) => {
    const culls = !!source.bounds && !hasEdit;
    const runs = Math.ceil(capacity / THREADS);
    const words = Math.ceil(runs / 32);
    const direct = runs <= DIRECT_RUNS;
    const viewInfo = root.createUniform(ViewInfo, {
      viewport: d.vec2f(1, 1),
      activeCount: isStream ? 0 : capacity,
      version: 0,
    });
    const projMut = target.projected.as('mutable');
    const keysMut = target.keys.as('mutable');
    const ownOrder = target.order !== target.keys;
    const orderMut = target.order.as('mutable');
    const reversed = into.reversed;
    let last = [-1, -1, -1, -1];

    const seenMut = target.seen.as('mutable');
    const workMut = target.work.as('mutable');
    const members = target.work.dataType.elementCount;
    // On the GPU, so it holds for any camera and for frames recorded but never submitted. A lane
    // compares one input, since each waits for memory
    const moves = (i: number) => {
      'use gpu';
      const cam = cameras.current.$;
      const m = cam.viewProjection;
      const cfg = settingsUni.$;
      const vi = viewInfo.$;
      const now = Inputs([
        m.columns[0],
        m.columns[1],
        m.columns[2],
        m.columns[3],
        d.vec4f(cam.position, d.f32(vi.version)),
        d.vec4f(cam.right, 1),
        d.vec4f(cam.up, 1),
        d.vec4f(cfg.position, cfg.size),
        cfg.rotation,
        d.vec4f(cfg.opacity, cfg.intensity, cfg.splatScale, 1),
        d.vec4f(vi.viewport, 0, 0),
      ]);
      const moved = !std.allEq(now[i]!, seenMut.$[index]![i]!);
      seenMut.$[index]![i] = d.vec4f(now[i]!);
      return moved;
    };

    /** Whether the kernel below would cull every splat of a chunk. Never true for one it keeps. */
    const hidden = (chunk: number) => {
      'use gpu';
      const b = source.bounds!(chunk);
      if (b.sx < 0) return true;
      const cfg = settingsUni.$;
      const local = d.vec3f(b.x, b.y, b.z) * cfg.size;
      const at = d.vec4f(rotateVec(std.normalize(cfg.rotation), local) + cfg.position, 1);
      const size = std.abs(cfg.size);
      const radius = b.sx * size * 1.001 + 1e-6;
      const rows = std.transpose(cameras.current.$.viewProjection);
      const w = rows.columns[3];
      const far = std.dot(w, at) + std.length(w.xyz) * radius;
      if (
        far <= 0 ||
        beyond(rows.columns[2], at, radius, d.f32(0)) ||
        beyond(w - rows.columns[2], at, radius, d.f32(0))
      )
        return true;

      // How far a splat's quad reaches past its centre at most, times its `clip.w`
      const reach = Math.SQRT2 * RADIUS_CAP;
      const scale = std.max(b.sy * size * std.abs(cfg.splatScale), 1e-6) * reach;
      const filter = d.vec2f(2 * reach * Math.sqrt(filterPx2)) / viewInfo.$.viewport;
      const bend = 1.3 * std.length(w.xyz);
      const x = rows.columns[0];
      const y = rows.columns[1];
      const growX = scale * (std.length(x.xyz) + bend) + filter.x * far;
      const growY = scale * (std.length(y.xyz) + bend) + filter.y * far;
      return (
        beyond(w - x, at, radius, growX) ||
        beyond(w + x, at, radius, growX) ||
        beyond(w - y, at, radius, growY) ||
        beyond(w + y, at, radius, growY)
      );
    };

    const mark = tgpu.computeFn({
      workgroupSize: [32],
      in: { gid: d.builtin.globalInvocationId, wid: d.builtin.workgroupId },
    })(({ gid, wid }) => {
      'use gpu';
      const run = gid.x;
      if (run * THREADS < viewInfo.$.activeCount) {
        if (!culls || cameras.bent() || !hidden(run)) {
          std.atomicOr(flags.$, d.u32(1) << (run & 31));
        }
      }
      std.workgroupBarrier();
      if ((run & 31) === 0) projMut.$[firstRow + wid.x]!.color.x = std.atomicLoad(flags.$);
    });
    // A lane counts the runs in its share of the words, then lists them after those of the lanes
    // before it. In order, so splats at the same depth always blend in the same one. The last lane
    // ends at the total, and adds up all the others, so a small cloud gets few
    const lanes = Math.min(THREADS, Math.max(words, Inputs.elementCount));
    const share = Math.ceil(words / lanes);
    const list = tgpu.computeFn({
      workgroupSize: [lanes],
      in: { lid: d.builtin.localInvocationId },
    })(({ lid }) => {
      'use gpu';
      if (!target.live && lid.x < Inputs.elementCount) {
        if (moves(lid.x)) std.atomicStore(flags.$, 1);
      }
      const first = lid.x * share;
      const end = std.min(first + share, words);
      let own = d.u32(0);
      for (let w = first; w < end; w++) own += std.countOneBits(projMut.$[firstRow + w]!.color.x);
      counts.$[lid.x] = own;
      std.workgroupBarrier();
      let start = d.u32(0);
      if (index > 0) start = workMut.$[index - 1]!.w;
      let at = d.u32(0);
      for (let lane = d.u32(0); lane < lid.x; lane++) at += counts.$[lane]!;
      for (let w = first; w < end; w++) {
        let word = projMut.$[firstRow + w]!.color.x;
        while (word !== 0) {
          const run = w * 32 + std.firstTrailingBit(word);
          projMut.$[firstRow + at]!.axes = d.vec2u(run, (start + at) * THREADS);
          word &= word - 1;
          at++;
        }
      }
      if (lid.x < lanes - 1) return;

      workMut.$[index]!.x = at;
      workMut.$[index]!.w = start + at;
      projMut.$[target.states + index]!.axes.x = at;
      // One member that moved projects them all again, since the sort replaced every key
      const moved = target.live || std.atomicLoad(flags.$) > 0 || cameras.bent();
      if (index > 0 && !moved) return;
      for (let k = 0; k < members; k++) {
        workMut.$[k]!.y = std.select(d.u32(0), 1, moved);
        projMut.$[target.states + k]!.axes.y = std.select(d.u32(0), 1, moved);
      }
    });

    const kernel = tgpu.computeFn({
      workgroupSize: [THREADS],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (direct) {
        const mine = projMut.$[target.states + index]!.axes;
        if (gid.x >>> 8 >= mine.x * mine.y) return;
      }
      const run = projMut.$[firstRow + (gid.x >>> 8)]!.axes;
      const idx = run.x * THREADS + (gid.x & 255);
      const slot = run.y + (gid.x & 255);
      // Every slot is rewritten so the sort never sees a stale key from an earlier frame
      keysMut.$[slot] = CULLED_KEY;
      if (ownOrder) orderMut.$[slot] = slot;
      const vi = viewInfo.$;
      if (idx >= vi.activeCount) return;

      let phys = idx;
      let level = d.u32(0);
      let shown = d.f32(1);
      if (isStream) {
        const blk = blocksRead!.$[idx >>> 8]!;
        if ((idx & 255) >= blk.count) return;
        phys = blk.first + (idx & 255);
        level = blk.level;
        shown = blk.shown;
      } else {
        if (hasGpuCount && idx >= gpuCount!()) return;
        if (hasList) phys = listIndex!(idx);
        if (hasGpuAlive && !gpuAlive!(phys)) return;
      }
      let s = readSplat(phys);
      if (isStream) {
        // An arriving or leaving level fades by transmittance, its plateau above 0.995 linearly
        if (shown < 0.999) {
          const t = std.smoothstep(0, 1, std.saturate(shown));
          const base = std.min(s.opacity, 0.995);
          s.opacity = 1 - std.pow(1 - base, t) + std.max(s.opacity - 0.995, 0) * t;
        }
        if (hasEditChunk) s = editChunk!(s, Chunk({ level, shown }));
      } else if (hasEdit) {
        s = edit!(s, phys);
      }

      const cfg = settingsUni.$;
      const baseAlpha = s.opacity * cfg.opacity;
      if (baseAlpha <= ALPHA_CUTOFF) return;

      const cq = std.normalize(cfg.rotation);
      const worldPos = rotateVec(cq, s.position * cfg.size) + cfg.position;
      const clip = cameras.toClip(worldPos);
      if (clip.w <= 1e-6 || clip.z < 0 || clip.z > clip.w) return;

      const cam = cameras.current.$;
      const rows = std.transpose(cam.viewProjection);
      const vp = vi.viewport;
      const wq = mulQuat(cq, std.normalize(s.rotation));
      const ws = std.max(s.scale * (cfg.size * cfg.splatScale), d.vec3f(1e-6));
      const half = vp * 0.5;
      const el = projectEllipse(rows, clip, half.x, half.y, wq, ws, filterPx2, antialias);

      const effAlpha = baseAlpha * el.aaComp;
      const peak = std.min(effAlpha, 1);
      if (peak <= ALPHA_CUTOFF) return;
      const core = plateauCore(effAlpha);
      const radius = profileRadius(peak, core, ALPHA_CUTOFF);

      const center = clip.xy / clip.w;
      const extent = (std.abs(el.major) * el.sig1 + std.abs(el.minor) * el.sig2) * radius;
      if (std.any(std.gt(std.abs(center) - extent * (d.vec2f(2) / vp), d.vec2f(1)))) return;

      const worldDir = std.normalize(cameras.towards(cam, worldPos) * -1);
      const localDir = rotateVec(cq * d.vec4f(-1, -1, -1, 1), worldDir);
      let rgb = std.max(s.color + evalSh(phys, localDir), d.vec3f(0));
      if (decodeDisplay) {
        rgb = srgbToLinear(std.saturate(rgb));
        if (hasUntone) rgb = untone!(rgb);
      }
      rgb = rgb * cfg.intensity;
      if (hasShade) {
        const lit = Splat({
          position: worldPos,
          opacity: effAlpha,
          scale: ws,
          rotation: wq,
          color: rgb,
        });
        const normal = normalOf(lit);
        const facing = std.select(normal * -1, normal, std.dot(normal, worldDir) <= 0);
        rgb = std.max(shade!(lit, shading.pointAt(worldPos, facing)), d.vec3f(0));
      }

      const toClip = d.vec2f(radius * 2) / vp;
      const cap = d.vec2f(AXIS_CAP);
      projMut.$[slot] = ProjectedSplat({
        center,
        depth: clip.z / clip.w,
        radius,
        axes: d.vec2u(
          std.pack2x16float(std.clamp(el.major * el.sig1 * toClip, cap * -1, cap)),
          std.pack2x16float(std.clamp(el.minor * el.sig2 * toClip, cap * -1, cap)),
        ),
        color: d.vec2u(std.pack2x16float(rgb.xy), std.pack2x16float(d.vec2f(rgb.z, peak))),
        world: worldPos,
        core,
      });
      // Back to front
      keysMut.$[slot] = d.u32(nearnessOf(rows, clip, reversed) * (CULLED_KEY - 1));
    });

    const filled = root.pipe(into.inject());
    const pipe = (name: string, compute: TgpuComputeFn) =>
      filled.createComputePipeline({ compute }).$name(`${label ?? 'splats'}-${name}`);
    return {
      cull: [
        { pipeline: pipe('mark', mark), groups: words },
        { pipeline: pipe('list', list), groups: 1 },
      ],
      pipeline: pipe('project', kernel),
      ...(direct && { groups: runs }),
      place() {
        const next = [into.region.width, into.region.height, active(), pool?.version() ?? 0];
        if (next.every((v, i) => v === last[i])) return;
        last = next;
        const [width, height, activeCount, version] = next as [number, number, number, number];
        viewInfo.write({ viewport: d.vec2f(width, height), activeCount, version });
      },
    };
  };

  const DepthCorner = d.struct({ position: d.vec4f, gauss: d.vec2f });
  const depth: Drawing = {
    build(into) {
      const pipe = into.pipeline(
        {
          ...(label && { label: `${label}-depth` }),
          Vertex: DepthCorner,
          primitive: { topology: 'triangle-strip' },
          at: (vertexIndex: number, instanceIndex: number) => {
            'use gpu';
            const hidden = DepthCorner({ position: d.vec4f(0, 0, 2, 1), gauss: d.vec2f(0) });
            let phys = instanceIndex;
            let level = d.u32(0);
            let shown = d.f32(1);
            if (isStream) {
              const blk = blocksRead!.$[instanceIndex >>> 8]!;
              if ((instanceIndex & 255) >= blk.count) return hidden;
              phys = blk.first + (instanceIndex & 255);
              level = blk.level;
              shown = blk.shown;
            } else {
              if (hasGpuCount && instanceIndex >= gpuCount!()) return hidden;
              if (hasList) phys = listIndex!(instanceIndex);
              if (hasGpuAlive && !gpuAlive!(phys)) return hidden;
            }
            let s = readSplat(phys);
            if (isStream) {
              s.opacity = s.opacity * shown;
              if (hasEditChunk) s = editChunk!(s, Chunk({ level, shown }));
            } else if (hasEdit) {
              s = edit!(s, phys);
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

            const wq = mulQuat(cq, std.normalize(s.rotation));
            const ws = std.max(s.scale * (cfg.size * cfg.splatScale), d.vec3f(1e-6));
            const el = projectEllipse(
              std.transpose(cameras.current.$.viewProjection),
              clip,
              d.f32(1),
              d.f32(1),
              wq,
              ws,
              d.f32(0),
              false,
            );
            const cut = profileRadius(peak, plateauCore(effAlpha), solid);
            const c = QUAD.$[vertexIndex]!;
            const pos =
              clip.xy / clip.w +
              el.major * (el.sig1 * cut * c.x) +
              el.minor * (el.sig2 * cut * c.y);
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
          const count = active();
          if (count <= 0) return;
          pass.setPipeline(pipe);
          pass.draw(4, count);
        },
        initAsync: (compile = pipelines.compile) => compile([pipe]),
      };
    },
  };

  const member: GroupMember = {
    capacity,
    live,
    project,
  };
  const shared = buildGroup(root, [member], [depth], label);

  const readPublic = (index: number) => {
    'use gpu';
    if (isStream) {
      if (index >>> 8 >= pool!.active.$) return emptySplat();
      const blk = blocksRead!.$[index >>> 8]!;
      if ((index & 255) >= blk.count) return emptySplat();
      return readSplat(blk.first + (index & 255));
    }
    return readSplat(index);
  };
  const handle: Splats = {
    capacity,
    settings: settingsUni,
    drawing: shared.drawing,
    sort: shared.sort,
    gpu: {
      splat: (index: number) => {
        'use gpu';
        return readPublic(index);
      },
      position: (index: number) => {
        'use gpu';
        const cfg = settingsUni.$;
        return (
          rotateVec(std.normalize(cfg.rotation), readPublic(index).position * cfg.size) +
          cfg.position
        );
      },
      radius: (index: number) => {
        'use gpu';
        const s = readPublic(index).scale;
        const cfg = settingsUni.$;
        return std.max(s.x, std.max(s.y, s.z)) * cfg.size * cfg.splatScale;
      },
    },
    live: source.live,
    async initAsync(compile = pipelines.compile) {
      await Promise.all([shared.initAsync(compile), compile([...warmables])]);
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      shared.destroy();
      source.destroy();
    },
    [Symbol.dispose]() {
      handle.destroy();
    },
    [GROUP_MEMBER]: member,
  };
  return handle;
}

/**
 * Allocates GPU storage for `source` (`data`, `read` or `readSog`). Pass `source` to `close` and
 * drop it afterwards.
 * @param source splat data from `data`, `read` or `readSog`
 * @returns a `Splats` handle whose `drawing` composes into Kit render passes
 */
export function create(root: TgpuRoot, source: Data, options: Options = {}): Splats {
  const { count, degree, source: internal } = source;
  const shWords = SH_WORDS[degree];
  checkStorageLimit(
    root,
    (count + Math.ceil(count / THREADS)) * d.sizeOf(PackedSplat),
    `splat buffer (${count} splats)`,
  );
  checkStorageLimit(root, count * shWords * 4, `SH buffer (${count} splats, degree ${degree})`);
  checkStorageLimit(root, count * d.sizeOf(ProjectedSplat), `projected buffer (${count} splats)`);

  const chunks = Math.ceil(count / THREADS);
  const enc = root.createCommandEncoder();
  let release: (() => void) | undefined;
  let splatsBuf: TgpuBuffer<d.WgslArray<typeof PackedSplat>> & StorageFlag;
  let shBuf: (TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag) | undefined;
  if (internal.kind === 'sog') {
    const { meta, pictures, sourceBands } = internal;
    const decoded = decodeStaticSog(root, enc, meta, pictures, count, sourceBands, degree, chunks);
    ({ splats: splatsBuf, sh: shBuf, release } = decoded);
  } else {
    const write = (buffer: typeof splatsBuf | NonNullable<typeof shBuf>, words: Uint32Array) =>
      root.device.queue.writeBuffer(root.unwrap(buffer), 0, words as Uint32Array<ArrayBuffer>);
    splatsBuf = root.createBuffer(d.arrayOf(PackedSplat, count + chunks)).$usage('storage');
    write(splatsBuf, internal.splats);
    if (internal.sh && shWords > 0) {
      shBuf = root.createBuffer(d.arrayOf(d.u32, count * shWords)).$usage('storage');
      write(shBuf, internal.sh);
    }
  }

  boundChunks(root, enc, splatsBuf, count);
  enc.submit();
  release?.();

  const splatsRead = splatsBuf.as('readonly');
  return buildCloud(
    root,
    {
      capacity: count,
      bounds: (chunk: number) => {
        'use gpu';
        return PackedSplat(splatsRead.$[count + chunk]!);
      },
      display: internal.kind === 'sog' || internal.display,
      readSplat: (index: number) => {
        'use gpu';
        return unpackSplat(splatsRead.$[index]!);
      },
      evalSh: makeShEvaluator(shBuf, degree),
      live: () => ({ capacity: count, alive: alwaysAlive }),
      destroy() {
        splatsBuf.destroy();
        shBuf?.destroy();
      },
    },
    { ...options, antialias: options.antialias ?? internal.antialiased },
  );
}

/**
 * Borrows a GPU `table.Rows` collection and draws each row as a 3D Gaussian via `splat(row, index)`.
 * @param rows GPU table rows to borrow without freeing
 * @returns a `Splats` handle over `rows`
 */
export function from<T extends AnyTableDef>(
  root: TgpuRoot,
  rows: Rows<T>,
  options: FromOptions<RowOf<T>>,
): Splats {
  const { list, splat } = options;
  const live = rows.live();
  return buildCloud(
    root,
    {
      capacity: list ? list.capacity : rows.capacity,
      display: false,
      readSplat: (index: number) => {
        'use gpu';
        return splat(rows.gpu.row(index), index);
      },
      evalSh: makeShEvaluator(undefined, 0),
      live: () => live,
      ...(list
        ? { gpuCount: list.count, listIndex: list.slot }
        : {
            ...(live.span && { cpuSpan: live.span }),
            ...(live.alive && { gpuAlive: live.alive }),
          }),
      destroy() {},
    },
    {
      shade: options.shade,
      settings: options.settings,
      label: options.label,
      untone: null,
      antialias: true,
    },
  );
}

/**
 * Streams a PlayCanvas multi-LOD (`lod-meta.json`) scene into a fixed-capacity paged GPU pool.
 * Call `update(frame)` before `sort(pass)` each frame to cull, pick LODs and decode arrived units.
 * @param lod manifest and loader from `readLod`
 * @returns a `Streamed` handle with `update(frame)` and `setBudget(count)`
 */
export function stream(root: TgpuRoot, lod: Lod, options: StreamOptions): Streamed {
  let settings = new Float32Array(12);
  const state = createStreamState(
    root,
    lod,
    options.camera,
    options.capacity,
    () => ({
      position: [settings[0]!, settings[1]!, settings[2]!],
      size: settings[3]!,
      rotation: [settings[4]!, settings[5]!, settings[6]!, settings[7]!],
      splatScale: settings[11]!,
    }),
    options.label,
    options.onError,
  );
  const splatsRead = state.splatsBuf.as('readonly');
  const blocksRead = state.blocksBuf.as('readonly');
  const { activeBlocksUni } = state;
  const alive = (index: number) => {
    'use gpu';
    if (index >>> 8 >= activeBlocksUni.$) return false;
    return (index & 255) < blocksRead.$[index >>> 8]!.count;
  };

  const { edit, ...rest } = options;
  const base = buildCloud(
    root,
    {
      capacity: state.capacity,
      display: true,
      readSplat: (index: number) => {
        'use gpu';
        return unpackSplat(splatsRead.$[index]!);
      },
      evalSh: makeShEvaluator(state.shBuf, state.degree),
      live: () => ({ capacity: state.capacity, alive }),
      stream: {
        blocks: state.blocksBuf,
        active: activeBlocksUni,
        count: () => state.activeBlocks,
        version: () => state.version,
      },
      destroy: state.destroy,
    },
    {
      ...rest,
      ...(edit && { editChunk: edit }),
      antialias: options.antialias ?? state.antialiased,
    },
    [state.decodePipe],
  );

  // The uniform's CPU copy keeps LOD selection in step with `settings.patch`; the initial values
  // went straight to the GPU, so they are copied in once
  settings = new Float32Array(base.settings.buffer.arrayBuffer, 0, 12);
  const initial = { ...defaults, ...options.settings };
  settings.set(initial.position);
  settings[3] = initial.size;
  settings.set(initial.rotation, 4);
  settings[11] = initial.splatScale;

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
  };
}

/**
 * Sorts several clouds (`create`, `from` or `stream`) together so overlapping splats blend in order.
 * Destroy the group before its members.
 * @param members clouds to project and sort into one draw call
 * @returns a `Group` handle with unified `sort(pass)` and `drawing`
 */
export function group(
  root: TgpuRoot,
  members: readonly Splats[],
  options: { readonly label?: string } = {},
): Group {
  if (members.length < 1) throw new RangeError('splats.group: expected at least one member.');
  return buildGroup(
    root,
    members.map((m) => m[GROUP_MEMBER]),
    members.map((m) => m.drawing),
    options.label,
  );
}

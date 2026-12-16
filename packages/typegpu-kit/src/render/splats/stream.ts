import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBindGroup,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuComputePipeline,
  type TgpuRoot,
} from 'typegpu';
import * as cameras from '../../cameras.ts';
import * as frames from '../../frames.ts';
import type { Frame } from '../../frames.ts';
import * as images from '../../images.ts';
import { decodeUtf8, loadSogUnit, unzip, validateSog } from './readers.ts';
import {
  LOD,
  PackedSplat,
  ProjectedSplat,
  SH_COEFFS,
  SH_FLIP_YZ,
  SH_WORDS,
  type Degree,
  type InternalLod,
  type Lod,
  type SogMeta,
  type SogPictures,
} from './types.ts';

export const THREADS = 256;
export const PAGE_SHIFT = 12;
export const PAGE_SIZE = 1 << PAGE_SHIFT; // 4,096 splats per physical page
const PAGE_MASK = PAGE_SIZE - 1;
const SH_C0 = 0.28209479177387814;
const MAX_CONCURRENT_FETCHES = 4;
const ARRIVAL_SECONDS = 0.32;

const SH_BAND_COEFFS = [0, 3, 8, 15, 24] as const;

const SH_FLIP_CONST = /* @__PURE__ */ tgpu.const(d.arrayOf(d.f32, 15), [...SH_FLIP_YZ]);

/**
 * Per-workgroup block descriptor for streamed multi-LOD projection and depth passes.
 * Each 256-thread workgroup reads one `ActiveBlock` — zero binary search, zero compaction.
 */
export const ActiveBlock = /* @__PURE__ */ d.struct({
  first: d.u32,
  count: d.u32,
  level: d.u32,
  shown: d.f32,
});

const SogDecodeParams = /* @__PURE__ */ d.struct({
  mins: d.vec3f,
  version: d.u32,
  maxs: d.vec3f,
  outputCount: d.u32,
  sourceCount: d.u32,
  sourceStride: d.u32,
  keepCoeffs: d.u32,
  shWords: d.u32,
  paletteCount: d.u32,
  planeWidth: d.u32,
  pad1: d.u32,
  pad2: d.u32,
  /** `x = exp(scales.codebook[i])`, `y = sh0.codebook[i]`, `z = shN.codebook[i]`. */
  codebooks: d.arrayOf(d.vec4f, 256),
});

const sogDecodeLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  params: { uniform: SogDecodeParams },
  meansL: { texture: d.texture2d(d.f32) },
  meansU: { texture: d.texture2d(d.f32) },
  quats: { texture: d.texture2d(d.f32) },
  scales: { texture: d.texture2d(d.f32) },
  sh0: { texture: d.texture2d(d.f32) },
  labels: { texture: d.texture2d(d.f32) },
  centroids: { texture: d.texture2d(d.f32) },
  pages: { storage: d.arrayOf(d.u32), access: 'readonly' },
  splats: { storage: d.arrayOf(PackedSplat), access: 'mutable' },
  sh: { storage: d.arrayOf(d.u32), access: 'mutable' },
});

const byteOf = (unorm: number) => {
  'use gpu';
  return d.u32(unorm * 255 + 0.5);
};

const sogQuatV2 = (packed: d.v4f) => {
  'use gpu';
  const abc = (packed.xyz - 0.5) * Math.SQRT2;
  const largest = std.sqrt(std.max(0, 1 - std.dot(abc, abc)));
  const mode = byteOf(packed.w) - 252;
  if (mode === 0) return d.vec4f(abc, largest);
  if (mode === 1) return d.vec4f(largest, abc.y, abc.z, abc.x);
  if (mode === 2) return d.vec4f(abc.y, largest, abc.z, abc.x);
  return d.vec4f(abc.y, abc.z, largest, abc.x);
};

const sogQuatV3 = (packed: d.v4f) => {
  'use gpu';
  const b = std.floor(packed.xyz * 255 + 0.5);
  const p = (b - 128) / 127;
  const r = std.length(p);
  const halfPi = 1.5707963267948966;
  const t = halfPi * r;
  const k = std.select(halfPi, std.sin(t) / r, r > 1e-6);
  return d.vec4f(p * k, std.cos(t));
};

const quantByte = (value: number) => {
  'use gpu';
  return d.u32(std.clamp(std.floor(value * 128 + 128.5), 0, 255));
};

/**
 * Single-dispatch SOG v2 & v3 GPU decoder writing directly into physical 4,096-splat pages of
 * `PackedSplat` (40 B) and word-aligned inline quantized `u8` SH (`0 / 3 / 6 / 12` u32s/splat).
 * Flips Y and Z (`180°` about X) and bakes the matching SH signs so projection needs no flip.
 */
const decodeSogKernel = /* @__PURE__ */ tgpu.computeFn({
  workgroupSize: [THREADS],
  in: { gid: d.builtin.globalInvocationId },
})(({ gid }) => {
  'use gpu';
  const i = gid.x;
  const p = sogDecodeLayout.$.params;
  if (i >= p.outputCount) return;

  let index = i;
  if (p.sourceCount !== p.outputCount) {
    index = std.min(
      d.u32((d.f32(i) * d.f32(p.sourceCount)) / d.f32(p.outputCount)),
      p.sourceCount - 1,
    );
  }

  const width = p.planeWidth;
  const texel = d.vec2u(index % width, std.intdiv(index, width));
  const low = std.textureLoad(sogDecodeLayout.$.meansL, texel, 0).xyz;
  const high = std.textureLoad(sogDecodeLayout.$.meansU, texel, 0).xyz;
  const logPos = std.mix(p.mins, p.maxs, (low + high * 256) / 257);
  const rawPos = std.sign(logPos) * (std.exp(std.abs(logPos)) - 1);
  const pos = d.vec3f(rawPos.x, -rawPos.y, -rawPos.z);

  const qRaw = std.textureLoad(sogDecodeLayout.$.quats, texel, 0);
  const q0 = std.select(sogQuatV2(qRaw), sogQuatV3(qRaw), p.version === 3);
  const q = std.normalize(d.vec4f(q0.w, -q0.z, q0.y, -q0.x));

  const sc = std.textureLoad(sogDecodeLayout.$.scales, texel, 0).xyz;
  const sx = p.codebooks[byteOf(sc.x)]!.x;
  const sy = p.codebooks[byteOf(sc.y)]!.x;
  const sz = p.codebooks[byteOf(sc.z)]!.x;

  const sh0 = std.textureLoad(sogDecodeLayout.$.sh0, texel, 0);
  const color = d.vec3f(
    0.5 + SH_C0 * p.codebooks[byteOf(sh0.x)]!.y,
    0.5 + SH_C0 * p.codebooks[byteOf(sh0.y)]!.y,
    0.5 + SH_C0 * p.codebooks[byteOf(sh0.z)]!.y,
  );
  let opacity = sh0.w;
  if (p.version === 3) {
    const s = d.f32(byteOf(sh0.w)) / 204;
    opacity = s * s;
  }

  const page = sogDecodeLayout.$.pages[i >>> PAGE_SHIFT]!;
  const phys = (page << PAGE_SHIFT) | (i & PAGE_MASK);

  sogDecodeLayout.$.splats[phys] = PackedSplat({
    x: pos.x,
    y: pos.y,
    z: pos.z,
    sx,
    sy,
    sz,
    rotXY: std.pack2x16snorm(q.xy),
    rotZW: std.pack2x16snorm(q.zw),
    colorRG: std.pack2x16float(color.xy),
    colorBA: std.pack2x16float(d.vec2f(color.z, opacity)),
  });

  if (p.shWords > 0) {
    const shOutBase = phys * p.shWords;
    if (p.keepCoeffs === 0 || p.paletteCount === 0) {
      for (let w = d.u32(0); w < p.shWords; w++) {
        sogDecodeLayout.$.sh[shOutBase + w] = d.u32(0x80808080);
      }
      return;
    }
    const lab = std.textureLoad(sogDecodeLayout.$.labels, texel, 0);
    const lb = d.vec3u(byteOf(lab.x), byteOf(lab.y), byteOf(lab.z));
    const label = lb.x | (lb.y << 8) | std.select(d.u32(0), lb.z << 16, p.version === 3);
    if (label >= p.paletteCount) {
      for (let w = d.u32(0); w < p.shWords; w++) {
        sogDecodeLayout.$.sh[shOutBase + w] = d.u32(0x80808080);
      }
      return;
    }
    const cy = label >>> 6;
    const cxBase = (label & 63) * p.sourceStride;
    // Pack keepCoeffs * 3 RGB bytes into shWords u32s (12, 24 or 48 bytes; unused tail = 128)
    let word = d.u32(0);
    let byteSlot = d.u32(0);
    let wordIdx = d.u32(0);
    for (let k = d.u32(0); k < p.keepCoeffs; k++) {
      const cTex = std.textureLoad(sogDecodeLayout.$.centroids, d.vec2u(cxBase + k, cy), 0).xyz;
      const sign = SH_FLIP_CONST.$[k]!;
      const r = quantByte(p.codebooks[byteOf(cTex.x)]!.z * sign);
      const g = quantByte(p.codebooks[byteOf(cTex.y)]!.z * sign);
      const b = quantByte(p.codebooks[byteOf(cTex.z)]!.z * sign);

      word = word | (r << (byteSlot * 8));
      byteSlot += 1;
      if (byteSlot === 4) {
        sogDecodeLayout.$.sh[shOutBase + wordIdx] = word;
        word = d.u32(0);
        byteSlot = d.u32(0);
        wordIdx += 1;
      }
      word = word | (g << (byteSlot * 8));
      byteSlot += 1;
      if (byteSlot === 4) {
        sogDecodeLayout.$.sh[shOutBase + wordIdx] = word;
        word = d.u32(0);
        byteSlot = d.u32(0);
        wordIdx += 1;
      }
      word = word | (b << (byteSlot * 8));
      byteSlot += 1;
      if (byteSlot === 4) {
        sogDecodeLayout.$.sh[shOutBase + wordIdx] = word;
        word = d.u32(0);
        byteSlot = d.u32(0);
        wordIdx += 1;
      }
    }
    if (byteSlot > 0) {
      while (byteSlot < 4) {
        word = word | (d.u32(128) << (byteSlot * 8));
        byteSlot += 1;
      }
      sogDecodeLayout.$.sh[shOutBase + wordIdx] = word;
      wordIdx += 1;
    }
    while (wordIdx < p.shWords) {
      sogDecodeLayout.$.sh[shOutBase + wordIdx] = d.u32(0x80808080);
      wordIdx += 1;
    }
  }
});

function buildCodebooks(meta: SogMeta) {
  const sc = meta.scales.codebook;
  const c0 = meta.sh0.codebook;
  const cn = meta.shN?.codebook;
  return Array.from({ length: 256 }, (_, i) =>
    d.vec4f(Math.exp(sc[i] ?? -10), c0[i] ?? 0, cn?.[i] ?? 0, 0),
  );
}

function createPlaneTexture(root: TgpuRoot, width: number, height: number) {
  return root['~unstable']
    .createTexture({
      size: [width, height],
      format: 'rgba8unorm',
    })
    .$usage('sampled', 'render');
}

function uploadPicture(
  root: TgpuRoot,
  texture: ReturnType<typeof createPlaneTexture>,
  picture: images.Picture,
) {
  if ('pixels' in picture) {
    root.device.queue.writeTexture(
      { texture: root.unwrap(texture) },
      picture.pixels as Uint8Array<ArrayBuffer>,
      { bytesPerRow: picture.width * 4, rowsPerImage: picture.height },
      [picture.width, picture.height],
    );
  } else {
    root.device.queue.copyExternalImageToTexture(
      { source: picture },
      { texture: root.unwrap(texture) },
      [picture.width, picture.height],
    );
  }
}

function closePicture(picture: images.Picture | undefined) {
  if (picture && 'close' in picture && typeof picture.close === 'function') {
    picture.close();
  }
}

function closePictures(pictures: SogPictures) {
  closePicture(pictures.meansL);
  closePicture(pictures.meansU);
  closePicture(pictures.quats);
  closePicture(pictures.scales);
  closePicture(pictures.sh0);
  closePicture(pictures.shN?.labels);
  closePicture(pictures.shN?.centroids);
}

/**
 * Decodes a static SOG v2 or v3 capture into contiguous `PackedSplat` + optional inline `u32` SH
 * storage buffers in one setup submit, then immediately frees its staging textures and pipeline.
 */
export function decodeStaticSog(
  root: TgpuRoot,
  enc: TgpuCommandEncoder,
  meta: SogMeta,
  pictures: SogPictures,
  outputCount: number,
  sourceBands: 0 | 1 | 2 | 3 | 4,
  degree: Degree,
): {
  splats: TgpuBuffer<d.WgslArray<typeof PackedSplat>> & StorageFlag;
  sh?: TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag;
  release: () => void;
} {
  const shWords = SH_WORDS[degree];
  const keepCoeffs = SH_COEFFS[degree];
  const splats = root.createBuffer(d.arrayOf(PackedSplat, outputCount)).$usage('storage');
  const sh =
    shWords > 0
      ? root.createBuffer(d.arrayOf(d.u32, outputCount * shWords)).$usage('storage')
      : undefined;
  const dummySh = sh ?? root.createBuffer(d.arrayOf(d.u32, 1)).$usage('storage');

  const pageCount = Math.ceil(outputCount / PAGE_SIZE);
  const pages = root
    .createBuffer(
      d.arrayOf(d.u32, pageCount),
      Array.from({ length: pageCount }, (_, i) => i),
    )
    .$usage('storage');

  const params = root.createUniform(SogDecodeParams, {
    mins: d.vec3f(meta.means.mins[0]!, meta.means.mins[1]!, meta.means.mins[2]!),
    version: meta.version,
    maxs: d.vec3f(meta.means.maxs[0]!, meta.means.maxs[1]!, meta.means.maxs[2]!),
    outputCount,
    sourceCount: meta.count,
    sourceStride: SH_BAND_COEFFS[sourceBands],
    keepCoeffs,
    shWords,
    paletteCount: meta.shN?.count ?? 0,
    planeWidth: pictures.meansL.width,
    pad1: 0,
    pad2: 0,
    codebooks: buildCodebooks(meta),
  });

  const makePlane = (pic: images.Picture) => {
    const tex = createPlaneTexture(root, pic.width, pic.height);
    uploadPicture(root, tex, pic);
    return tex;
  };
  const meansL = makePlane(pictures.meansL);
  const meansU = makePlane(pictures.meansU);
  const quats = makePlane(pictures.quats);
  const scales = makePlane(pictures.scales);
  const sh0 = makePlane(pictures.sh0);
  const labels = degree > 0 && pictures.shN ? makePlane(pictures.shN.labels) : meansL;
  const centroids = degree > 0 && pictures.shN ? makePlane(pictures.shN.centroids) : meansL;

  const pipe = root.createComputePipeline({ compute: decodeSogKernel }).$name('splats-sog-decode');
  const bg = root.createBindGroup(sogDecodeLayout, {
    params,
    meansL,
    meansU,
    quats,
    scales,
    sh0,
    labels,
    centroids,
    pages,
    splats,
    sh: dummySh,
  });

  const pass = enc.beginComputePass({ label: 'splats-sog-decode' });
  pass.setPipeline(pipe);
  pass.setBindGroup(sogDecodeLayout, bg);
  pass.dispatchWorkgroups(Math.ceil(outputCount / THREADS));
  pass.end();

  const release = () => {
    meansL.destroy();
    meansU.destroy();
    quats.destroy();
    scales.destroy();
    sh0.destroy();
    if (labels !== meansL) labels.destroy();
    if (centroids !== meansL) centroids.destroy();
    pages.destroy();
    params.buffer.destroy();
    if (!sh) dummySh.destroy();
  };

  return sh ? { splats, sh, release } : { splats, release };
}

interface ResidentFile {
  readonly fileIndex: number;
  readonly count: number;
  readonly pages: number[];
  lastUsed: number;
}

interface ReadyUnit {
  readonly fileIndex: number;
  readonly meta: SogMeta;
  readonly pictures: SogPictures;
  readonly sourceBands: 0 | 1 | 2 | 3 | 4;
}

interface Plane {
  nx: number;
  ny: number;
  nz: number;
  d: number;
}

/** Extracts 5 inward world-space frustum planes (L, R, B, T, near) + eye from `CpuView`. */
function extractFrustum(eye: cameras.CpuView, outEye: number[], planes: Plane[]): boolean {
  const c: cameras.CpuRay = { origin: [0, 0, 0], direction: [0, 0, -1] };
  const tl: cameras.CpuRay = { origin: [0, 0, 0], direction: [0, 0, -1] };
  const tr: cameras.CpuRay = { origin: [0, 0, 0], direction: [0, 0, -1] };
  const bl: cameras.CpuRay = { origin: [0, 0, 0], direction: [0, 0, -1] };
  const br: cameras.CpuRay = { origin: [0, 0, 0], direction: [0, 0, -1] };
  eye.ray(0, 0, c);
  eye.ray(-1, 1, tl);
  eye.ray(1, 1, tr);
  eye.ray(-1, -1, bl);
  eye.ray(1, -1, br);

  const cd = c.direction;
  if (!Number.isFinite(cd[0]!) || Math.hypot(cd[0]!, cd[1]!, cd[2]!) < 1e-4) return false;

  outEye[0] = c.origin[0]!;
  outEye[1] = c.origin[1]!;
  outEye[2] = c.origin[2]!;

  const makePlane = (
    p: Plane,
    ox: number,
    oy: number,
    oz: number,
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    testX: number,
    testY: number,
    testZ: number,
  ) => {
    let nx = ay * bz - az * by;
    let ny = az * bx - ax * bz;
    let nz = ax * by - ay * bx;
    const len = Math.hypot(nx, ny, nz);
    if (len < 1e-8) {
      p.nx = 0;
      p.ny = 0;
      p.nz = 0;
      p.d = 1;
      return;
    }
    nx /= len;
    ny /= len;
    nz /= len;
    let dVal = -(nx * ox + ny * oy + nz * oz);
    if (nx * testX + ny * testY + nz * testZ + dVal < 0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
      dVal = -dVal;
    }
    p.nx = nx;
    p.ny = ny;
    p.nz = nz;
    p.d = dVal;
  };

  const ortho =
    Math.hypot(
      tl.origin[0]! - br.origin[0]!,
      tl.origin[1]! - br.origin[1]!,
      tl.origin[2]! - br.origin[2]!,
    ) > 1e-3;
  const tx = c.origin[0]! + cd[0]!;
  const ty = c.origin[1]! + cd[1]!;
  const tz = c.origin[2]! + cd[2]!;

  if (ortho) {
    const edge = (a: cameras.CpuRay, b: cameras.CpuRay, p: Plane) =>
      makePlane(
        p,
        a.origin[0]!,
        a.origin[1]!,
        a.origin[2]!,
        b.origin[0]! - a.origin[0]!,
        b.origin[1]! - a.origin[1]!,
        b.origin[2]! - a.origin[2]!,
        a.direction[0]!,
        a.direction[1]!,
        a.direction[2]!,
        tx,
        ty,
        tz,
      );
    edge(bl, tl, planes[0]!);
    edge(tr, br, planes[1]!);
    edge(br, bl, planes[2]!);
    edge(tl, tr, planes[3]!);
  } else {
    const side = (a: cameras.CpuRay, b: cameras.CpuRay, p: Plane) =>
      makePlane(
        p,
        c.origin[0]!,
        c.origin[1]!,
        c.origin[2]!,
        a.direction[0]!,
        a.direction[1]!,
        a.direction[2]!,
        b.direction[0]!,
        b.direction[1]!,
        b.direction[2]!,
        tx,
        ty,
        tz,
      );
    side(bl, tl, planes[0]!);
    side(tr, br, planes[1]!);
    side(br, bl, planes[2]!);
    side(tl, tr, planes[3]!);
  }
  // Near/forward half-space
  const near = planes[4]!;
  near.nx = cd[0]!;
  near.ny = cd[1]!;
  near.nz = cd[2]!;
  near.d = -(cd[0]! * c.origin[0]! + cd[1]! * c.origin[1]! + cd[2]! * c.origin[2]!);
  return true;
}

function rotatePoint(
  q: readonly [number, number, number, number],
  x: number,
  y: number,
  z: number,
): [number, number, number] {
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * z - qz * y);
  const ty = 2 * (qz * x - qx * z);
  const tz = 2 * (qx * y - qy * x);
  return [
    x + qw * tx + (qy * tz - qz * ty),
    y + qw * ty + (qz * tx - qx * tz),
    z + qw * tz + (qx * ty - qy * tx),
  ];
}

function distToBox(
  px: number,
  py: number,
  pz: number,
  min: readonly [number, number, number],
  max: readonly [number, number, number],
) {
  const dx = Math.max(min[0] - px, 0, px - max[0]);
  const dy = Math.max(min[1] - py, 0, py - max[1]);
  const dz = Math.max(min[2] - pz, 0, pz - max[2]);
  return Math.hypot(dx, dy, dz);
}

/**
 * Creates the paged GPU pool, active-block buffer, async loader, reusable staging decoder and
 * `update(frame)` loop backing `splats.stream`.
 */
export function createStreamState(
  root: TgpuRoot,
  lod: Lod,
  eye: cameras.CpuView,
  requestedCapacity: number,
  readSettings: () => {
    position: readonly [number, number, number];
    size: number;
    rotation: readonly [number, number, number, number];
    splatScale: number;
  },
  label?: string,
  onError?: (error: unknown, file: string) => void,
) {
  const info: InternalLod = lod[LOD];
  const degree: Degree = info.degree;
  const shWords = SH_WORDS[degree];
  if (!Number.isFinite(requestedCapacity) || requestedCapacity < 1) {
    throw new RangeError(
      `splats.stream: capacity must be a positive number, got ${requestedCapacity}.`,
    );
  }
  const budgetCap = Math.max(1, Math.floor(requestedCapacity));
  let activeBudget = budgetCap;

  const coarsestSet = new Set(info.coarsestFiles);
  /** Minimum splats & pool pages each file fills, from the leaves that end last in it. */
  const fileMinCount = new Uint32Array(info.meta.filenames.length);
  const filePages = new Uint32Array(info.meta.filenames.length);
  let maxFilePages = 0;
  let maxRefinePages = 0;
  for (const leaf of info.leaves) {
    for (const ref of leaf.lods) {
      if (!ref) continue;
      const end = ref.offset + ref.count;
      if (end > fileMinCount[ref.file]!) fileMinCount[ref.file] = end;
      const pages = Math.ceil(end / PAGE_SIZE);
      if (pages > filePages[ref.file]!) filePages[ref.file] = pages;
      if (pages > maxFilePages) maxFilePages = pages;
      if (!coarsestSet.has(ref.file) && pages > maxRefinePages) maxRefinePages = pages;
    }
  }
  const coarsestPages = info.coarsestFiles.reduce((sum, file) => sum + filePages[file]!, 0);

  // Ensure resident pool holds every individually rounded coarsest baseline file plus room for
  // concurrent refinements and decode headroom, preflighted against device storage limits.
  const coarsestCount = info.leaves.reduce((s, l) => s + (l.lods[l.coarsest]?.count ?? 0), 0);
  const maxBlocks =
    Math.ceil((budgetCap * 1.25 + coarsestCount) / THREADS) + info.leaves.length * 4 + 4;
  const capacity = maxBlocks * THREADS;
  const limit = Math.min(
    root.device.limits.maxStorageBufferBindingSize,
    root.device.limits.maxBufferSize,
  );
  const projectedBytes = capacity * d.sizeOf(ProjectedSplat);
  if (projectedBytes > limit) {
    throw new RangeError(
      `splats.stream: projected buffer for ${capacity} slots (${projectedBytes} B) exceeds device storage limit (${limit} B). Lower capacity.`,
    );
  }
  const bytesPerSplat = Math.max(40, shWords * 4);
  const maxPoolPages = Math.floor(limit / (bytesPerSplat * PAGE_SIZE));

  const minPages = Math.max(
    coarsestPages + maxRefinePages,
    info.coarsestFiles.length + Math.min(info.meta.filenames.length, 4) + 2,
    Math.ceil(Math.max(Math.ceil(budgetCap * 1.5), coarsestCount + budgetCap) / PAGE_SIZE),
  );
  if (minPages > maxPoolPages) {
    throw new RangeError(
      `splats.stream: resident pool of ${minPages * PAGE_SIZE} splats exceeds device storage limit (${limit} B). Lower capacity or degree.`,
    );
  }
  const desiredPages = Math.max(
    minPages,
    Math.ceil(
      (Math.max(budgetCap * 2, coarsestCount + budgetCap) + maxFilePages * PAGE_SIZE) / PAGE_SIZE,
    ),
  );
  const totalPages = Math.min(desiredPages, maxPoolPages);
  const poolSize = totalPages * PAGE_SIZE;
  // Keep one largest-file headroom so an incoming upgrade can always decode beside pinned files
  const pageCap = Math.max(coarsestPages, totalPages - maxFilePages);
  const fileMaxScore = new Float64Array(info.meta.filenames.length);

  const splatsBuf = root.createBuffer(d.arrayOf(PackedSplat, poolSize)).$usage('storage');
  const shBuf =
    shWords > 0
      ? root.createBuffer(d.arrayOf(d.u32, poolSize * shWords)).$usage('storage')
      : undefined;
  const dummyShBuf = shBuf ?? root.createBuffer(d.arrayOf(d.u32, 1)).$usage('storage');
  const blocksBuf = root.createBuffer(d.arrayOf(ActiveBlock, maxBlocks)).$usage('storage');
  const activeBlocksUni = root.createUniform(d.u32, 0);
  const pagesBuf = root.createBuffer(d.arrayOf(d.u32, totalPages)).$usage('storage');
  const paramsUni = root.createUniform(SogDecodeParams);
  const decodePipe: TgpuComputePipeline = root
    .createComputePipeline({ compute: decodeSogKernel })
    .$name(label ? `${label}-sog-decode` : 'splats-stream-decode');

  // Reusable staging texture set (grows only when a larger chunk arrives)
  let stageW = 0;
  let stageH = 0;
  let stageCW = 0;
  let stageCH = 0;
  let stageMeansL: ReturnType<typeof createPlaneTexture> | undefined;
  let stageMeansU: ReturnType<typeof createPlaneTexture> | undefined;
  let stageQuats: ReturnType<typeof createPlaneTexture> | undefined;
  let stageScales: ReturnType<typeof createPlaneTexture> | undefined;
  let stageSh0: ReturnType<typeof createPlaneTexture> | undefined;
  let stageLabels: ReturnType<typeof createPlaneTexture> | undefined;
  let stageCentroids: ReturnType<typeof createPlaneTexture> | undefined;
  let stageBg: TgpuBindGroup<typeof sogDecodeLayout.entries> | undefined;

  const destroyStaging = () => {
    stageMeansL?.destroy();
    stageMeansU?.destroy();
    stageQuats?.destroy();
    stageScales?.destroy();
    stageSh0?.destroy();
    stageLabels?.destroy();
    stageCentroids?.destroy();
    stageMeansL =
      stageMeansU =
      stageQuats =
      stageScales =
      stageSh0 =
      stageLabels =
      stageCentroids =
        undefined;
    stageBg = undefined;
    stageW = stageH = stageCW = stageCH = 0;
  };

  const ensureStaging = (pictures: SogPictures) => {
    const w = pictures.meansL.width;
    const h = pictures.meansL.height;
    const cw = pictures.shN?.centroids.width ?? 1;
    const ch = pictures.shN?.centroids.height ?? 1;
    if (stageBg && w <= stageW && h <= stageH && cw <= stageCW && ch <= stageCH) {
      return stageBg;
    }
    const nextW = Math.max(stageW, w);
    const nextH = Math.max(stageH, h);
    const nextCW = Math.max(stageCW, cw);
    const nextCH = Math.max(stageCH, ch);
    destroyStaging();
    stageW = nextW;
    stageH = nextH;
    stageCW = nextCW;
    stageCH = nextCH;
    stageMeansL = createPlaneTexture(root, stageW, stageH);
    stageMeansU = createPlaneTexture(root, stageW, stageH);
    stageQuats = createPlaneTexture(root, stageW, stageH);
    stageScales = createPlaneTexture(root, stageW, stageH);
    stageSh0 = createPlaneTexture(root, stageW, stageH);
    stageLabels = createPlaneTexture(root, stageW, stageH);
    stageCentroids = createPlaneTexture(root, stageCW, stageCH);
    stageBg = root.createBindGroup(sogDecodeLayout, {
      params: paramsUni,
      meansL: stageMeansL,
      meansU: stageMeansU,
      quats: stageQuats,
      scales: stageScales,
      sh0: stageSh0,
      labels: stageLabels,
      centroids: stageCentroids,
      pages: pagesBuf,
      splats: splatsBuf,
      sh: dummyShBuf,
    });
    return stageBg;
  };

  // Free physical page stack
  const freePages: number[] = Array.from({ length: totalPages }, (_, i) => totalPages - 1 - i);
  const resident = new Map<number, ResidentFile>();
  const fetching = new Map<number, AbortController>();
  const readyQueue: ReadyUnit[] = [];

  // Per-leaf state: desired level, drawn level, and arrival transition
  const leafDesired = new Int16Array(info.leaves.length);
  const leafDrawn = new Int16Array(info.leaves.length).fill(-1);
  const leafPrevDrawn = new Int16Array(info.leaves.length).fill(-1);
  const leafShown = new Float32Array(info.leaves.length).fill(1);
  const leafScore = new Float64Array(info.leaves.length);
  const fileRefs = new Uint32Array(info.meta.filenames.length);
  for (let i = 0; i < info.leaves.length; i++) leafDesired[i] = info.leaves[i]!.coarsest;

  const blockScratchU32 = new Uint32Array(maxBlocks * 4);
  const blockScratchF32 = new Float32Array(blockScratchU32.buffer);
  const levelCounts = Array.from({ length: info.meta.lodLevels }, () => 0);
  const frustumPlanes: Plane[] = Array.from({ length: 5 }, () => ({ nx: 0, ny: 0, nz: 0, d: 0 }));
  const eyePos = [0, 0, 0];

  let activeBlocks = 0;
  let drawnSplats = 0;
  let residentSplats = 0;
  let frameCounter = 0;
  let pendingDecode = false;
  let dirtySelection = true;
  let destroyed = false;
  let poolFreed = false;

  const freePoolNow = () => {
    if (poolFreed) return;
    poolFreed = true;
    destroyStaging();
    splatsBuf.destroy();
    shBuf?.destroy();
    if (!shBuf) dummyShBuf.destroy();
    blocksBuf.destroy();
    activeBlocksUni.buffer.destroy();
    pagesBuf.destroy();
    paramsUni.buffer.destroy();
  };

  const failCounts = new Uint8Array(info.meta.filenames.length);
  const failedFiles = new Set<number>();
  const MAX_FETCH_RETRIES = 2;

  const reportError = (fileIndex: number, error: unknown) => {
    const relPath = info.meta.filenames[fileIndex] ?? String(fileIndex);
    failedFiles.add(fileIndex);
    onError?.(error, relPath);
  };

  /** Loads one SOG file (either a directory `.../meta.json` or a bundled `.sog` ZIP). */
  const fetchFile = (fileIndex: number) => {
    if (
      destroyed ||
      resident.has(fileIndex) ||
      fetching.has(fileIndex) ||
      failedFiles.has(fileIndex)
    )
      return;
    if (readyQueue.some((u) => u.fileIndex === fileIndex)) return;
    if (fetching.size >= MAX_CONCURRENT_FETCHES) return;

    const controller = typeof AbortController === 'function' ? new AbortController() : undefined;
    fetching.set(fileIndex, controller as AbortController);
    const relPath = info.meta.filenames[fileIndex]!;

    const run = async () => {
      const raw = await info.load(relPath, controller?.signal);
      if (destroyed) return;
      let meta: SogMeta;
      let pictures: SogPictures;
      if (relPath.endsWith('.sog')) {
        const files = unzip(raw);
        const metaEntry = [...files.entries()].find(
          ([path]) => path === 'meta.json' || path.endsWith('/meta.json'),
        );
        if (!metaEntry) throw new Error(`splats.stream: ${relPath} lacks meta.json.`);
        const prefix = metaEntry[0].slice(0, metaEntry[0].length - 'meta.json'.length);
        meta = JSON.parse(decodeUtf8(await metaEntry[1]())) as SogMeta;
        pictures = await loadSogUnit(
          meta,
          (name) => {
            const entry = files.get(`${prefix}${name}`) ?? files.get(name);
            if (!entry) throw new Error(`splats.stream: ${relPath} lacks ${name}.`);
            return entry();
          },
          degree,
          info.decode,
        );
      } else {
        meta = JSON.parse(decodeUtf8(raw)) as SogMeta;
        const slash = relPath.lastIndexOf('/');
        const dir = slash >= 0 ? relPath.slice(0, slash + 1) : '';
        pictures = await loadSogUnit(
          meta,
          (name) => info.load(`${dir}${name}`, controller?.signal),
          degree,
          info.decode,
        );
      }
      if (destroyed) {
        closePictures(pictures);
        return;
      }
      try {
        const { sourceBands } = validateSog(meta, pictures, degree, 'splats.stream');
        const expectedMin = fileMinCount[fileIndex]!;
        if (meta.count < expectedMin) {
          throw new RangeError(
            `splats.stream: ${relPath} has ${meta.count} splats, fewer than manifest range end (${expectedMin}).`,
          );
        }
        readyQueue.push({ fileIndex, meta, pictures, sourceBands });
      } catch (error) {
        closePictures(pictures);
        throw error;
      }
    };

    run().then(
      () => {
        fetching.delete(fileIndex);
      },
      (error: unknown) => {
        fetching.delete(fileIndex);
        if (destroyed || controller?.signal.aborted) return;
        const tries = (failCounts[fileIndex] ?? 0) + 1;
        failCounts[fileIndex] = tries;
        if (tries > MAX_FETCH_RETRIES) {
          reportError(fileIndex, error);
        }
      },
    );
  };

  /** Evicts least-recently-used unpinned files until `needed` pages are free, or returns false. */
  const reservePages = (needed: number, pinnedFiles: Set<number>): number[] | undefined => {
    if (freePages.length < needed) {
      const candidates = [...resident.values()].filter(
        (f) => !coarsestSet.has(f.fileIndex) && !pinnedFiles.has(f.fileIndex),
      );
      candidates.sort((a, b) => a.lastUsed - b.lastUsed);
      for (const victim of candidates) {
        for (const p of victim.pages) freePages.push(p);
        residentSplats -= victim.count;
        resident.delete(victim.fileIndex);
        if (freePages.length >= needed) break;
      }
    }
    if (freePages.length < needed) return undefined;
    const allocated: number[] = [];
    for (let i = 0; i < needed; i++) allocated.push(freePages.pop()!);
    return allocated;
  };

  /** Counts how many <=256-splat page-split blocks `[offset, offset + count)` requires. */
  const countRangeBlocks = (offset: number, count: number): number => {
    let rem = count;
    let src = offset;
    let blocks = 0;
    while (rem > 0) {
      const take = Math.min(rem, THREADS, PAGE_SIZE - (src & PAGE_MASK));
      blocks++;
      src += take;
      rem -= take;
    }
    return blocks;
  };

  /** Appends one leaf's `[offset, offset + count)` range into <=256-splat blocks split at page boundaries. */
  const emitLeafRange = (
    file: ResidentFile,
    offset: number,
    count: number,
    level: number,
    shown: number,
  ): number => {
    let rem = count;
    let src = offset;
    let emitted = 0;
    while (rem > 0 && activeBlocks < maxBlocks) {
      const pageIdx = src >>> PAGE_SHIFT;
      const inPage = src & PAGE_MASK;
      const physPage = file.pages[pageIdx];
      if (physPage === undefined) break;
      const take = Math.min(rem, THREADS, PAGE_SIZE - inPage);
      const o = activeBlocks * 4;
      blockScratchU32[o] = (physPage << PAGE_SHIFT) | inPage;
      blockScratchU32[o + 1] = take;
      blockScratchU32[o + 2] = level;
      blockScratchF32[o + 3] = shown;
      activeBlocks++;
      drawnSplats += take;
      emitted += take;
      src += take;
      rem -= take;
    }
    return emitted;
  };

  const update = (frame: Frame): boolean => {
    if (destroyed) return false;
    frameCounter++;
    const dt = frame.dt;
    const cfg = readSettings();
    const invSize = 1 / Math.max(Math.abs(cfg.size), 1e-6);
    const invRot: [number, number, number, number] = [
      -cfg.rotation[0],
      -cfg.rotation[1],
      -cfg.rotation[2],
      cfg.rotation[3],
    ];
    const hasFrustum = extractFrustum(eye, eyePos, frustumPlanes);

    // Transform eye into cloud space for distance scoring
    const relEyeX = (eyePos[0]! - cfg.position[0]) * invSize;
    const relEyeY = (eyePos[1]! - cfg.position[1]) * invSize;
    const relEyeZ = (eyePos[2]! - cfg.position[2]) * invSize;
    const [capEyeX, capEyeY, capEyeZ] = rotatePoint(invRot, relEyeX, relEyeY, relEyeZ);

    // 1. Frustum-cull & score in-frustum leaves; off-screen leaves stay at coarsest level
    const steps: { index: number; score: number; from: number; to: number; delta: number }[] = [];
    let budgetUsed = 0;

    for (let i = 0; i < info.leaves.length; i++) {
      const leaf = info.leaves[i]!;
      const baseCount = leaf.lods[leaf.coarsest]!.count;
      budgetUsed += baseCount;

      let visible = true;
      if (hasFrustum) {
        const [wx, wy, wz] = rotatePoint(
          cfg.rotation,
          leaf.center[0],
          leaf.center[1],
          leaf.center[2],
        );
        const cx = wx * cfg.size + cfg.position[0];
        const cy = wy * cfg.size + cfg.position[1];
        const cz = wz * cfg.size + cfg.position[2];
        const r = leaf.radius * Math.abs(cfg.size) * Math.max(1, cfg.splatScale);
        for (let p = 0; p < 5; p++) {
          const pl = frustumPlanes[p]!;
          if (pl.nx * cx + pl.ny * cy + pl.nz * cz + pl.d < -r) {
            visible = false;
            break;
          }
        }
      }
      if (!visible) {
        leafDesired[i] = leaf.coarsest;
        continue;
      }

      // Add 0.25*radius to box distance and cap effective radius so giant sky/outlier chunks
      // enclosing the camera never steal LOD-0 budget from compact foreground detail.
      const dist = Math.max(
        distToBox(capEyeX, capEyeY, capEyeZ, leaf.min, leaf.max) + leaf.radius * 0.25,
        0.25,
      );
      const drawn = leafDrawn[i]!;
      leafDesired[i] = leaf.coarsest;

      // One step per level, each worth half the one before, as splats shrink by about half
      let score = Math.min(leaf.radius, 20) / dist;
      let from = leaf.coarsest;
      for (let to = from - 1; to >= 0; to--) {
        const ref = leaf.lods[to];
        if (!ref) continue;
        steps.push({
          index: i,
          score: drawn >= 0 && drawn <= to ? score * 1.35 : score,
          from,
          to,
          delta: Math.max(0, ref.count - leaf.lods[from]!.count),
        });
        score /= 2;
        from = to;
      }
    }

    // Refine what shows largest first, each leaf a level at a time, until the budget is spent
    steps.sort((a, b) => b.score - a.score);
    for (const { index, from, to, delta } of steps) {
      if (leafDesired[index] !== from || budgetUsed + delta > activeBudget) continue;
      budgetUsed += delta;
      leafDesired[index] = to;
    }

    // Fit the final chosen file set inside `pageCap` (never counting abandoned intermediate files)
    fileRefs.fill(0);
    fileMaxScore.fill(-1);
    leafScore.fill(0);
    for (const { index, to, score } of steps) {
      if (leafDesired[index] === to) leafScore[index] = score;
    }
    let pagesUsed = coarsestPages;
    for (let i = 0; i < info.leaves.length; i++) {
      const ref = info.leaves[i]!.lods[leafDesired[i]!]!;
      if (fileRefs[ref.file] === 0 && !coarsestSet.has(ref.file)) {
        pagesUsed += filePages[ref.file]!;
      }
      fileRefs[ref.file] = fileRefs[ref.file]! + 1;
      if (leafScore[i]! > fileMaxScore[ref.file]!) fileMaxScore[ref.file] = leafScore[i]!;
    }
    while (pagesUsed > pageCap) {
      let dropFile = -1;
      let minScore = Infinity;
      for (let f = 0; f < fileRefs.length; f++) {
        if (fileRefs[f]! > 0 && !coarsestSet.has(f) && fileMaxScore[f]! < minScore) {
          minScore = fileMaxScore[f]!;
          dropFile = f;
        }
      }
      if (dropFile < 0) break;
      pagesUsed -= filePages[dropFile]!;
      fileRefs[dropFile] = 0;
      for (let i = 0; i < info.leaves.length; i++) {
        const leaf = info.leaves[i]!;
        const cur = leafDesired[i]!;
        if (leaf.lods[cur]!.file !== dropFile) continue;
        let fallback = leaf.coarsest;
        for (let lvl = cur + 1; lvl <= leaf.coarsest; lvl++) {
          const r = leaf.lods[lvl];
          if (r && (coarsestSet.has(r.file) || fileRefs[r.file]! > 0)) {
            fallback = lvl;
            break;
          }
        }
        leafDesired[i] = fallback;
        const fbFile = leaf.lods[fallback]!.file;
        fileRefs[fbFile] = fileRefs[fbFile]! + 1;
      }
    }

    // 2. Schedule fetches (coarsest baseline first, then desired refinements)
    for (const f of info.coarsestFiles) fetchFile(f);
    const wantedFiles = new Set<number>();
    for (let i = 0; i < info.leaves.length; i++) {
      const leaf = info.leaves[i]!;
      const ref = leaf.lods[leafDesired[i]!];
      if (ref && !resident.has(ref.file)) wantedFiles.add(ref.file);
    }
    for (const f of wantedFiles) fetchFile(f);

    // 3. Resolve drawn level per leaf from resident files + advance arrival fades
    const pinnedFiles = new Set<number>();
    let changed = dirtySelection;
    let animating = false;
    let fallbackBlocksUsed = 0;
    for (let i = 0; i < info.leaves.length; i++) {
      const leaf = info.leaves[i]!;
      const target = leafDesired[i]!;
      for (let lvl = target; lvl <= leaf.coarsest; lvl++) {
        const ref = leaf.lods[lvl];
        if (ref && resident.has(ref.file)) {
          fallbackBlocksUsed += Math.ceil(ref.count / THREADS);
          break;
        }
      }
    }

    for (let i = 0; i < info.leaves.length; i++) {
      const leaf = info.leaves[i]!;
      const target = leafDesired[i]!;
      let chosen = -1;
      // Prefer target, then coarser resident, then finer resident within block budget (zero holes)
      for (let lvl = target; lvl <= leaf.coarsest; lvl++) {
        const ref = leaf.lods[lvl];
        if (ref && resident.has(ref.file)) {
          chosen = lvl;
          break;
        }
      }
      if (chosen < 0) {
        for (let lvl = target - 1; lvl >= 0; lvl--) {
          const ref = leaf.lods[lvl];
          if (ref && resident.has(ref.file)) {
            const need = Math.ceil(ref.count / THREADS);
            if (fallbackBlocksUsed + need <= maxBlocks) {
              chosen = lvl;
              fallbackBlocksUsed += need;
            }
            break;
          }
        }
      }
      if (chosen >= 0) {
        const fileIdx = leaf.lods[chosen]!.file;
        pinnedFiles.add(fileIdx);
        const res = resident.get(fileIdx)!;
        res.lastUsed = frameCounter;
      }
      if (chosen !== leafDrawn[i]!) {
        const prev = leafDrawn[i]!;
        // Crossfade both upgrades and downgrades; reverse continuously if flipped mid-fade
        if (prev >= 0 && chosen >= 0) {
          if (chosen === leafPrevDrawn[i] && leafShown[i]! < 1) {
            leafPrevDrawn[i] = prev;
            leafShown[i] = Math.max(0.01, 1 - leafShown[i]!);
          } else {
            leafPrevDrawn[i] = prev;
            leafShown[i] = 0.01;
          }
          animating = true;
        } else {
          leafPrevDrawn[i] = -1;
          leafShown[i] = 1;
        }
        leafDrawn[i] = chosen;
        changed = true;
      } else if (leafShown[i]! < 1) {
        leafShown[i] = Math.min(1, leafShown[i]! + Math.max(dt, 1 / 60) / ARRIVAL_SECONDS);
        if (leafShown[i]! >= 1) leafPrevDrawn[i] = -1;
        else animating = true;
        changed = true;
      }
      if (leafPrevDrawn[i]! >= 0) {
        const prevRef = leaf.lods[leafPrevDrawn[i]!];
        if (prevRef && resident.has(prevRef.file)) {
          pinnedFiles.add(prevRef.file);
          resident.get(prevRef.file)!.lastUsed = frameCounter;
        } else {
          leafPrevDrawn[i] = -1;
        }
      }
    }

    // 4. Rebuild active-block table on GPU only when selection or arrival fade changed.
    // Reserve blocks for every current leaf first, then admit complete outgoing crossfade ranges
    // only while they fit inside `maxBlocks` so transitions never truncate active leaves.
    if (changed) {
      activeBlocks = 0;
      drawnSplats = 0;
      levelCounts.fill(0);

      let currentBlocks = 0;
      for (let i = 0; i < info.leaves.length; i++) {
        const lvl = leafDrawn[i]!;
        if (lvl < 0) continue;
        const ref = info.leaves[i]!.lods[lvl]!;
        if (!resident.has(ref.file)) continue;
        currentBlocks += countRangeBlocks(ref.offset, ref.count);
      }

      let fadeBudget = Math.max(0, maxBlocks - currentBlocks);
      for (let i = 0; i < info.leaves.length; i++) {
        const prevLvl = leafPrevDrawn[i]!;
        if (prevLvl < 0 || leafShown[i]! >= 1) continue;
        const prevRef = info.leaves[i]!.lods[prevLvl]!;
        const needed = resident.has(prevRef.file)
          ? countRangeBlocks(prevRef.offset, prevRef.count)
          : 0;
        if (needed > 0 && needed <= fadeBudget) {
          fadeBudget -= needed;
        } else {
          // Outgoing fade does not fit alongside all current leaves: snap cleanly at full opacity
          leafPrevDrawn[i] = -1;
          leafShown[i] = 1;
        }
      }

      for (let i = 0; i < info.leaves.length; i++) {
        const lvl = leafDrawn[i]!;
        if (lvl < 0) continue;
        const leaf = info.leaves[i]!;
        const ref = leaf.lods[lvl]!;
        const file = resident.get(ref.file);
        if (!file) continue;
        const emitted = emitLeafRange(file, ref.offset, ref.count, lvl, leafShown[i]!);
        levelCounts[lvl] = (levelCounts[lvl] ?? 0) + emitted;
      }

      for (let i = 0; i < info.leaves.length; i++) {
        const prevLvl = leafPrevDrawn[i]!;
        const shown = leafShown[i]!;
        if (prevLvl < 0 || shown >= 1) continue;
        const prevRef = info.leaves[i]!.lods[prevLvl]!;
        const prevFile = resident.get(prevRef.file);
        if (prevFile) {
          emitLeafRange(prevFile, prevRef.offset, prevRef.count, prevLvl, 1 - shown);
        }
      }

      if (activeBlocks > 0) {
        root.device.queue.writeBuffer(
          root.unwrap(blocksBuf),
          0,
          blockScratchU32.buffer,
          0,
          activeBlocks * 16,
        );
      }
      activeBlocksUni.write(activeBlocks);
      dirtySelection = animating;
    }

    // 5. Record at most ONE newly arrived SOG unit decode directly into `frame.encoder` (Rule 1)
    while (!pendingDecode && readyQueue.length > 0) {
      const unit = readyQueue.shift()!;
      if (
        resident.has(unit.fileIndex) ||
        (!coarsestSet.has(unit.fileIndex) && !wantedFiles.has(unit.fileIndex))
      ) {
        closePictures(unit.pictures);
        continue;
      }
      const neededPages = Math.ceil(unit.meta.count / PAGE_SIZE);
      const maxAllowedPages = coarsestSet.has(unit.fileIndex)
        ? totalPages
        : Math.max(0, totalPages - coarsestPages);
      if (neededPages > maxAllowedPages) {
        closePictures(unit.pictures);
        reportError(
          unit.fileIndex,
          new RangeError(
            `splats.stream: decoded unit needs ${neededPages} pages, exceeding available pool capacity (${maxAllowedPages}).`,
          ),
        );
        continue;
      }
      const allocated = reservePages(neededPages, pinnedFiles);
      if (!allocated) {
        if (coarsestSet.has(unit.fileIndex)) {
          // Baseline chunks stay pinned forever; failing here prevents an infinite stall
          closePictures(unit.pictures);
          reportError(
            unit.fileIndex,
            new RangeError(
              `splats.stream: baseline unit needs ${neededPages} pages and cannot fit in the pool.`,
            ),
          );
          continue;
        }
        // Pool temporarily full of pinned files; keep queued for next frame
        readyQueue.unshift(unit);
        break;
      }
      pendingDecode = true;
      try {
        const bg = ensureStaging(unit.pictures);
        uploadPicture(root, stageMeansL!, unit.pictures.meansL);
        uploadPicture(root, stageMeansU!, unit.pictures.meansU);
        uploadPicture(root, stageQuats!, unit.pictures.quats);
        uploadPicture(root, stageScales!, unit.pictures.scales);
        uploadPicture(root, stageSh0!, unit.pictures.sh0);
        if (degree > 0 && unit.pictures.shN) {
          uploadPicture(root, stageLabels!, unit.pictures.shN.labels);
          uploadPicture(root, stageCentroids!, unit.pictures.shN.centroids);
        }
        root.device.queue.writeBuffer(root.unwrap(pagesBuf), 0, new Uint32Array(allocated));
        const keepDegree = Math.min(degree, unit.sourceBands) as Degree;
        paramsUni.write({
          mins: d.vec3f(
            unit.meta.means.mins[0]!,
            unit.meta.means.mins[1]!,
            unit.meta.means.mins[2]!,
          ),
          version: unit.meta.version,
          maxs: d.vec3f(
            unit.meta.means.maxs[0]!,
            unit.meta.means.maxs[1]!,
            unit.meta.means.maxs[2]!,
          ),
          outputCount: unit.meta.count,
          sourceCount: unit.meta.count,
          sourceStride: SH_BAND_COEFFS[unit.sourceBands],
          keepCoeffs: unit.pictures.shN ? SH_COEFFS[keepDegree] : 0,
          shWords,
          paletteCount: unit.meta.shN?.count ?? 0,
          planeWidth: unit.pictures.meansL.width,
          pad1: 0,
          pad2: 0,
          codebooks: buildCodebooks(unit.meta),
        });

        const pass = frame.encoder.beginComputePass({
          label: label ? `${label}-decode-${unit.fileIndex}` : `splats-decode-${unit.fileIndex}`,
        });
        pass.setPipeline(decodePipe);
        pass.setBindGroup(sogDecodeLayout, bg);
        pass.dispatchWorkgroups(Math.ceil(unit.meta.count / THREADS));
        pass.end();

        frames.onSettle(frame, (outcome) => {
          pendingDecode = false;
          if (destroyed) {
            closePictures(unit.pictures);
            freePoolNow();
            return;
          }
          if (outcome === 'submitted') {
            closePictures(unit.pictures);
            resident.set(unit.fileIndex, {
              fileIndex: unit.fileIndex,
              count: unit.meta.count,
              pages: allocated,
              lastUsed: frameCounter,
            });
            residentSplats += unit.meta.count;
            dirtySelection = true;
          } else {
            // Frame discarded: release pages and re-queue for retry next frame
            for (const p of allocated) freePages.push(p);
            readyQueue.unshift(unit);
          }
        });
      } catch (error) {
        pendingDecode = false;
        for (const p of allocated) freePages.push(p);
        closePictures(unit.pictures);
        reportError(unit.fileIndex, error);
      }
      break;
    }

    return changed;
  };

  return {
    capacity,
    maxBlocks,
    degree,
    antialiased: info.antialiased,
    splatsBuf,
    shBuf,
    blocksBuf,
    activeBlocksUni,
    decodePipe,
    update,
    setBudget(count: number) {
      activeBudget = Math.max(1, Math.min(budgetCap, Math.floor(count)));
      dirtySelection = true;
    },
    get activeBlocks() {
      return activeBlocks;
    },
    get drawn() {
      return drawnSplats;
    },
    get resident() {
      return residentSplats;
    },
    get loading() {
      return fetching.size + readyQueue.length + (pendingDecode ? 1 : 0);
    },
    get levels() {
      return levelCounts;
    },
    destroy() {
      destroyed = true;
      for (const ctrl of fetching.values()) ctrl?.abort();
      fetching.clear();
      for (const u of readyQueue) closePictures(u.pictures);
      readyQueue.length = 0;
      if (!pendingDecode) freePoolNow();
    },
  };
}

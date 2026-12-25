import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBindGroup,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuRoot,
} from 'typegpu';
import type * as cameras from '../../cameras.ts';
import * as frames from '../../frames.ts';
import type { Frame } from '../../frames.ts';
import type * as images from '../../images.ts';
import { checkStorage } from '../../inject.ts';
import { join } from '../../scope.ts';
import { closePictures, decodeUtf8, loadSogUnit, openSog, validateSog } from './readers.ts';
import {
  LOD,
  PackedSplat,
  ProjectedSplat,
  SH_COEFFS,
  SH_FLIP_YZ,
  SH_LIMIT,
  SH_WORDS,
  type Degree,
  type Lod,
  type SogMeta,
  type SogPictures,
} from './types.ts';

export const THREADS = 256;
/** The size of what a pass projects: `runs` of 256 splats, a row for each and one for each cloud. */
export const projectedBytes = (runs: number, clouds = 1) =>
  (runs * (THREADS + 1) + clouds) * d.sizeOf(ProjectedSplat);
const PAGE_SHIFT = 12;
const PAGE_SIZE = 1 << PAGE_SHIFT;
const PAGE_MASK = PAGE_SIZE - 1;
const SH_C0 = 0.28209479177387814;
const MAX_FETCHES = 4;
/** Seconds before a failed file is fetched again, doubling up to the last, and when to report it. */
const [FIRST_RETRY, LAST_RETRY, REPORT_AT] = [0.25, 30, 3];
const ARRIVAL_SECONDS = 0.32;
const SH_BAND_COEFFS = [0, 3, 8, 15, 24] as const;

const SH_FLIP = /* @__PURE__ */ tgpu.const(d.arrayOf(d.f32, 15), [...SH_FLIP_YZ]);

/** One 256-thread workgroup's run of splats in the streamed pool. */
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
  /** `x = exp(scales.codebook[i])`, `y = sh0.codebook[i]`, `z = shN.codebook[i]`. */
  codebooks: d.arrayOf(d.vec4f, 256),
});

const PLANES = ['meansL', 'meansU', 'quats', 'scales', 'sh0', 'labels', 'centroids'] as const;
type PlaneName = (typeof PLANES)[number];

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
  const p = (std.floor(packed.xyz * 255 + 0.5) - 128) / 127;
  const r = std.length(p);
  const t = (Math.PI / 2) * r;
  return d.vec4f(p * std.select(Math.PI / 2, std.sin(t) / r, r > 1e-6), std.cos(t));
};

/** `quantizeSh` on the GPU. */
const quantByte = (value: number) => {
  'use gpu';
  const root = std.sqrt(std.saturate(std.abs(value) / SH_LIMIT));
  return d.u32(std.sign(value) * root * 127 + 128.5);
};

/**
 * Decodes SOG v2 and v3 into 4,096-splat pages of `PackedSplat` and inline `u8` SH words, turning
 * the capture 180° about X and baking the matching SH signs so projection needs no flip.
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

  const texel = d.vec2u(index % p.planeWidth, std.intdiv(index, p.planeWidth));
  const low = std.textureLoad(sogDecodeLayout.$.meansL, texel, 0).xyz;
  const high = std.textureLoad(sogDecodeLayout.$.meansU, texel, 0).xyz;
  const logPos = std.mix(p.mins, p.maxs, (low + high * 256) / 257);
  const pos = std.sign(logPos) * (std.exp(std.abs(logPos)) - 1);

  const qRaw = std.textureLoad(sogDecodeLayout.$.quats, texel, 0);
  const q0 = std.select(sogQuatV2(qRaw), sogQuatV3(qRaw), p.version === 3);
  const q = std.normalize(d.vec4f(q0.w, -q0.z, q0.y, -q0.x));

  const sc = std.textureLoad(sogDecodeLayout.$.scales, texel, 0).xyz;
  const sh0 = std.textureLoad(sogDecodeLayout.$.sh0, texel, 0);
  const color = d.vec3f(
    p.codebooks[byteOf(sh0.x)]!.y,
    p.codebooks[byteOf(sh0.y)]!.y,
    p.codebooks[byteOf(sh0.z)]!.y,
  );
  let opacity = sh0.w;
  if (p.version === 3) {
    const s = d.f32(byteOf(sh0.w)) / 204;
    opacity = s * s;
  }

  const phys = (sogDecodeLayout.$.pages[i >>> PAGE_SHIFT]! << PAGE_SHIFT) | (i & PAGE_MASK);
  sogDecodeLayout.$.splats[phys] = PackedSplat({
    x: pos.x,
    y: -pos.y,
    z: -pos.z,
    sx: p.codebooks[byteOf(sc.x)]!.x,
    sy: p.codebooks[byteOf(sc.y)]!.x,
    sz: p.codebooks[byteOf(sc.z)]!.x,
    rotXY: std.pack2x16snorm(q.xy),
    rotZW: std.pack2x16snorm(q.zw),
    colorRG: std.pack2x16float(color.xy * SH_C0 + 0.5),
    colorBA: std.pack2x16float(d.vec2f(0.5 + SH_C0 * color.z, opacity)),
  });

  if (p.shWords === 0) return;
  const base = phys * p.shWords;
  const lab = std.textureLoad(sogDecodeLayout.$.labels, texel, 0);
  const lb = d.vec3u(byteOf(lab.x), byteOf(lab.y), byteOf(lab.z));
  const label = lb.x | (lb.y << 8) | std.select(d.u32(0), lb.z << 16, p.version === 3);
  // Packs `keepCoeffs * 3` bytes into words, padding the rest with 128 (zero)
  let wordIdx = d.u32(0);
  if (p.keepCoeffs > 0 && label < p.paletteCount) {
    const cy = label >>> 6;
    const cxBase = (label & 63) * p.sourceStride;
    let word = d.u32(0);
    let byteSlot = d.u32(0);
    for (let k = d.u32(0); k < p.keepCoeffs; k++) {
      const cTex = std.textureLoad(sogDecodeLayout.$.centroids, d.vec2u(cxBase + k, cy), 0);
      for (let c = 0; c < 3; c++) {
        const v = std.select(std.select(cTex.x, cTex.y, c === 1), cTex.z, c === 2);
        word = word | (quantByte(p.codebooks[byteOf(v)]!.z * SH_FLIP.$[k]!) << (byteSlot * 8));
        byteSlot += 1;
        if (byteSlot === 4) {
          sogDecodeLayout.$.sh[base + wordIdx] = word;
          word = d.u32(0);
          byteSlot = d.u32(0);
          wordIdx += 1;
        }
      }
    }
    if (byteSlot > 0) {
      while (byteSlot < 4) {
        word = word | (d.u32(128) << (byteSlot * 8));
        byteSlot += 1;
      }
      sogDecodeLayout.$.sh[base + wordIdx] = word;
      wordIdx += 1;
    }
  }
  while (wordIdx < p.shWords) {
    sogDecodeLayout.$.sh[base + wordIdx] = d.u32(0x80808080);
    wordIdx += 1;
  }
});

function paramsOf(
  meta: SogMeta,
  pictures: SogPictures,
  outputCount: number,
  sourceBands: 0 | 1 | 2 | 3 | 4,
  degree: Degree,
): d.Infer<typeof SogDecodeParams> {
  const { mins, maxs } = meta.means;
  const keep = pictures.shN ? SH_COEFFS[Math.min(degree, sourceBands) as Degree] : 0;
  return {
    mins: d.vec3f(mins[0]!, mins[1]!, mins[2]!),
    version: meta.version,
    maxs: d.vec3f(maxs[0]!, maxs[1]!, maxs[2]!),
    outputCount,
    sourceCount: meta.count,
    sourceStride: SH_BAND_COEFFS[sourceBands],
    keepCoeffs: keep,
    shWords: SH_WORDS[degree],
    paletteCount: meta.shN?.count ?? 0,
    planeWidth: pictures.meansL.width,
    codebooks: Array.from({ length: 256 }, (_, i) =>
      d.vec4f(
        Math.exp(meta.scales.codebook[i] ?? -10),
        meta.sh0.codebook[i] ?? 0,
        meta.shN?.codebook[i] ?? 0,
        0,
      ),
    ),
  };
}

const planeTexture = (root: TgpuRoot, width: number, height: number) =>
  root.createTexture({ size: [width, height], format: 'rgba8unorm' }).$usage('sampled', 'render');

type PlaneTexture = ReturnType<typeof planeTexture>;

function upload(root: TgpuRoot, texture: PlaneTexture, picture: images.Picture) {
  const size = [picture.width, picture.height];
  if ('pixels' in picture) {
    root.device.queue.writeTexture(
      { texture: root.unwrap(texture) },
      picture.pixels as Uint8Array<ArrayBuffer>,
      { bytesPerRow: picture.width * 4, rowsPerImage: picture.height },
      size,
    );
  } else {
    root.device.queue.copyExternalImageToTexture(
      { source: picture },
      { texture: root.unwrap(texture) },
      size,
    );
  }
}

/** The planes a decode reads, with SH planes only when it keeps SH. */
const planesOf = (pictures: SogPictures, degree: Degree) => ({
  meansL: pictures.meansL,
  meansU: pictures.meansU,
  quats: pictures.quats,
  scales: pictures.scales,
  sh0: pictures.sh0,
  ...(degree > 0 && pictures.shN),
});

/**
 * Decodes a static SOG v2 or v3 capture into `PackedSplat` and inline SH storage in one setup
 * pass; `release` frees its staging textures once the pass is submitted.
 */
export function decodeStaticSog(
  root: TgpuRoot,
  enc: TgpuCommandEncoder,
  meta: SogMeta,
  pictures: SogPictures,
  outputCount: number,
  sourceBands: 0 | 1 | 2 | 3 | 4,
  degree: Degree,
  /** Rows to leave after the splats. */
  spare = 0,
): {
  splats: TgpuBuffer<d.WgslArray<typeof PackedSplat>> & StorageFlag;
  sh?: TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag;
  release: () => void;
} {
  const shWords = SH_WORDS[degree];
  const splats = root.createBuffer(d.arrayOf(PackedSplat, outputCount + spare)).$usage('storage');
  const sh =
    shWords > 0
      ? root.createBuffer(d.arrayOf(d.u32, outputCount * shWords)).$usage('storage')
      : undefined;
  const shOrDummy = sh ?? root.createBuffer(d.arrayOf(d.u32, 1)).$usage('storage');
  const pageCount = Math.ceil(outputCount / PAGE_SIZE);
  const pages = root
    .createBuffer(d.arrayOf(d.u32, pageCount), [...Array(pageCount).keys()])
    .$usage('storage');
  const params = root.createUniform(
    SogDecodeParams,
    paramsOf(meta, pictures, outputCount, sourceBands, degree),
  );

  const textures: Partial<Record<PlaneName, PlaneTexture>> = {};
  for (const [name, pic] of Object.entries(planesOf(pictures, degree))) {
    const texture = planeTexture(root, pic.width, pic.height);
    upload(root, texture, pic);
    textures[name as PlaneName] = texture;
  }
  const { meansL } = textures;
  const bound = { labels: meansL, centroids: meansL, ...textures } as Record<
    PlaneName,
    PlaneTexture
  >;
  const pass = enc.beginComputePass({ label: 'splats-sog-decode' });
  pass.setPipeline(
    root.createComputePipeline({ compute: decodeSogKernel }).$name('splats-sog-decode'),
  );
  pass.setBindGroup(
    sogDecodeLayout,
    root.createBindGroup(sogDecodeLayout, { params, ...bound, pages, splats, sh: shOrDummy }),
  );
  pass.dispatchWorkgroups(Math.ceil(outputCount / THREADS));
  pass.end();

  const release = () => {
    for (const texture of Object.values(textures)) texture.destroy();
    pages.destroy();
    params.buffer.destroy();
    if (!sh) shOrDummy.destroy();
  };
  return sh ? { splats, sh, release } : { splats, release };
}

interface ResidentFile {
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

type V3 = readonly [number, number, number];
type Plane = readonly [number, number, number, number];
const vec = (v: ArrayLike<number>): V3 => [v[0]!, v[1]!, v[2]!];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3 | Plane, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

/** The eye and five inward world planes `[nx, ny, nz, d]` (sides, then near) of `view`. */
function frustumOf(view: cameras.CpuView) {
  const ray = (x: number, y: number) => {
    const out: cameras.CpuRay = { origin: [0, 0, 0], direction: [0, 0, -1] };
    view.ray(x, y, out);
    return { origin: vec(out.origin), direction: vec(out.direction) };
  };
  const [c, tl, tr, bl, br] = [ray(0, 0), ray(-1, 1), ray(1, 1), ray(-1, -1), ray(1, -1)];
  const forward = c.direction;
  if (!Number.isFinite(forward[0]) || Math.hypot(...forward) < 1e-4) return undefined;
  const eye = c.origin;
  const inside: V3 = [eye[0] + forward[0], eye[1] + forward[1], eye[2] + forward[2]];
  const ortho = Math.hypot(...sub(tl.origin, br.origin)) > 1e-3;
  // Orthographic sides hold an edge between ray origins; perspective sides hold two rays
  const side = (a: typeof c, b: typeof c): Plane => {
    const at = ortho ? a.origin : eye;
    const n = ortho ? cross(sub(b.origin, a.origin), a.direction) : cross(a.direction, b.direction);
    const len = Math.hypot(...n);
    if (len < 1e-8) return [0, 0, 0, 1];
    const s = dot(n, sub(inside, at)) < 0 ? -1 / len : 1 / len;
    return [n[0] * s, n[1] * s, n[2] * s, -dot(n, at) * s];
  };
  const near: Plane = [...forward, -dot(forward, eye)];
  return { eye, planes: [side(bl, tl), side(tr, br), side(br, bl), side(tl, tr), near] };
}

function rotate(q: readonly number[], [x, y, z]: V3): V3 {
  const [qx, qy, qz, qw] = q as [number, number, number, number];
  const [tx, ty, tz] = [2 * (qy * z - qz * y), 2 * (qz * x - qx * z), 2 * (qx * y - qy * x)];
  return [
    x + qw * tx + (qy * tz - qz * ty),
    y + qw * ty + (qz * tx - qx * tz),
    z + qw * tz + (qx * ty - qy * tx),
  ];
}

export interface StreamTransform {
  readonly position: V3;
  readonly size: number;
  readonly rotation: readonly [number, number, number, number];
  readonly splatScale: number;
}

/**
 * Creates the paged GPU pool, active-block table, async loader, reusable staging decoder and
 * `update(frame)` loop behind `splats.stream`.
 */
export function createStreamState(
  root: TgpuRoot,
  lod: Lod,
  view: cameras.CpuView,
  requestedCapacity: number,
  transform: () => StreamTransform,
  label?: string,
  onError?: (error: unknown, file: string) => void,
) {
  const info = lod[LOD];
  const { degree, leaves, coarsestFiles } = info;
  const { filenames } = info.meta;
  const shWords = SH_WORDS[degree];
  if (!Number.isFinite(requestedCapacity) || requestedCapacity < 1) {
    throw new RangeError(`splats.stream: capacity must be positive, got ${requestedCapacity}.`);
  }
  const budgetCap = Math.floor(requestedCapacity);
  let activeBudget = budgetCap;

  const coarsestSet = new Set(coarsestFiles);
  // Splats and pool pages each file must hold, from the leaf ranges that end last in it
  const fileMinCount = new Uint32Array(filenames.length);
  const filePages = new Uint32Array(filenames.length);
  let maxFilePages = 0;
  let maxRefinePages = 0;
  for (const leaf of leaves) {
    for (const ref of leaf.lods) {
      if (!ref) continue;
      const end = ref.offset + ref.count;
      const pages = Math.ceil(end / PAGE_SIZE);
      fileMinCount[ref.file] = Math.max(fileMinCount[ref.file]!, end);
      filePages[ref.file] = Math.max(filePages[ref.file]!, pages);
      maxFilePages = Math.max(maxFilePages, pages);
      if (!coarsestSet.has(ref.file)) maxRefinePages = Math.max(maxRefinePages, pages);
    }
  }
  const coarsestPages = coarsestFiles.reduce((sum, file) => sum + filePages[file]!, 0);
  /** Pages a refinement adds, none for the coarsest files, which always stay. */
  const pagesOf = (file: number) => (coarsestSet.has(file) ? 0 : filePages[file]!);

  // The pool holds every coarsest file, room for refinements and decode headroom
  const coarsestCount = leaves.reduce((s, l) => s + (l.lods[l.coarsest]?.count ?? 0), 0);
  const maxBlocks = Math.ceil((budgetCap * 1.25 + coarsestCount) / THREADS) + leaves.length * 4 + 4;
  const capacity = maxBlocks * THREADS;
  const limits = root.device.limits;
  const limit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  checkStorage(root, 'splats.stream', `${capacity} projected splats`, projectedBytes(maxBlocks));
  const maxPoolPages = Math.floor(limit / (Math.max(40, shWords * 4) * PAGE_SIZE));
  const minPages = Math.max(
    coarsestPages + maxRefinePages,
    coarsestFiles.length + Math.min(filenames.length, 4) + 2,
    Math.ceil(Math.max(Math.ceil(budgetCap * 1.5), coarsestCount + budgetCap) / PAGE_SIZE),
  );
  if (minPages > maxPoolPages) {
    throw new RangeError(
      `splats.stream: a pool of ${minPages * PAGE_SIZE} splats exceeds the device storage limit (${limit} B). Lower capacity or degree.`,
    );
  }
  // Files load whole, so even a small budget needs room for the largest refinement
  const wantedPages =
    maxFilePages +
    Math.max(
      coarsestPages + maxRefinePages,
      Math.ceil(Math.max(budgetCap * 2, coarsestCount + budgetCap) / PAGE_SIZE),
    );
  const totalPages = Math.min(Math.max(minPages, wantedPages), maxPoolPages);
  const poolSize = totalPages * PAGE_SIZE;
  // One largest file of headroom, so an upgrade can always decode beside the pinned files
  const pageCap = Math.max(coarsestPages, totalPages - maxFilePages);

  const splatsBuf = root.createBuffer(d.arrayOf(PackedSplat, poolSize)).$usage('storage');
  const shBuf =
    shWords > 0
      ? root.createBuffer(d.arrayOf(d.u32, poolSize * shWords)).$usage('storage')
      : undefined;
  const shOrDummy = shBuf ?? root.createBuffer(d.arrayOf(d.u32, 1)).$usage('storage');
  const blocksBuf = root.createBuffer(d.arrayOf(ActiveBlock, maxBlocks)).$usage('storage');
  const activeBlocksUni = root.createUniform(d.u32, 0);
  const pagesBuf = root.createBuffer(d.arrayOf(d.u32, totalPages)).$usage('storage');
  const paramsUni = root.createUniform(SogDecodeParams);
  const decodePipe = root
    .createComputePipeline({ compute: decodeSogKernel })
    .$name(label ? `${label}-sog-decode` : 'splats-stream-decode');

  // Staging planes, regrown only when a larger chunk arrives
  let stage: { textures: Record<PlaneName, PlaneTexture>; size: number[] } | undefined;
  let stageBg: TgpuBindGroup<typeof sogDecodeLayout.entries> | undefined;
  const destroyStaging = () => {
    for (const texture of Object.values(stage?.textures ?? {})) texture.destroy();
    stage = stageBg = undefined;
  };
  const ensureStaging = (pictures: SogPictures) => {
    const want = [
      pictures.meansL.width,
      pictures.meansL.height,
      pictures.shN?.centroids.width ?? 1,
      pictures.shN?.centroids.height ?? 1,
    ];
    if (stage && want.every((v, i) => v <= stage!.size[i]!)) return stageBg!;
    const [w, h, cw, ch] = want.map((v, i) => Math.max(v, stage?.size[i] ?? 0)) as number[];
    destroyStaging();
    const textures = Object.fromEntries(
      PLANES.map((name) => [
        name,
        name === 'centroids' ? planeTexture(root, cw!, ch!) : planeTexture(root, w!, h!),
      ]),
    ) as Record<PlaneName, PlaneTexture>;
    stage = { textures, size: [w!, h!, cw!, ch!] };
    stageBg = root.createBindGroup(sogDecodeLayout, {
      params: paramsUni,
      ...textures,
      pages: pagesBuf,
      splats: splatsBuf,
      sh: shOrDummy,
    });
    return stageBg;
  };

  const freePages = Array.from({ length: totalPages }, (_, i) => totalPages - 1 - i);
  const resident = new Map<number, ResidentFile>();
  const fetching = new Map<number, AbortController | undefined>();
  const readyQueue: ReadyUnit[] = [];

  // Per leaf: the level it wants, the level drawn, the level fading out and the arrival fade
  const leafDesired = new Int16Array(leaves.map((leaf) => leaf.coarsest));
  const leafDrawn = new Int16Array(leaves.length).fill(-1);
  const leafPrevDrawn = new Int16Array(leaves.length).fill(-1);
  const leafShown = new Float32Array(leaves.length).fill(1);
  const leafScore = new Float64Array(leaves.length);
  const fileRefs = new Uint32Array(filenames.length);
  const fileMaxScore = new Float64Array(filenames.length);
  const failCounts = new Uint16Array(filenames.length);
  const retryAt = new Float64Array(filenames.length);
  /** Files that can never load, as they don't fit. */
  const failedFiles = new Set<number>();
  let clock = 0;

  const blockU32 = new Uint32Array(maxBlocks * 4);
  const blockF32 = new Float32Array(blockU32.buffer);
  const levelCounts = Array.from({ length: info.meta.lodLevels }, () => 0);

  let eye: V3 = [0, 0, 0];
  /** The view, transform and budget the levels were last chosen for. */
  let chosenFor: number[] = [];
  let activeBlocks = 0;
  let version = 0;
  let drawnSplats = 0;
  let residentSplats = 0;
  let frameCounter = 0;
  let pendingDecode = false;
  let dirtySelection = true;
  let destroyed = false;
  let poolFreed = false;

  const freePool = () => {
    if (poolFreed) return;
    poolFreed = true;
    destroyStaging();
    for (const buffer of [splatsBuf, shOrDummy, blocksBuf, pagesBuf]) buffer.destroy();
    activeBlocksUni.buffer.destroy();
    paramsUni.buffer.destroy();
  };

  const reportError = (fileIndex: number, error: unknown) =>
    onError?.(error, filenames[fileIndex] ?? String(fileIndex));

  /** Loads one SOG unit: a bundled `.sog` archive or a directory's `meta.json`. */
  const fetchFile = (fileIndex: number) => {
    if (
      destroyed ||
      resident.has(fileIndex) ||
      fetching.has(fileIndex) ||
      failedFiles.has(fileIndex) ||
      clock < retryAt[fileIndex]! ||
      fetching.size + readyQueue.length >= MAX_FETCHES ||
      readyQueue.some((u) => u.fileIndex === fileIndex)
    ) {
      return;
    }
    const controller = typeof AbortController === 'function' ? new AbortController() : undefined;
    fetching.set(fileIndex, controller);
    const path = filenames[fileIndex]!;

    const run = async () => {
      const raw = await info.load(path, controller?.signal);
      if (destroyed) return;
      const dir = path.slice(0, path.lastIndexOf('/') + 1);
      const { meta, read } = path.endsWith('.sog')
        ? await openSog(raw, `splats.stream: ${path}`)
        : {
            meta: JSON.parse(decodeUtf8(raw)) as SogMeta,
            read: (name: string) => info.load(`${dir}${name}`, controller?.signal),
          };
      const pictures = await loadSogUnit(meta, read, degree, info.decode);
      try {
        if (destroyed) return closePictures(pictures);
        const { sourceBands } = validateSog(meta, pictures, degree, 'splats.stream');
        if (meta.count < fileMinCount[fileIndex]!) {
          throw new RangeError(
            `splats.stream: ${path} has ${meta.count} splats, fewer than its manifest ranges need.`,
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
        failCounts[fileIndex] = 0;
      },
      (error: unknown) => {
        fetching.delete(fileIndex);
        if (destroyed || controller?.signal.aborted) return;
        const fails = ++failCounts[fileIndex]!;
        retryAt[fileIndex] = clock + Math.min(FIRST_RETRY * 2 ** (fails - 1), LAST_RETRY);
        if (fails === REPORT_AT) reportError(fileIndex, error);
      },
    );
  };

  /** Evicts least-recently-used refinements that `keep` doesn't hold until `needed` pages are free. */
  const evict = (needed: number, keep: (file: number) => boolean) => {
    const victims = [...resident].filter(([file]) => !coarsestSet.has(file) && !keep(file));
    victims.sort(([, a], [, b]) => a.lastUsed - b.lastUsed);
    for (const [file, victim] of victims) {
      if (freePages.length >= needed) break;
      freePages.push(...victim.pages);
      residentSplats -= victim.count;
      resident.delete(file);
    }
  };

  const reservePages = (needed: number, pinned: Set<number>): number[] | undefined => {
    evict(needed, (file) => pinned.has(file));
    if (freePages.length < needed) return undefined;
    const taken = freePages.splice(-needed);
    taken.reverse();
    return taken;
  };

  /** Visits `[offset, offset + count)` in blocks of at most 256 splats that never cross a page. */
  const eachBlock = (
    offset: number,
    count: number,
    visit?: (src: number, take: number) => boolean,
  ) => {
    let blocks = 0;
    for (let src = offset, end = offset + count; src < end; blocks++) {
      const take = Math.min(end - src, THREADS, PAGE_SIZE - (src & PAGE_MASK));
      if (visit && !visit(src, take)) break;
      src += take;
    }
    return blocks;
  };

  const emitRange = (
    file: ResidentFile,
    offset: number,
    count: number,
    level: number,
    shown: number,
  ) => {
    let emitted = 0;
    eachBlock(offset, count, (src, take) => {
      const page = file.pages[src >>> PAGE_SHIFT];
      if (activeBlocks >= maxBlocks || page === undefined) return false;
      const o = activeBlocks++ * 4;
      blockU32[o] = (page << PAGE_SHIFT) | (src & PAGE_MASK);
      blockU32[o + 1] = take;
      blockU32[o + 2] = level;
      blockF32[o + 3] = shown;
      emitted += take;
      return true;
    });
    drawnSplats += emitted;
    return emitted;
  };

  /** The finest resident level of `leaf` from `from` to its coarsest, or `-1`. */
  const residentLevel = (i: number, from: number) => {
    const leaf = leaves[i]!;
    for (let level = from; level <= leaf.coarsest; level++) {
      const ref = leaf.lods[level];
      if (ref && resident.has(ref.file)) return level;
    }
    return -1;
  };

  /** Chooses each leaf's level from the view, within the budget and the pages of the pool. */
  const choose = (frustum: ReturnType<typeof frustumOf>, cfg: StreamTransform) => {
    // The eye in cloud space, for distance scoring
    const [x, y, z, w] = cfg.rotation;
    const scale = 1 / Math.max(Math.abs(cfg.size), 1e-6);
    const local = sub(eye, cfg.position).map((v) => v * scale);
    const capEye = rotate([-x, -y, -z, w], vec(local));

    // Score refinement steps for leaves in the frustum; the rest stay at their coarsest, outside
    // the budget
    const steps: { index: number; score: number; to: number }[] = [];
    let inView = 0;
    for (let i = 0; i < leaves.length; i++) {
      const leaf = leaves[i]!;
      if (frustum) {
        const [wx, wy, wz] = rotate(cfg.rotation, leaf.center);
        const center: V3 = [
          wx * cfg.size + cfg.position[0],
          wy * cfg.size + cfg.position[1],
          wz * cfg.size + cfg.position[2],
        ];
        const r = leaf.radius * Math.abs(cfg.size) * Math.max(1, cfg.splatScale);
        if (frustum.planes.some((p) => dot(p, center) + p[3] < -r)) continue;
      }
      inView += leaf.lods[leaf.coarsest]!.count;

      // Pad the box distance by a quarter radius and cap the radius, so huge sky or outlier
      // chunks around the camera never steal level-0 budget from compact foreground detail
      const away = capEye.map((v, k) => Math.max(leaf.min[k]! - v, 0, v - leaf.max[k]!));
      const dist = Math.max(Math.hypot(...away) + leaf.radius * 0.25, 0.25);
      // Each finer level is worth half the one before, as splats shrink by about half. Files
      // already here are worth more, so a small move of the camera doesn't swap them
      let score = Math.min(leaf.radius, 20) / dist;
      for (let to = leaf.coarsest - 1; to >= 0; to--) {
        const ref = leaf.lods[to];
        if (!ref) continue;
        steps.push({ index: i, score: resident.has(ref.file) ? score * 1.35 : score, to });
        score /= 2;
      }
    }

    // Refine what shows largest first while the splats fit the budget, and their files `room` pages.
    // Files load whole, so one a leaf pays for is free for others: repeat until no step fits
    steps.sort((a, b) => b.score - a.score);
    const refine = (room: number) => {
      fileRefs.fill(0);
      leafScore.fill(0);
      for (const [i, leaf] of leaves.entries()) {
        leafDesired[i] = leaf.coarsest;
        fileRefs[leaf.lods[leaf.coarsest]!.file]!++;
      }
      let splats = inView;
      let pages = coarsestPages;
      for (let refined = true; refined;) {
        refined = false;
        for (const { index, score, to } of steps) {
          if (leafDesired[index]! <= to) continue;
          const had = leaves[index]!.lods[leafDesired[index]!]!;
          const wants = leaves[index]!.lods[to]!;
          const more = splats + wants.count - had.count;
          let held = pages;
          if (fileRefs[wants.file] === 0) held += pagesOf(wants.file);
          if (fileRefs[had.file] === 1 && had.file !== wants.file) held -= pagesOf(had.file);
          if (more > activeBudget || held > room) continue;
          [splats, pages] = [more, held];
          fileRefs[had.file]!--;
          fileRefs[wants.file]!++;
          leafDesired[index] = to;
          leafScore[index] = score;
          refined = true;
        }
      }
      return pages;
    };
    // Leaves that swap files together can fit where one at a time would not, so try freely first
    if (refine(Infinity) > pageCap) refine(pageCap);
    fileMaxScore.fill(-1);
    for (const [i, leaf] of leaves.entries()) {
      const { file } = leaf.lods[leafDesired[i]!]!;
      fileMaxScore[file] = Math.max(fileMaxScore[file]!, leafScore[i]!);
    }
  };

  const update = (frame: Frame): boolean => {
    if (destroyed) return false;
    frameCounter++;
    clock += frame.dt;
    const cfg = transform();
    const frustum = frustumOf(view);
    if (frustum) eye = frustum.eye;

    // 1. Choose levels again only when what they depend on changed. Files that arrive don't count,
    // so a still view settles instead of trading files
    const seen = [
      ...(frustum?.planes.flat() ?? []),
      ...eye,
      ...cfg.position,
      cfg.size,
      ...cfg.rotation,
      cfg.splatScale,
      activeBudget,
    ];
    if (seen.length !== chosenFor.length || seen.some((v, k) => v !== chosenFor[k])) {
      chosenFor = seen;
      choose(frustum, cfg);
    }

    // 2. Fetch the coarsest baseline first, then the wanted refinements
    coarsestFiles.forEach(fetchFile);
    const wantedFiles = new Set<number>();
    for (let i = 0; i < leaves.length; i++) {
      const ref = leaves[i]!.lods[leafDesired[i]!];
      if (ref && !resident.has(ref.file)) wantedFiles.add(ref.file);
    }
    const mostVisible = [...wantedFiles];
    mostVisible.sort((a, b) => fileMaxScore[b]! - fileMaxScore[a]!);
    mostVisible.forEach(fetchFile);

    // 3. Draw each leaf at its wanted level, else a coarser resident one, else a finer one that
    // fits the blocks; fade between levels both ways and reverse a fade flipped midway
    const pinned = new Set<number>();
    let changed = dirtySelection;
    let animating = false;
    let blocksUsed = 0;
    for (let i = 0; i < leaves.length; i++) {
      const level = residentLevel(i, leafDesired[i]!);
      if (level >= 0) blocksUsed += Math.ceil(leaves[i]!.lods[level]!.count / THREADS);
    }
    for (let i = 0; i < leaves.length; i++) {
      const leaf = leaves[i]!;
      const target = leafDesired[i]!;
      let chosen = residentLevel(i, target);
      for (let level = target - 1; chosen < 0 && level >= 0; level--) {
        const ref = leaf.lods[level];
        if (!ref || !resident.has(ref.file)) continue;
        const need = Math.ceil(ref.count / THREADS);
        if (blocksUsed + need <= maxBlocks) {
          chosen = level;
          blocksUsed += need;
        }
        break;
      }
      if (chosen >= 0) {
        const file = leaf.lods[chosen]!.file;
        pinned.add(file);
        resident.get(file)!.lastUsed = frameCounter;
      }
      const prev = leafDrawn[i]!;
      if (chosen !== prev) {
        const fading = prev >= 0 && chosen >= 0;
        const reversed = fading && chosen === leafPrevDrawn[i] && leafShown[i]! < 1;
        leafPrevDrawn[i] = fading ? prev : -1;
        leafShown[i] = !fading ? 1 : reversed ? Math.max(0.01, 1 - leafShown[i]!) : 0.01;
        animating ||= fading;
        leafDrawn[i] = chosen;
        changed = true;
      } else if (leafShown[i]! < 1) {
        leafShown[i] = Math.min(1, leafShown[i]! + (frame.dt || 1 / 60) / ARRIVAL_SECONDS);
        if (leafShown[i]! >= 1) leafPrevDrawn[i] = -1;
        else animating = true;
        changed = true;
      }
      const outgoing = leafPrevDrawn[i]! >= 0 ? leaf.lods[leafPrevDrawn[i]!] : undefined;
      if (outgoing && resident.has(outgoing.file)) {
        pinned.add(outgoing.file);
        resident.get(outgoing.file)!.lastUsed = frameCounter;
      } else {
        // An evicted level can't fade out, so the one that takes over shows at once
        if (leafPrevDrawn[i]! >= 0) leafShown[i] = 1;
        leafPrevDrawn[i] = -1;
      }
    }

    // 4. Rebuild the block table when the selection or a fade changed: every current leaf first,
    // then whole outgoing fades only while they fit, so a fade never truncates a current leaf
    if (changed) {
      version = (version + 1) & 0xffff;
      activeBlocks = 0;
      drawnSplats = 0;
      levelCounts.fill(0);
      const current = (i: number) => {
        const level = leafDrawn[i]!;
        const ref = level >= 0 ? leaves[i]!.lods[level]! : undefined;
        const file = ref && resident.get(ref.file);
        return file && { ref: ref!, file, level };
      };
      const outgoing = (i: number) => {
        const level = leafPrevDrawn[i]!;
        if (level < 0 || leafShown[i]! >= 1) return undefined;
        const ref = leaves[i]!.lods[level]!;
        return { ref, file: resident.get(ref.file), level };
      };

      let fadeBudget = maxBlocks;
      for (let i = 0; i < leaves.length; i++) {
        const now = current(i);
        if (now) fadeBudget -= eachBlock(now.ref.offset, now.ref.count);
      }
      fadeBudget = Math.max(0, fadeBudget);
      for (let i = 0; i < leaves.length; i++) {
        const out = outgoing(i);
        if (!out) continue;
        const needed = out.file ? eachBlock(out.ref.offset, out.ref.count) : 0;
        if (needed > 0 && needed <= fadeBudget) {
          fadeBudget -= needed;
        } else {
          leafPrevDrawn[i] = -1;
          leafShown[i] = 1;
        }
      }
      for (let i = 0; i < leaves.length; i++) {
        const now = current(i);
        if (now) {
          const { ref, file, level } = now;
          levelCounts[level]! += emitRange(file, ref.offset, ref.count, level, leafShown[i]!);
        }
      }
      for (let i = 0; i < leaves.length; i++) {
        const out = outgoing(i);
        if (out?.file)
          emitRange(out.file, out.ref.offset, out.ref.count, out.level, 1 - leafShown[i]!);
      }
      if (activeBlocks > 0) {
        root.device.queue.writeBuffer(
          root.unwrap(blocksBuf),
          0,
          blockU32.buffer,
          0,
          activeBlocks * 16,
        );
      }
      activeBlocksUni.write(activeBlocks);
      dirtySelection = animating;
    }

    // 5. Record at most one arrived unit's decode into `frame.encoder`
    while (!pendingDecode && readyQueue.length > 0) {
      const unit = readyQueue.shift()!;
      const { fileIndex, meta, pictures } = unit;
      const baseline = coarsestSet.has(fileIndex);
      if (resident.has(fileIndex) || (!baseline && !wantedFiles.has(fileIndex))) {
        closePictures(pictures);
        continue;
      }
      const needed = Math.ceil(meta.count / PAGE_SIZE);
      const allowed = baseline ? totalPages : Math.max(0, totalPages - coarsestPages);
      const allocated = needed > allowed ? undefined : reservePages(needed, pinned);
      if (!allocated) {
        // A refinement takes the pages of files drawn only until wanted ones arrive. Leaves on them
        // fall back a level next frame, and only then are the pages written. A baseline unit that
        // cannot fit never will, so it fails instead of stalling
        if (!baseline && needed <= allowed) {
          evict(needed, (file) => fileRefs[file]! > 0);
          dirtySelection = true;
          readyQueue.unshift(unit);
          break;
        }
        closePictures(pictures);
        failedFiles.add(fileIndex);
        reportError(
          fileIndex,
          new RangeError(`splats.stream: a unit of ${needed} pages cannot fit in the pool.`),
        );
        continue;
      }
      pendingDecode = true;
      try {
        const bg = ensureStaging(pictures);
        for (const [name, pic] of Object.entries(planesOf(pictures, degree))) {
          upload(root, stage!.textures[name as PlaneName], pic);
        }
        root.device.queue.writeBuffer(root.unwrap(pagesBuf), 0, new Uint32Array(allocated));
        paramsUni.write(paramsOf(meta, pictures, meta.count, unit.sourceBands, degree));
        const pass = frame.encoder.beginComputePass({
          label: `${label || 'splats'}-decode-${fileIndex}`,
        });
        pass.setPipeline(decodePipe);
        pass.setBindGroup(sogDecodeLayout, bg);
        pass.dispatchWorkgroups(Math.ceil(meta.count / THREADS));
        pass.end();

        frames.onSettle(frame, (outcome) => {
          pendingDecode = false;
          if (destroyed || outcome === 'submitted') closePictures(pictures);
          if (destroyed) {
            freePool();
          } else if (outcome === 'submitted') {
            resident.set(fileIndex, {
              count: meta.count,
              pages: allocated,
              lastUsed: frameCounter,
            });
            residentSplats += meta.count;
            dirtySelection = true;
          } else {
            freePages.push(...allocated);
            readyQueue.unshift(unit);
          }
        });
      } catch (error) {
        pendingDecode = false;
        freePages.push(...allocated);
        closePictures(pictures);
        failedFiles.add(fileIndex);
        reportError(fileIndex, error);
      }
      break;
    }
    return changed;
  };

  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    leave();
    for (const controller of fetching.values()) controller?.abort();
    fetching.clear();
    for (const unit of readyQueue) closePictures(unit.pictures);
    readyQueue.length = 0;
    if (!pendingDecode) freePool();
  };
  const leave = join(root, { destroy });

  return {
    capacity,
    degree,
    antialiased: info.antialiased,
    splatsBuf,
    shBuf,
    blocksBuf,
    activeBlocksUni,
    decodePipe,
    update,
    setBudget(count: number) {
      activeBudget = Math.max(1, Math.min(budgetCap, Math.floor(count) || 1));
      dirtySelection = true;
    },
    get activeBlocks() {
      return activeBlocks;
    },
    /** Changes with the block table, and so with every splat it draws. */
    get version() {
      return version;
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
    destroy,
  };
}

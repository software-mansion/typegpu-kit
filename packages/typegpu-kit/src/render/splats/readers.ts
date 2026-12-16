import * as images from '../../images.ts';
import {
  LOD,
  SH_COEFFS,
  SH_FLIP_YZ,
  SH_WORDS,
  SOURCE,
  type Bounds,
  type Columns,
  type Data,
  type Degree,
  type Load,
  type Lod,
  type LodLeaf,
  type LodMeta,
  type LodNode,
  type LodRange,
  type ReadLodOptions,
  type ReadOptions,
  type ReadSogOptions,
  type SogMeta,
  type SogPictures,
} from './types.ts';

const SH_C0 = 0.28209479177387814;
const SPZ_MAGIC = 0x5053474e; // 'NGSP' little-endian
const SPZ_COLOR_SCALE = 0.15;
const ZIP_LOCAL = 0x04034b50;
const ZIP_CENTRAL = 0x02014b50;
const ZIP_END = 0x06054b50;

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const unlog = (v: number) => Math.sign(v) * (Math.exp(Math.abs(v)) - 1);

const HALF_LARGEST = 65_504;
const f32Scratch = /* @__PURE__ */ new Float32Array(1);
const u32Scratch = /* @__PURE__ */ new Uint32Array(f32Scratch.buffer);

/** Packs a float into IEEE-754 half-float bits (round-to-nearest-even, clamped to ±65504). */
export function floatToHalf(value: number): number {
  if (Number.isNaN(value)) return 0;
  f32Scratch[0] = Math.max(-HALF_LARGEST, Math.min(HALF_LARGEST, value));
  const bits = u32Scratch[0]!;
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  if (exponent < 102) return sign;
  let wide = (bits & 0x7fffffff) - (112 << 23);
  let shift = 13;
  if (exponent <= 112) {
    wide = (bits & 0x7fffff) | 0x800000;
    shift = 126 - exponent;
  }
  const even = (wide >>> shift) & 1;
  return sign | ((wide + (1 << (shift - 1)) - 1 + even) >>> shift);
}

/** Packs two floats in `[-1, 1]` into `pack2x16snorm` bits matching WGSL `unpack2x16snorm`. */
function pack2x16snorm(a: number, b: number): number {
  const ia = Math.round(Math.max(-1, Math.min(1, a)) * 32767) & 0xffff;
  const ib = Math.round(Math.max(-1, Math.min(1, b)) * 32767) & 0xffff;
  return (ia | (ib << 16)) >>> 0;
}

/** Packs two floats into `pack2x16float` bits matching WGSL `unpack2x16float`. */
function pack2x16float(a: number, b: number): number {
  return (floatToHalf(a) | (floatToHalf(b) << 16)) >>> 0;
}

/** Quantizes one SH coefficient into an SPZ-compatible byte `(b - 128) / 128`. */
function quantizeSh(value: number): number {
  return Math.max(0, Math.min(255, Math.round(value * 128 + 128)));
}

/** Rotates a quaternion `[x, y, z, w]` by 180° about X (`q_x * q`), matching `(x, -y, -z)` positions. */
function flipQuatYZ(x: number, y: number, z: number, w: number): [number, number, number, number] {
  return [w, -z, y, -x];
}

function normalizeQuat(
  x: number,
  y: number,
  z: number,
  w: number,
): [number, number, number, number] {
  const len = Math.hypot(x, y, z, w);
  if (len < 1e-8) return [0, 0, 0, 1];
  const inv = 1 / len;
  return [x * inv, y * inv, z * inv, w * inv];
}

/** Writes one splat into a 10-u32 (`40 B`) `PackedSplat` slot. */
function writePacked(
  dstU32: Uint32Array,
  dstF32: Float32Array,
  slot: number,
  x: number,
  y: number,
  z: number,
  sx: number,
  sy: number,
  sz: number,
  qx: number,
  qy: number,
  qz: number,
  qw: number,
  r: number,
  g: number,
  b: number,
  opacity: number,
) {
  const o = slot * 10;
  dstF32[o] = x;
  dstF32[o + 1] = y;
  dstF32[o + 2] = z;
  dstF32[o + 3] = sx;
  dstF32[o + 4] = sy;
  dstF32[o + 5] = sz;
  dstU32[o + 6] = pack2x16snorm(qx, qy);
  dstU32[o + 7] = pack2x16snorm(qz, qw);
  dstU32[o + 8] = pack2x16float(r, g);
  dstU32[o + 9] = pack2x16float(b, opacity);
}

const CORE_SAMPLES = 4096;
const CORE_LEAST = 16;

const percentile = (sorted: Float32Array, fraction: number) => {
  const at = fraction * (sorted.length - 1);
  return sorted[fraction < 0.5 ? Math.floor(at) : Math.ceil(at)]!;
};

/**
 * Framing bounds: 4th–96th percentile of up to 4096 opaque splats on each axis, falling back to
 * full AABB when too few splats are opaque.
 */
function framingBounds(packedF32: Float32Array, packedU32: Uint32Array, count: number): Bounds {
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < count; i++) {
    const o = i * 10;
    const x = packedF32[o]!;
    const y = packedF32[o + 1]!;
    const z = packedF32[o + 2]!;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  const full: Bounds = { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };

  const step = Math.max(1, count / CORE_SAMPLES);
  const cap = Math.min(count, CORE_SAMPLES);
  const xs = new Float32Array(cap);
  const ys = new Float32Array(cap);
  const zs = new Float32Array(cap);
  let taken = 0;
  for (let at = 0; at < count && taken < cap; at += step) {
    const i = Math.floor(at);
    const o = i * 10;
    // High 16 bits of colorBA hold half-float opacity; quick half-to-float threshold check (> 0.14)
    const h = packedU32[o + 9]! >>> 16;
    if (h >= 0x8000 || h <= 0x307a) continue;
    xs[taken] = packedF32[o]!;
    ys[taken] = packedF32[o + 1]!;
    zs[taken] = packedF32[o + 2]!;
    taken++;
  }
  if (taken < CORE_LEAST) return full;

  const sxs = xs.subarray(0, taken);
  const sys = ys.subarray(0, taken);
  const szs = zs.subarray(0, taken);
  sxs.sort();
  sys.sort();
  szs.sort();
  const min: [number, number, number] = [
    percentile(sxs, 0.04),
    percentile(sys, 0.04),
    percentile(szs, 0.04),
  ];
  const max: [number, number, number] = [
    percentile(sxs, 0.96),
    percentile(sys, 0.96),
    percentile(szs, 0.96),
  ];
  if (Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]) <= 0) return full;
  return { min, max };
}

/** Runtime-independent UTF-8 decoder (works on Hermes workers without global `TextDecoder`). */
export function decodeUtf8(bytes: Uint8Array): string {
  if (typeof TextDecoder === 'function') return new TextDecoder().decode(bytes);
  let out = '';
  for (let i = 0; i < bytes.byteLength;) {
    const b0 = bytes[i++]!;
    if (b0 < 0x80) {
      out += String.fromCharCode(b0);
    } else if ((b0 & 0xe0) === 0xc0 && i < bytes.byteLength) {
      out += String.fromCharCode(((b0 & 0x1f) << 6) | (bytes[i++]! & 0x3f));
    } else if ((b0 & 0xf0) === 0xe0 && i + 1 < bytes.byteLength) {
      out += String.fromCharCode(
        ((b0 & 0x0f) << 12) | ((bytes[i++]! & 0x3f) << 6) | (bytes[i++]! & 0x3f),
      );
    } else if ((b0 & 0xf8) === 0xf0 && i + 2 < bytes.byteLength) {
      const cp =
        ((b0 & 0x07) << 18) |
        ((bytes[i++]! & 0x3f) << 12) |
        ((bytes[i++]! & 0x3f) << 6) |
        (bytes[i++]! & 0x3f);
      const u = cp - 0x10000;
      out += String.fromCharCode(0xd800 | (u >> 10), 0xdc00 | (u & 0x3ff));
    } else {
      out += '\ufffd';
    }
  }
  return out;
}

function clampCount(sourceCount: number, maxCount: number | undefined): number {
  if (!Number.isInteger(sourceCount) || sourceCount < 1) {
    throw new RangeError('splats: capture contains no splats.');
  }
  if (maxCount !== undefined) {
    if (!Number.isInteger(maxCount) || maxCount < 1) {
      throw new RangeError(`splats: maxCount must be a positive integer, got ${maxCount}.`);
    }
    return Math.min(sourceCount, maxCount);
  }
  return sourceCount;
}

function degreeForCoeffs(coeffs: number): Degree {
  if (coeffs === 0) return 0;
  if (coeffs === 3) return 1;
  if (coeffs === 8) return 2;
  if (coeffs === 15) return 3;
  throw new RangeError(`splats: expected 0, 3, 8 or 15 SH coefficients per splat, got ${coeffs}.`);
}

function packShFloats(
  sh: Float32Array,
  count: number,
  degree: Degree,
  flipYZ: boolean,
): Uint32Array | undefined {
  if (degree === 0) return undefined;
  const coeffs = SH_COEFFS[degree];
  const words = SH_WORDS[degree];
  const out = new Uint32Array(count * words);
  const bytes = new Uint8Array(out.buffer);
  const strideBytes = words * 4;
  const coeffsBytes = coeffs * 3;
  for (let i = 0; i < count; i++) {
    const srcBase = i * coeffsBytes;
    const dstBase = i * strideBytes;
    for (let k = 0; k < coeffs; k++) {
      const sign = flipYZ ? SH_FLIP_YZ[k]! : 1;
      const s = srcBase + k * 3;
      const d = dstBase + k * 3;
      bytes[d] = quantizeSh(sh[s]! * sign);
      bytes[d + 1] = quantizeSh(sh[s + 1]! * sign);
      bytes[d + 2] = quantizeSh(sh[s + 2]! * sign);
    }
  }
  return out;
}

/**
 * Packs CPU columnar arrays into opaque `Data` for `splats.create`. Colours are treated as
 * pass-space linear by default (no display decoding).
 *
 * @param columns columnar positions, scales, rotations, colours, opacities and optional SH
 * @returns opaque splat data with computed framing bounds
 */
export function data(columns: Columns): Data {
  const count = columns.opacities.length;
  if (count < 1) throw new RangeError('splats.data: opacities must contain at least one splat.');
  let degree: Degree = 0;
  if (columns.sh && columns.sh.length > 0) {
    degree = degreeForCoeffs(columns.sh.length / (count * 3));
  }

  const splats = new Uint32Array(count * 10);
  const splatsF32 = new Float32Array(splats.buffer);
  for (let i = 0; i < count; i++) {
    const p3 = i * 3;
    const p4 = i * 4;
    const q = normalizeQuat(
      columns.rotations[p4]!,
      columns.rotations[p4 + 1]!,
      columns.rotations[p4 + 2]!,
      columns.rotations[p4 + 3]!,
    );
    writePacked(
      splats,
      splatsF32,
      i,
      columns.positions[p3]!,
      columns.positions[p3 + 1]!,
      columns.positions[p3 + 2]!,
      columns.scales[p3]!,
      columns.scales[p3 + 1]!,
      columns.scales[p3 + 2]!,
      q[0],
      q[1],
      q[2],
      q[3],
      columns.colors[p3]!,
      columns.colors[p3 + 1]!,
      columns.colors[p3 + 2]!,
      columns.opacities[i]!,
    );
  }
  const sh = columns.sh && degree > 0 ? packShFloats(columns.sh, count, degree, false) : undefined;
  const bounds = framingBounds(splatsF32, splats, count);
  return {
    count,
    degree,
    bounds,
    [SOURCE]: {
      kind: 'packed',
      splats,
      ...(sh ? { sh } : {}),
      display: false,
      antialiased: columns.antialiased ?? false,
    },
  };
}

const PLY_SIZES: Record<string, number> = {
  char: 1,
  int8: 1,
  uchar: 1,
  uint8: 1,
  short: 2,
  int16: 2,
  ushort: 2,
  uint16: 2,
  int: 4,
  int32: 4,
  uint: 4,
  uint32: 4,
  float: 4,
  float32: 4,
  double: 8,
  float64: 8,
};

function readPly(bytes: Uint8Array, options: ReadOptions): Data {
  const headText = decodeUtf8(bytes.subarray(0, Math.min(bytes.byteLength, 65_536)));
  const endMatch = /end_header\r?\n/.exec(headText);
  if (!endMatch) throw new Error('splats.read: PLY header missing end_header.');

  const headerEnd = endMatch.index + endMatch[0].length;
  const lines = headText.slice(0, endMatch.index).split(/\r?\n/);

  let isLittleBinary = false;
  let inVertex = false;
  let seenVertex = false;
  let vertexCount = 0;
  let stride = 0;
  let antialiased = false;
  const offsets = new Map<string, number>();
  const propTypes = new Map<string, string>();

  for (const raw of lines.slice(1)) {
    const line = raw.trim();
    if (!line) continue;
    if (line.startsWith('comment')) {
      if (/postshot\.anti_aliasing\s*=\s*1|SplatRenderMode:\s*mip/i.test(line)) {
        antialiased = true;
      }
      continue;
    }
    const parts = line.split(/\s+/);
    if (parts[0] === 'format') {
      if (parts[1] !== 'binary_little_endian') {
        throw new Error(`splats.read: only binary_little_endian PLY is supported.`);
      }
      isLittleBinary = true;
    } else if (parts[0] === 'element') {
      const elCount = Number(parts[2]);
      if (parts[1] === 'vertex') {
        inVertex = true;
        seenVertex = true;
        vertexCount = elCount;
      } else {
        inVertex = false;
        if (!seenVertex && elCount > 0) {
          throw new Error(`splats.read: PLY element '${parts[1]}' before 'vertex' is unsupported.`);
        }
      }
    } else if (parts[0] === 'property' && inVertex) {
      if (parts[1] === 'list')
        throw new Error('splats.read: PLY list vertex properties unsupported.');
      const size = PLY_SIZES[parts[1]!];
      if (!size) throw new Error(`splats.read: unknown PLY property type '${parts[1]}'.`);
      offsets.set(parts[2]!, stride);
      propTypes.set(parts[2]!, parts[1]!);
      stride += size;
    }
  }
  if (
    !isLittleBinary ||
    !Number.isInteger(vertexCount) ||
    vertexCount < 1 ||
    stride < 1 ||
    headerEnd + vertexCount * stride > bytes.byteLength
  ) {
    throw new RangeError('splats.read: invalid or truncated PLY payload.');
  }

  const req = (name: string) => {
    const off = offsets.get(name);
    if (off === undefined) throw new Error(`splats.read: PLY missing property '${name}'.`);
    const kind = propTypes.get(name);
    if (kind !== 'float' && kind !== 'float32') {
      throw new Error(`splats.read: PLY property '${name}' must be float/float32, got '${kind}'.`);
    }
    return off;
  };
  const px = req('x');
  const py = req('y');
  const pz = req('z');
  const dc0 = req('f_dc_0');
  const dc1 = req('f_dc_1');
  const dc2 = req('f_dc_2');
  const opLinear = offsets.has('opacity_linear') ? req('opacity_linear') : undefined;
  const op = opLinear ?? req('opacity');
  const sc0 = req('scale_0');
  const sc1 = req('scale_1');
  const sc2 = req('scale_2');
  const r0 = req('rot_0');
  const r1 = req('rot_1');
  const r2 = req('rot_2');
  const r3 = req('rot_3');

  let restCount = 0;
  while (offsets.has(`f_rest_${restCount}`)) restCount++;
  const sourceCoeffs = Math.floor(restCount / 3);
  const sourceDegree: Degree =
    sourceCoeffs >= 15 ? 3 : sourceCoeffs >= 8 ? 2 : sourceCoeffs >= 3 ? 1 : 0;
  const degree = (
    options.degree !== undefined ? Math.min(sourceDegree, options.degree) : sourceDegree
  ) as Degree;
  const keepCoeffs = SH_COEFFS[degree];
  const restOffsets: number[] = [];
  for (let k = 0; k < keepCoeffs; k++) {
    restOffsets.push(
      req(`f_rest_${k}`),
      req(`f_rest_${sourceCoeffs + k}`),
      req(`f_rest_${sourceCoeffs * 2 + k}`),
    );
  }

  const count = clampCount(vertexCount, options.maxCount);
  const splats = new Uint32Array(count * 10);
  const splatsF32 = new Float32Array(splats.buffer);
  const shWords = SH_WORDS[degree];
  const sh = shWords > 0 ? new Uint32Array(count * shWords) : undefined;
  const shBytes = sh ? new Uint8Array(sh.buffer) : undefined;
  const shStride = shWords * 4;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  for (let i = 0; i < count; i++) {
    const src = Math.floor((i * vertexCount) / count);
    const base = headerEnd + src * stride;
    const x = view.getFloat32(base + px, true);
    const y = -view.getFloat32(base + py, true);
    const z = -view.getFloat32(base + pz, true);
    const sx = Math.exp(view.getFloat32(base + sc0, true));
    const sy = Math.exp(view.getFloat32(base + sc1, true));
    const sz = Math.exp(view.getFloat32(base + sc2, true));
    const nq = normalizeQuat(
      view.getFloat32(base + r1, true),
      view.getFloat32(base + r2, true),
      view.getFloat32(base + r3, true),
      view.getFloat32(base + r0, true),
    );
    const q = flipQuatYZ(nq[0], nq[1], nq[2], nq[3]);
    const cr = 0.5 + SH_C0 * view.getFloat32(base + dc0, true);
    const cg = 0.5 + SH_C0 * view.getFloat32(base + dc1, true);
    const cb = 0.5 + SH_C0 * view.getFloat32(base + dc2, true);
    const rawOp = view.getFloat32(base + op, true);
    const opacity = opLinear !== undefined ? rawOp : sigmoid(rawOp);

    writePacked(
      splats,
      splatsF32,
      i,
      x,
      y,
      z,
      sx,
      sy,
      sz,
      q[0],
      q[1],
      q[2],
      q[3],
      cr,
      cg,
      cb,
      opacity,
    );

    if (shBytes) {
      const dst = i * shStride;
      for (let k = 0; k < keepCoeffs; k++) {
        const sign = SH_FLIP_YZ[k]!;
        const r = k * 3;
        shBytes[dst + r] = quantizeSh(view.getFloat32(base + restOffsets[r]!, true) * sign);
        shBytes[dst + r + 1] = quantizeSh(view.getFloat32(base + restOffsets[r + 1]!, true) * sign);
        shBytes[dst + r + 2] = quantizeSh(view.getFloat32(base + restOffsets[r + 2]!, true) * sign);
      }
    }
  }

  return {
    count,
    degree,
    bounds: framingBounds(splatsF32, splats, count),
    [SOURCE]: {
      kind: 'packed',
      splats,
      ...(sh ? { sh } : {}),
      display: true,
      antialiased,
    },
  };
}

function readSplat(bytes: Uint8Array, options: ReadOptions): Data {
  const sourceCount = bytes.byteLength / 32;
  const count = clampCount(sourceCount, options.maxCount);
  const splats = new Uint32Array(count * 10);
  const splatsF32 = new Float32Array(splats.buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  for (let i = 0; i < count; i++) {
    const base = Math.floor((i * sourceCount) / count) * 32;
    const x = view.getFloat32(base, true);
    const y = -view.getFloat32(base + 4, true);
    const z = -view.getFloat32(base + 8, true);
    const sx = Math.max(view.getFloat32(base + 12, true), 1e-6);
    const sy = Math.max(view.getFloat32(base + 16, true), 1e-6);
    const sz = Math.max(view.getFloat32(base + 20, true), 1e-6);
    const r = bytes[base + 24]! / 255;
    const g = bytes[base + 25]! / 255;
    const b = bytes[base + 26]! / 255;
    const opacity = bytes[base + 27]! / 255;
    const nq = normalizeQuat(
      (bytes[base + 29]! - 128) / 128,
      (bytes[base + 30]! - 128) / 128,
      (bytes[base + 31]! - 128) / 128,
      (bytes[base + 28]! - 128) / 128,
    );
    const q = flipQuatYZ(nq[0], nq[1], nq[2], nq[3]);
    writePacked(
      splats,
      splatsF32,
      i,
      x,
      y,
      z,
      sx,
      sy,
      sz,
      q[0],
      q[1],
      q[2],
      q[3],
      r,
      g,
      b,
      opacity,
    );
  }

  return {
    count,
    degree: 0,
    bounds: framingBounds(splatsF32, splats, count),
    [SOURCE]: {
      kind: 'packed',
      splats,
      display: true,
      antialiased: false,
    },
  };
}

async function decompress(bytes: Uint8Array, format: CompressionFormat): Promise<Uint8Array> {
  if (typeof DecompressionStream !== 'function') {
    throw new Error(
      `splats.read: runtime lacks DecompressionStream('${format}'); pass already inflated bytes.`,
    );
  }
  const part =
    bytes.buffer instanceof ArrayBuffer
      ? (bytes as Uint8Array<ArrayBuffer>)
      : new Uint8Array(bytes);
  const buf = await new Response(
    new Blob([part]).stream().pipeThrough(new DecompressionStream(format)),
  ).arrayBuffer();
  return new Uint8Array(buf);
}

async function readSpz(bytes: Uint8Array, options: ReadOptions): Promise<Data> {
  const isGzip = bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  const raw = isGzip ? await decompress(bytes, 'gzip') : bytes;
  if (raw.byteLength < 16) throw new RangeError('splats.read: SPZ header is truncated.');

  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  if (view.getUint32(0, true) !== SPZ_MAGIC) {
    throw new Error('splats.read: unexpected SPZ magic, expected NGSP.');
  }
  const version = view.getUint32(4, true);
  if (version !== 2 && version !== 3) {
    throw new Error(`splats.read: SPZ version ${version} unsupported (v2 and v3 supported).`);
  }
  const numPoints = view.getUint32(8, true);
  const rawDegree = raw[12]!;
  if (rawDegree > 3) {
    throw new RangeError(`splats.read: SPZ SH degree must be 0–3, got ${rawDegree}.`);
  }
  const sourceDegree = rawDegree as Degree;
  const fractionalBits = raw[13]!;
  if (fractionalBits > 24) {
    throw new RangeError(`splats.read: SPZ fractionalBits must be 0–24, got ${fractionalBits}.`);
  }
  const antialiased = (raw[14]! & 1) !== 0;
  const sourceCoeffs = SH_COEFFS[sourceDegree];
  const degree = (
    options.degree !== undefined ? Math.min(sourceDegree, options.degree) : sourceDegree
  ) as Degree;
  const keepCoeffs = SH_COEFFS[degree];
  const count = clampCount(numPoints, options.maxCount);

  const posOff = 16;
  const alphaOff = posOff + numPoints * 9;
  const colorOff = alphaOff + numPoints;
  const scaleOff = colorOff + numPoints * 3;
  const rotOff = scaleOff + numPoints * 3;
  const rotStride = version >= 3 ? 4 : 3;
  const shOff = rotOff + numPoints * rotStride;
  const needed = shOff + numPoints * sourceCoeffs * 3;
  if (!Number.isSafeInteger(needed) || raw.byteLength < needed) {
    throw new RangeError('splats.read: SPZ payload is truncated.');
  }

  const splats = new Uint32Array(count * 10);
  const splatsF32 = new Float32Array(splats.buffer);
  const shWords = SH_WORDS[degree];
  const sh = shWords > 0 ? new Uint32Array(count * shWords) : undefined;
  const shBytes = sh ? new Uint8Array(sh.buffer) : undefined;
  const shStride = shWords * 4;
  const keepBytes = keepCoeffs * 3;
  const sourceShBytes = sourceCoeffs * 3;
  const posScale = 1 / (1 << fractionalBits);

  for (let i = 0; i < count; i++) {
    const src = Math.floor((i * numPoints) / count);
    const p = posOff + src * 9;
    const read24 = (at: number) => {
      const v = raw[at]! | (raw[at + 1]! << 8) | (raw[at + 2]! << 16);
      return ((v & 0x800000 ? v | ~0xffffff : v) as number) * posScale;
    };
    const x = read24(p);
    const y = read24(p + 3);
    const z = read24(p + 6);
    const opacity = raw[alphaOff + src]! / 255;
    const c = colorOff + src * 3;
    const cr = 0.5 + SH_C0 * ((raw[c]! / 255 - 0.5) / SPZ_COLOR_SCALE);
    const cg = 0.5 + SH_C0 * ((raw[c + 1]! / 255 - 0.5) / SPZ_COLOR_SCALE);
    const cb = 0.5 + SH_C0 * ((raw[c + 2]! / 255 - 0.5) / SPZ_COLOR_SCALE);
    const sc = scaleOff + src * 3;
    const sx = Math.exp(raw[sc]! / 16 - 10);
    const sy = Math.exp(raw[sc + 1]! / 16 - 10);
    const sz = Math.exp(raw[sc + 2]! / 16 - 10);

    let qx: number;
    let qy: number;
    let qz: number;
    let qw: number;
    if (version >= 3) {
      let comp = view.getUint32(rotOff + src * 4, true);
      const largest = (comp >>> 30) & 3;
      const q = [0, 0, 0, 0];
      let sumSq = 0;
      for (let k = 3; k >= 0; k--) {
        if (k !== largest) {
          const mag = ((comp & 511) / 511) * Math.SQRT1_2;
          const val = (comp & 512) !== 0 ? -mag : mag;
          comp >>>= 10;
          q[k] = val;
          sumSq += val * val;
        }
      }
      q[largest] = Math.sqrt(Math.max(0, 1 - sumSq));
      [qx, qy, qz, qw] = q as [number, number, number, number];
    } else {
      const r = rotOff + src * 3;
      qx = raw[r]! / 127.5 - 1;
      qy = raw[r + 1]! / 127.5 - 1;
      qz = raw[r + 2]! / 127.5 - 1;
      qw = Math.sqrt(Math.max(0, 1 - qx * qx - qy * qy - qz * qz));
    }
    const q = normalizeQuat(qx, qy, qz, qw);
    writePacked(
      splats,
      splatsF32,
      i,
      x,
      y,
      z,
      sx,
      sy,
      sz,
      q[0],
      q[1],
      q[2],
      q[3],
      cr,
      cg,
      cb,
      opacity,
    );

    if (shBytes) {
      const from = shOff + src * sourceShBytes;
      const to = i * shStride;
      for (let j = 0; j < keepBytes; j++) shBytes[to + j] = raw[from + j]!;
    }
  }

  return {
    count,
    degree,
    bounds: framingBounds(splatsF32, splats, count),
    [SOURCE]: {
      kind: 'packed',
      splats,
      ...(sh ? { sh } : {}),
      display: true,
      antialiased,
    },
  };
}

const SH_BAND_COEFFS = [0, 3, 8, 15, 24] as const;

/** Validates SOG v2/v3 metadata and decoded planes; shared by `readSog` and `stream`. */
export function validateSog(
  meta: SogMeta,
  pictures: SogPictures,
  requestedDegree: Degree | undefined,
  caller = 'splats.readSog',
): { readonly sourceBands: 0 | 1 | 2 | 3 | 4; readonly degree: Degree } {
  if (meta.version !== 2 && meta.version !== 3) {
    throw new Error(`${caller}: expected SOG version 2 or 3, received ${meta.version}.`);
  }
  if (!Number.isInteger(meta.count) || meta.count < 1) {
    throw new RangeError(`${caller}: SOG count must be a positive integer, got ${meta.count}.`);
  }
  if (
    !meta.means ||
    !Array.isArray(meta.means.mins) ||
    meta.means.mins.length < 3 ||
    !Array.isArray(meta.means.maxs) ||
    meta.means.maxs.length < 3
  ) {
    throw new Error(`${caller}: SOG means.mins and means.maxs must have 3 elements.`);
  }
  if (!Array.isArray(meta.scales?.codebook) || meta.scales.codebook.length < 256) {
    throw new Error(`${caller}: SOG scales.codebook must have 256 entries.`);
  }
  if (!Array.isArray(meta.sh0?.codebook) || meta.sh0.codebook.length < 256) {
    throw new Error(`${caller}: SOG sh0.codebook must have 256 entries.`);
  }

  const { width, height } = pictures.meansL;
  if (width < 1 || height < 1 || width * height < meta.count) {
    throw new RangeError(
      `${caller}: means_l (${width}×${height}) holds fewer texels than count (${meta.count}).`,
    );
  }
  for (const [name, pic] of [
    ['meansU', pictures.meansU],
    ['quats', pictures.quats],
    ['scales', pictures.scales],
    ['sh0', pictures.sh0],
  ] as const) {
    if (pic.width !== width || pic.height !== height) {
      throw new RangeError(
        `${caller}: ${name} (${pic.width}×${pic.height}) does not match meansL (${width}×${height}).`,
      );
    }
  }

  const rawBands = meta.shN ? meta.shN.bands : 0;
  if (!Number.isInteger(rawBands) || rawBands < 0 || rawBands > 4) {
    throw new RangeError(`${caller}: shN.bands must be 1–4, received ${rawBands}.`);
  }
  const sourceBands = rawBands as 0 | 1 | 2 | 3 | 4;
  const maxDegree = Math.min(sourceBands, 3) as Degree;
  const degree = (
    requestedDegree !== undefined ? Math.min(maxDegree, requestedDegree) : maxDegree
  ) as Degree;

  if (degree > 0) {
    if (!meta.shN || !pictures.shN) {
      throw new Error(`${caller}: shN metadata requires \`pictures.shN\` ({ labels, centroids }).`);
    }
    if (!Number.isInteger(meta.shN.count) || meta.shN.count < 1) {
      throw new RangeError(`${caller}: shN.count must be a positive integer.`);
    }
    if (!Array.isArray(meta.shN.codebook) || meta.shN.codebook.length < 256) {
      throw new Error(`${caller}: SOG shN.codebook must have 256 entries.`);
    }
    const { labels, centroids } = pictures.shN;
    if (labels.width !== width || labels.height !== height) {
      throw new RangeError(
        `${caller}: shN.labels (${labels.width}×${labels.height}) does not match meansL (${width}×${height}).`,
      );
    }
    const minCentroidsW = Math.min(meta.shN.count, 64) * SH_BAND_COEFFS[sourceBands];
    const minCentroidsH = Math.ceil(meta.shN.count / 64);
    if (centroids.width < minCentroidsW || centroids.height < minCentroidsH) {
      throw new RangeError(
        `${caller}: shN.centroids (${centroids.width}×${centroids.height}) is smaller than required (${minCentroidsW}×${minCentroidsH}).`,
      );
    }
  }
  return { sourceBands, degree };
}

/**
 * Validates SOG v2/v3 metadata and decoded texture planes and normalizes bounds into Y-up space.
 *
 * @param meta parsed `meta.json` describing the SOG v2 or v3 capture
 * @param pictures decoded WebP planes (`meansL`, `meansU`, `quats`, `scales`, `sh0`, and optional `shN`)
 * @returns opaque `Data` ready for `create`
 */
export function readSog(meta: SogMeta, pictures: SogPictures, options: ReadSogOptions = {}): Data {
  const { sourceBands, degree } = validateSog(meta, pictures, options.degree, 'splats.readSog');
  const count = clampCount(meta.count, options.maxCount);

  const mins = meta.means.mins.map(unlog) as [number, number, number];
  const maxs = meta.means.maxs.map(unlog) as [number, number, number];
  const bounds: Bounds = {
    min: [mins[0], -maxs[1], -maxs[2]],
    max: [maxs[0], -mins[1], -mins[2]],
  };
  const antialiased = meta.model === 'antialiased';

  return {
    count,
    degree,
    bounds,
    [SOURCE]: {
      kind: 'sog',
      sourceCount: meta.count,
      sourceBands,
      antialiased,
      meta,
      pictures,
    },
  };
}

/** Reads a ZIP archive via its central directory (supports stored & raw-deflate entries). */
export function unzip(bytes: Uint8Array): Map<string, () => Promise<Uint8Array>> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let end = bytes.byteLength - 22;
  const last = Math.max(0, end - 0xffff);
  while (end >= last && view.getUint32(end, true) !== ZIP_END) end--;
  if (end < last) throw new Error('splats.read: .sog archive has no ZIP end record.');
  const entries = view.getUint16(end + 10, true);
  let at = view.getUint32(end + 16, true);
  const files = new Map<string, () => Promise<Uint8Array>>();
  for (let n = 0; n < entries; n++) {
    if (at + 46 > bytes.byteLength || view.getUint32(at, true) !== ZIP_CENTRAL) {
      throw new Error('splats.read: damaged ZIP central directory.');
    }
    const method = view.getUint16(at + 10, true);
    const packed = view.getUint32(at + 20, true);
    const nameLen = view.getUint16(at + 28, true);
    const local = view.getUint32(at + 42, true);
    const name = decodeUtf8(bytes.subarray(at + 46, at + 46 + nameLen));
    at += 46 + nameLen + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    const body = bytes.subarray(start, start + packed);
    files.set(name, () =>
      method === 0
        ? Promise.resolve(body)
        : method === 8
          ? decompress(body, 'deflate-raw')
          : Promise.reject(new Error(`splats.read: unsupported ZIP method ${method}.`)),
    );
  }
  return files;
}

const closePicture = (pic: images.Picture | undefined) => {
  if (pic && 'close' in pic && typeof pic.close === 'function') pic.close();
};

/** Loads the WebP planes declared by a SOG `meta.json` through a generic `readFile(name)` reader. */
export async function loadSogUnit(
  meta: SogMeta,
  readFile: (name: string) => Promise<Uint8Array>,
  degree: Degree | undefined,
  decode: images.Decode | undefined,
): Promise<SogPictures> {
  if (!decode && !images.decodesItself()) {
    throw new Error(
      'splats: runtime lacks createImageBitmap; pass `options.decode` or decode planes before calling `readSog`.',
    );
  }
  const pic = async (name: string) => {
    const img = { bytes: await readFile(name), mimeType: 'image/webp' };
    return decode ? decode(img) : images.decodeBitmap(img);
  };
  const shN = meta.shN && degree !== 0 ? meta.shN : undefined;
  const meansLFile = meta.means?.files?.[0] ?? 'means_l.webp';
  const meansUFile = meta.means?.files?.[1] ?? 'means_u.webp';
  const quatsFile = meta.quats?.files?.[0] ?? 'quats.webp';
  const scalesFile = meta.scales?.files?.[0] ?? 'scales.webp';
  const sh0File = meta.sh0?.files?.[0] ?? 'sh0.webp';
  const centroidsFile = shN ? (shN.files?.[0] ?? 'shN_centroids.webp') : undefined;
  const labelsFile = shN ? (shN.files?.[1] ?? 'shN_labels.webp') : undefined;
  const settled = await Promise.allSettled([
    pic(meansLFile),
    pic(meansUFile),
    pic(quatsFile),
    pic(scalesFile),
    pic(sh0File),
    centroidsFile ? pic(centroidsFile) : Promise.resolve(undefined),
    labelsFile ? pic(labelsFile) : Promise.resolve(undefined),
  ]);
  const failed = settled.find((r) => r.status === 'rejected');
  if (failed) {
    for (const r of settled) {
      if (r.status === 'fulfilled') closePicture(r.value);
    }
    throw (failed as PromiseRejectedResult).reason;
  }
  const [meansL, meansU, quats, scales, sh0, centroids, labels] = settled.map(
    (r) => (r as PromiseFulfilledResult<images.Picture | undefined>).value,
  ) as [
    images.Picture,
    images.Picture,
    images.Picture,
    images.Picture,
    images.Picture,
    images.Picture | undefined,
    images.Picture | undefined,
  ];
  return {
    meansL,
    meansU,
    quats,
    scales,
    sh0,
    ...(centroids && labels ? { shN: { centroids, labels } } : {}),
  };
}

async function readSogZip(bytes: Uint8Array, options: ReadOptions): Promise<Data> {
  const files = unzip(bytes);
  const metaEntry = [...files.entries()].find(
    ([path]) => path === 'meta.json' || path.endsWith('/meta.json'),
  );
  if (!metaEntry) throw new Error('splats.read: .sog archive lacks meta.json.');
  const prefix = metaEntry[0].slice(0, metaEntry[0].length - 'meta.json'.length);
  const meta = JSON.parse(decodeUtf8(await metaEntry[1]())) as SogMeta;
  if (meta.version !== 2 && meta.version !== 3) {
    throw new Error(`splats.read: expected SOG version 2 or 3, received ${meta.version}.`);
  }
  const readFile = (name: string) => {
    const entry = files.get(`${prefix}${name}`) ?? files.get(name);
    if (!entry) throw new Error(`splats.read: .sog archive lacks ${name}.`);
    return entry();
  };
  const pictures = await loadSogUnit(meta, readFile, options.degree, options.decode);
  try {
    return readSog(meta, pictures, {
      ...(options.degree !== undefined ? { degree: options.degree } : {}),
      ...(options.maxCount !== undefined ? { maxCount: options.maxCount } : {}),
    });
  } catch (error) {
    closePicture(pictures.meansL);
    closePicture(pictures.meansU);
    closePicture(pictures.quats);
    closePicture(pictures.scales);
    closePicture(pictures.sh0);
    closePicture(pictures.shN?.labels);
    closePicture(pictures.shN?.centroids);
    throw error;
  }
}

/**
 * Decodes a binary splat capture (`.ply`, `.spz`, `.sog` v2/v3, or legacy 32-byte `.splat`),
 * sniffing the format from magic bytes. All captures return Y-up display-encoded `Data`.
 *
 * @param source binary capture bytes
 * @param options optional SH degree cap, subsampling count and WebP decoder for `.sog`
 * @returns promise resolving to decoded opaque splat data
 */
export async function read(source: Uint8Array, options: ReadOptions = {}): Promise<Data> {
  if (
    source.byteLength >= 4 &&
    source[0] === 0x70 &&
    source[1] === 0x6c &&
    source[2] === 0x79 &&
    (source[3] === 0x0a || source[3] === 0x0d)
  ) {
    return readPly(source, options);
  }
  if (source.byteLength >= 2 && source[0] === 0x1f && source[1] === 0x8b) {
    return readSpz(source, options);
  }
  if (source.byteLength >= 4) {
    const magic = new DataView(source.buffer, source.byteOffset, 4).getUint32(0, true);
    if (magic === SPZ_MAGIC) return readSpz(source, options);
    if (magic === ZIP_LOCAL) return readSogZip(source, options);
  }
  if (source.byteLength > 0 && source.byteLength % 32 === 0) {
    const view = new DataView(source.buffer, source.byteOffset, 24);
    const finite =
      Number.isFinite(view.getFloat32(0, true)) &&
      Number.isFinite(view.getFloat32(4, true)) &&
      Number.isFinite(view.getFloat32(8, true)) &&
      view.getFloat32(12, true) >= 0 &&
      view.getFloat32(16, true) >= 0 &&
      view.getFloat32(20, true) >= 0;
    if (finite) return readSplat(source, options);
  }
  throw new Error('splats.read: unrecognized capture format (expected PLY, SPZ, .sog or .splat).');
}

/**
 * Validates a PlayCanvas streamed SOG (`lod-meta.json`) manifest and pairs it with an async file
 * loader `load(path, signal)` for `splats.stream`. Pure and synchronous; fetches nothing until
 * `stream.update(frame)` runs.
 *
 * @param meta parsed `lod-meta.json` object
 * @param load async reader resolving relative paths from the manifest's directory
 * @param options optional retained SH degree (default `1`) and WebP decoder
 * @returns opaque multi-LOD manifest for `splats.stream`
 */
export function readLod(meta: LodMeta, load: Load, options: ReadLodOptions = {}): Lod {
  if (!meta.tree || !Array.isArray(meta.filenames) || meta.lodLevels < 1) {
    throw new Error('splats.readLod: invalid lod-meta.json manifest.');
  }
  const degree: Degree = options.degree ?? 1;
  const leaves: LodLeaf[] = [];
  const coarsestSet = new Set<number>();

  const walk = (node: LodNode) => {
    if (node.children && node.children.length > 0) {
      for (const child of node.children) walk(child);
      return;
    }
    if (!node.lods) return;
    const lods: (LodRange | undefined)[] = Array.from({ length: meta.lodLevels });
    let coarsest = -1;
    for (let lvl = 0; lvl < meta.lodLevels; lvl++) {
      const ref = node.lods[String(lvl)];
      if (ref && ref.count > 0) {
        if (
          !Number.isInteger(ref.file) ||
          ref.file < 0 ||
          ref.file >= meta.filenames.length ||
          !Number.isInteger(ref.offset) ||
          ref.offset < 0 ||
          !Number.isInteger(ref.count)
        ) {
          throw new RangeError(
            `splats.readLod: invalid LOD range (file=${ref.file}, offset=${ref.offset}, count=${ref.count}).`,
          );
        }
        lods[lvl] = ref;
        coarsest = lvl;
      }
    }
    if (coarsest < 0) return;
    coarsestSet.add(lods[coarsest]!.file);
    // Manifest bounds are linear in PLY/SOG Y-down coordinates; flip Y & Z to match decoded splats
    const bmin = node.bound?.min;
    const bmax = node.bound?.max;
    if (
      !bmin ||
      !bmax ||
      bmin.length < 3 ||
      bmax.length < 3 ||
      !bmin.slice(0, 3).every(Number.isFinite) ||
      !bmax.slice(0, 3).every(Number.isFinite)
    ) {
      throw new RangeError('splats.readLod: leaf node has invalid bound.');
    }
    const min: [number, number, number] = [bmin[0]!, -bmax[1]!, -bmax[2]!];
    const max: [number, number, number] = [bmax[0]!, -bmin[1]!, -bmin[2]!];
    const center: [number, number, number] = [
      (min[0] + max[0]) * 0.5,
      (min[1] + max[1]) * 0.5,
      (min[2] + max[2]) * 0.5,
    ];
    const radius = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) * 0.5;
    leaves.push({ min, max, center, radius, lods, coarsest });
  };
  walk(meta.tree);
  if (leaves.length === 0)
    throw new Error('splats.readLod: manifest tree has no renderable leaves.');

  const rmin = meta.tree.bound.min;
  const rmax = meta.tree.bound.max;
  const bounds: Bounds = {
    min: [rmin[0]!, -rmax[1]!, -rmax[2]!],
    max: [rmax[0]!, -rmin[1]!, -rmin[2]!],
  };
  const count =
    meta.counts?.[0] ?? meta.count ?? leaves.reduce((s, l) => s + (l.lods[0]?.count ?? 0), 0);

  return {
    count,
    degree,
    levels: meta.lodLevels,
    bounds,
    [LOD]: {
      meta,
      load,
      degree,
      ...(options.decode ? { decode: options.decode } : {}),
      antialiased: meta.model === 'antialiased',
      leaves,
      coarsestFiles: [...coarsestSet],
      ...(meta.environment ? { environment: meta.environment } : {}),
    },
  };
}

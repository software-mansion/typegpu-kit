import * as images from '../../images.ts';
import {
  LOD,
  SH_COEFFS,
  SH_FLIP_YZ,
  SH_LIMIT,
  SH_WORDS,
  type Bounds,
  type Columns,
  type Data,
  type Degree,
  type Load,
  type Lod,
  type LodLeaf,
  type LodMeta,
  type LodNode,
  type ReadLodOptions,
  type ReadOptions,
  type ReadSogOptions,
  type SogMeta,
  type SogPictures,
} from './types.ts';

const SH_C0 = 0.28209479177387814;
const SPZ_MAGIC = 0x5053474e; // 'NGSP' little-endian
/** `SPZ_ADOBE_coordinate_system`, and the systems of its payload that turn into Y-up by `flip`. */
const SPZ_AXES = 0xadbe0003;
const [SPZ_RUB, SPZ_RDF] = [4, 6];
const ZIP_LOCAL = 0x04034b50;
const SH_BAND_COEFFS = [0, 3, 8, 15, 24] as const;

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const unlog = (v: number) => Math.sign(v) * (Math.exp(Math.abs(v)) - 1);
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
/** Stores an SH coefficient as the signed square root of its share of `SH_LIMIT`. */
const quantizeSh = (value: number) => {
  const root = Math.sqrt(Math.min(Math.abs(value || 0) / SH_LIMIT, 1));
  return Math.floor(Math.sign(value || 0) * root * 127 + 128.5);
};
const snorm = (v: number) => Math.round(clamp(v, -1, 1) * 32767) & 0xffff;
const capped = (source: Degree, wanted: Degree | undefined) =>
  Math.min(source, wanted ?? source) as Degree;

const f32Scratch = /* @__PURE__ */ new Float32Array(1);
const u32Scratch = /* @__PURE__ */ new Uint32Array(f32Scratch.buffer);

/** Packs a float into IEEE-754 half-float bits (round-to-nearest-even, clamped to ±65504). */
export function floatToHalf(value: number): number {
  if (Number.isNaN(value)) return 0;
  f32Scratch[0] = clamp(value, -65_504, 65_504);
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

type Vec = ArrayLike<number>;
type Point = readonly [x: number, y: number, z: number];

/** Finds a splat in its source by index. Opacity apart, since only framing asks for it. */
interface Finder {
  readonly pointOf: (i: number) => Point;
  readonly opacityOf: (i: number) => number;
}

/** Framing bounds: 4th–96th percentile of up to 4096 opaque splats, else the full AABB. */
function framingBounds(count: number, { pointOf, opacityOf }: Finder): Bounds {
  const step = Math.max(1, count / 4096);
  const cap = Math.min(count, 4096);
  const axes = [new Float32Array(cap), new Float32Array(cap), new Float32Array(cap)];
  let taken = 0;
  for (let at = 0; at < count && taken < cap; at += step) {
    // Above about 0.14
    const opacity = floatToHalf(opacityOf(Math.floor(at)));
    if (opacity >= 0x8000 || opacity <= 0x307a) continue;
    const point = pointOf(Math.floor(at));
    if (!Number.isFinite(point[0] + point[1] + point[2])) continue;
    for (let k = 0; k < 3; k++) axes[k]![taken] = point[k]!;
    taken++;
  }
  const sorted = axes.map((axis) => axis.subarray(0, taken));
  for (const axis of sorted) axis.sort();
  const at = (k: number, fraction: number) => {
    const i = fraction * (taken - 1);
    return sorted[k]![fraction < 0.5 ? Math.floor(i) : Math.ceil(i)]!;
  };
  if (taken >= 16) {
    const core: Bounds = {
      min: [at(0, 0.04), at(1, 0.04), at(2, 0.04)],
      max: [at(0, 0.96), at(1, 0.96), at(2, 0.96)],
    };
    if (core.max.some((high, k) => high > core.min[k]!)) return core;
  }
  const min = [Infinity, Infinity, Infinity] as [number, number, number];
  const max = [-Infinity, -Infinity, -Infinity] as [number, number, number];
  for (let i = 0; i < count; i++) {
    const point = pointOf(i);
    const finite = Number.isFinite(point[0] + point[1] + point[2]);
    for (let k = 0; k < 3; k++) {
      const value = finite ? Math.fround(point[k]!) : 0;
      min[k] = Math.min(min[k]!, value);
      max[k] = Math.max(max[k]!, value);
    }
  }
  return { min, max };
}

/**
 * The row of each splat along a Morton curve, so that each run of neighbours in memory is one in
 * space. Its cells are fine around the framed middle and grow outwards, for captures strewn to the
 * horizon.
 */
function alongCurve(count: number, { pointOf }: Finder, { min, max }: Bounds) {
  const half = Math.max(1e-6, ...max.map((high, k) => (high - min[k]!) / 2));
  // A coordinate's ten bits, two apart, to interleave with the other axes
  const spread = Uint32Array.from({ length: 1024 }, (_, cell) => {
    let bits = 0;
    for (let bit = 0; bit < 10; bit++) bits |= ((cell >>> bit) & 1) << (bit * 3);
    return bits;
  });
  const keys = new Uint32Array(count);
  const [low, high] = [new Uint32Array(2 ** 15 + 1), new Uint32Array(2 ** 15 + 1)];
  for (let i = 0; i < count; i++) {
    const point = pointOf(i);
    let key = 0;
    for (let k = 0; k < 3; k++) {
      const at = (point[k]! - (min[k]! + max[k]!) / 2) / half;
      key |= spread[Math.floor((at / (1 + Math.abs(at)) + 1) * 511.99)]! << k;
    }
    keys[i] = key;
    low[(key & 0x7fff) + 1]!++;
    high[(key >>> 15) + 1]!++;
  }
  for (let v = 0; v < 2 ** 15; v++) {
    low[v + 1]! += low[v]!;
    high[v + 1]! += high[v]!;
  }
  const [byLow, rows] = [new Uint32Array(count), new Uint32Array(count)];
  for (let i = 0; i < count; i++) byLow[low[keys[i]! & 0x7fff]!++] = i;
  for (const i of byLow) rows[i] = high[keys[i]! >>> 15]!++;
  return rows;
}

const isGzip = (bytes: Uint8Array) => bytes[0] === 0x1f && bytes[1] === 0x8b && bytes[2] === 8;

/**
 * Collects splats into `PackedSplat` words, flipping `(x, y, z) -> (x, -y, -z)` for Y-down sources.
 * A splat with a value that isn't finite, as failed training leaves, becomes an invisible one.
 * `finder` finds splats ahead, to frame them and to give each its row, unless `keepOrder`.
 */
function packer(count: number, flip: boolean, finder: Finder, keepOrder = false) {
  const turned: Finder = {
    ...finder,
    pointOf(i) {
      const [x, y, z] = finder.pointOf(i);
      return flip ? [x, -y, -z] : [x, y, z];
    },
  };
  const bounds = framingBounds(count, turned);
  const rows = keepOrder ? undefined : alongCurve(count, turned, bounds);
  const splats = new Uint32Array(count * 10);
  const f32 = new Float32Array(splats.buffer);
  return {
    /** Packs splat `i` and returns its row. */
    put(i: number, p: Vec, s: Vec, q: Vec, c: Vec, opacity: number) {
      const row = rows ? rows[i]! : i;
      const len = Math.hypot(q[0]!, q[1]!, q[2]!, q[3]!);
      const sum = p[0]! + p[1]! + p[2]! + s[0]! + s[1]! + s[2]! + c[0]! + c[1]! + c[2]!;
      if (!Number.isFinite(sum + len + opacity)) return row;
      let [x, y, z, w] =
        len < 1e-8 ? [0, 0, 0, 1] : [q[0]! / len, q[1]! / len, q[2]! / len, q[3]! / len];
      // 180° about X: `q_x * q`
      if (flip) [x, y, z, w] = [w!, -z!, y!, -x!];
      const o = row * 10;
      for (let k = 0; k < 3; k++) {
        f32[o + k] = flip && k > 0 ? -p[k]! : p[k]!;
        f32[o + 3 + k] = s[k]!;
      }
      splats[o + 6] = (snorm(x!) | (snorm(y!) << 16)) >>> 0;
      splats[o + 7] = (snorm(z!) | (snorm(w!) << 16)) >>> 0;
      splats[o + 8] = (floatToHalf(c[0]!) | (floatToHalf(c[1]!) << 16)) >>> 0;
      splats[o + 9] = (floatToHalf(c[2]!) | (floatToHalf(opacity) << 16)) >>> 0;
      return row;
    },
    data(degree: Degree, sh: Uint32Array | undefined, display: boolean, aa: boolean): Data {
      return {
        count,
        degree,
        bounds,
        source: { kind: 'packed', splats, ...(sh && { sh }), display, antialiased: aa },
      };
    },
  };
}

/** What the flip of `(y, z)` does to each channel of `coeffs` coefficients. */
const shSigns = (coeffs: number) =>
  Array.from({ length: coeffs * 3 }, (_, j) => SH_FLIP_YZ[Math.floor(j / 3)]!);
/** Inline SH bytes for `count` splats of `degree`, or none at degree 0. */
const shBytes = (count: number, degree: Degree) =>
  degree > 0 ? new Uint8Array(count * SH_WORDS[degree] * 4) : undefined;
const shWords = (bytes: Uint8Array | undefined) => bytes && new Uint32Array(bytes.buffer);

/** Runtime-independent UTF-8 decoder (works on Hermes workers without global `TextDecoder`). */
export function decodeUtf8(bytes: Uint8Array): string {
  if (typeof TextDecoder === 'function') return new TextDecoder().decode(bytes);
  let out = '';
  for (let i = 0; i < bytes.byteLength;) {
    const b0 = bytes[i++]!;
    const next = () => bytes[i++]! & 0x3f;
    if (b0 < 0x80) {
      out += String.fromCharCode(b0);
    } else if ((b0 & 0xe0) === 0xc0 && i < bytes.byteLength) {
      out += String.fromCharCode(((b0 & 0x1f) << 6) | next());
    } else if ((b0 & 0xf0) === 0xe0 && i + 1 < bytes.byteLength) {
      out += String.fromCharCode(((b0 & 0x0f) << 12) | (next() << 6) | next());
    } else if ((b0 & 0xf8) === 0xf0 && i + 2 < bytes.byteLength) {
      const u = (((b0 & 0x07) << 18) | (next() << 12) | (next() << 6) | next()) - 0x10000;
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
  if (maxCount !== undefined && (!Number.isInteger(maxCount) || maxCount < 1)) {
    throw new RangeError(`splats: maxCount must be a positive integer, got ${maxCount}.`);
  }
  return Math.min(sourceCount, maxCount ?? sourceCount);
}

/**
 * Packs CPU columnar arrays into opaque linear `Data` for `splats.create`.
 * @param columns typed arrays of positions, scales, rotations, opacities and linear colours
 * @returns opaque `Data` ready for `create`
 */
export function data(columns: Columns): Data {
  const { positions, scales, rotations, colors, opacities, sh } = columns;
  const count = opacities.length;
  if (count < 1) throw new RangeError('splats.data: opacities must contain at least one splat.');
  const coeffs = sh?.length ? sh.length / (count * 3) : 0;
  const degree = SH_COEFFS.indexOf(coeffs as 0) as Degree;
  if (degree < 0) {
    throw new RangeError(
      `splats: expected 0, 3, 8 or 15 SH coefficients per splat, got ${coeffs}.`,
    );
  }
  const out = packer(
    count,
    false,
    {
      pointOf: (i) => [positions[i * 3]!, positions[i * 3 + 1]!, positions[i * 3 + 2]!],
      opacityOf: (i) => opacities[i]!,
    },
    true,
  );
  for (let i = 0; i < count; i++) {
    const [p3, p4] = [i * 3, i * 4];
    out.put(
      i,
      positions.subarray(p3, p3 + 3),
      scales.subarray(p3, p3 + 3),
      rotations.subarray(p4, p4 + 4),
      colors.subarray(p3, p3 + 3),
      opacities[i]!,
    );
  }
  const bytes = shBytes(count, degree);
  if (bytes) {
    const stride = SH_WORDS[degree] * 4;
    for (let i = 0; i < count; i++) {
      for (let j = 0; j < coeffs * 3; j++)
        bytes[i * stride + j] = quantizeSh(sh![i * coeffs * 3 + j]!);
    }
  }
  return out.data(degree, shWords(bytes), false, columns.antialiased ?? false);
}

const PLY_SIZES: Record<string, number | undefined> = /* @__PURE__ */ Object.fromEntries(
  ['char int8 uchar uint8', 'short int16 ushort uint16', 'int int32 uint uint32 float float32']
    .concat('double float64')
    .flatMap((names, i) => names.split(' ').map((name) => [name, 1 << i])),
);

function readPly(bytes: Uint8Array, options: ReadOptions): Data {
  // One character per byte, so that text in a comment never shifts where the data starts
  const headText = Array.from(bytes.subarray(0, 65_536), (b) => String.fromCharCode(b)).join('');
  const end = /^end_header\r?\n/m.exec(headText);
  if (!end) throw new Error('splats.read: PLY header missing end_header.');
  const headerEnd = end.index + end[0].length;

  let binary = false;
  let inVertex = false;
  let vertexCount: number | undefined;
  let stride = 0;
  let antialiased = false;
  const offsets = new Map<string, number>();
  const kinds = new Map<string, string>();
  for (const raw of headText.slice(0, end.index).split(/\r?\n/).slice(1)) {
    const line = raw.trim();
    if (line.startsWith('comment')) {
      antialiased ||= /postshot\.anti_aliasing\s*=\s*1|SplatRenderMode:\s*mip/i.test(line);
      continue;
    }
    const [word, kind, name] = line.split(/\s+/);
    if (word === 'format') {
      if (kind !== 'binary_little_endian') {
        throw new Error('splats.read: only binary_little_endian PLY is supported.');
      }
      binary = true;
    } else if (word === 'element') {
      if (kind !== 'vertex' && vertexCount === undefined && Number(name) > 0) {
        throw new Error(`splats.read: PLY element '${kind}' before 'vertex' is unsupported.`);
      }
      inVertex = kind === 'vertex';
      if (inVertex) vertexCount = Number(name);
    } else if (word === 'property' && inVertex) {
      const size = PLY_SIZES[kind!];
      if (!size) throw new Error(`splats.read: unsupported PLY vertex property type '${kind}'.`);
      offsets.set(name!, stride);
      kinds.set(name!, kind!);
      stride += size;
    }
  }
  if (
    !binary ||
    !Number.isInteger(vertexCount) ||
    vertexCount! < 1 ||
    headerEnd + vertexCount! * stride > bytes.byteLength
  ) {
    throw new RangeError('splats.read: invalid or truncated PLY payload.');
  }

  const req = (name: string) => {
    const off = offsets.get(name);
    if (off === undefined) throw new Error(`splats.read: PLY missing property '${name}'.`);
    if (kinds.get(name) !== 'float' && kinds.get(name) !== 'float32') {
      throw new Error(
        `splats.read: PLY property '${name}' must be float, got '${kinds.get(name)}'.`,
      );
    }
    return off;
  };
  const fields = (...names: string[]) => names.map(req);
  const [px, py, pz, dc0, dc1, dc2, sc0, sc1, sc2, r0, r1, r2, r3] = fields(
    'x',
    'y',
    'z',
    'f_dc_0',
    'f_dc_1',
    'f_dc_2',
    'scale_0',
    'scale_1',
    'scale_2',
    'rot_0',
    'rot_1',
    'rot_2',
    'rot_3',
  ) as number[];
  const linear = offsets.has('opacity_linear');
  const op = req(linear ? 'opacity_linear' : 'opacity');

  let rest = 0;
  while (offsets.has(`f_rest_${rest}`)) rest++;
  const sourceCoeffs = Math.floor(rest / 3);
  const sourceDegree = sourceCoeffs >= 15 ? 3 : sourceCoeffs >= 8 ? 2 : sourceCoeffs >= 3 ? 1 : 0;
  const degree = capped(sourceDegree, options.degree);
  const keep = SH_COEFFS[degree];
  const signs = shSigns(keep);
  const restOffsets = Array.from({ length: keep }, (_, k) =>
    fields(`f_rest_${k}`, `f_rest_${sourceCoeffs + k}`, `f_rest_${sourceCoeffs * 2 + k}`),
  ).flat();

  const sourceCount = vertexCount!;
  const count = clampCount(sourceCount, options.maxCount);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const baseOf = (i: number) => headerEnd + Math.floor((i * sourceCount) / count) * stride;
  const opacityAt = (at: number) => {
    const value = view.getFloat32(at, true);
    return linear ? value : sigmoid(value);
  };
  const out = packer(count, true, {
    pointOf(i) {
      const base = baseOf(i);
      const f = (off: number) => view.getFloat32(base + off, true);
      return [f(px), f(py), f(pz)];
    },
    opacityOf: (i) => opacityAt(baseOf(i) + op),
  });
  const sh = shBytes(count, degree);
  const shStride = SH_WORDS[degree] * 4;
  for (let i = 0; i < count; i++) {
    const base = baseOf(i);
    const f = (off: number) => view.getFloat32(base + off, true);
    const row = out.put(
      i,
      [f(px), f(py), f(pz)],
      [Math.exp(f(sc0)), Math.exp(f(sc1)), Math.exp(f(sc2))],
      [f(r1), f(r2), f(r3), f(r0)],
      [0.5 + SH_C0 * f(dc0), 0.5 + SH_C0 * f(dc1), 0.5 + SH_C0 * f(dc2)],
      opacityAt(base + op),
    );
    if (!sh) continue;
    for (let j = 0; j < keep * 3; j++) {
      sh[row * shStride + j] = quantizeSh(f(restOffsets[j]!) * signs[j]!);
    }
  }
  return out.data(degree, shWords(sh), true, antialiased);
}

function readSplat(bytes: Uint8Array, options: ReadOptions): Data {
  const sourceCount = bytes.byteLength / 32;
  const count = clampCount(sourceCount, options.maxCount);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const baseOf = (i: number) => Math.floor((i * sourceCount) / count) * 32;
  const out = packer(count, true, {
    pointOf(i) {
      const f = (at: number) => view.getFloat32(baseOf(i) + at, true);
      return [f(0), f(4), f(8)];
    },
    opacityOf: (i) => bytes[baseOf(i) + 27]! / 255,
  });
  for (let i = 0; i < count; i++) {
    const base = baseOf(i);
    const f = (at: number) => view.getFloat32(base + at, true);
    const b = (at: number) => bytes[base + at]!;
    const q = (at: number) => (b(at) - 128) / 128;
    out.put(
      i,
      [f(0), f(4), f(8)],
      [Math.max(f(12), 1e-6), Math.max(f(16), 1e-6), Math.max(f(20), 1e-6)],
      [q(29), q(30), q(31), q(28)],
      [b(24) / 255, b(25) / 255, b(26) / 255],
      b(27) / 255,
    );
  }
  return out.data(0, undefined, true, false);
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
  const stream = new Blob([part]).stream().pipeThrough(new DecompressionStream(format));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function readSpz(bytes: Uint8Array, options: ReadOptions): Promise<Data> {
  const raw = isGzip(bytes) ? await decompress(bytes, 'gzip') : bytes;
  if (raw.byteLength < 16) throw new RangeError('splats.read: SPZ header is truncated.');
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  if (view.getUint32(0, true) !== SPZ_MAGIC) {
    throw new Error('splats.read: unexpected SPZ magic, expected NGSP.');
  }
  const version = view.getUint32(4, true);
  if (version !== 2 && version !== 3) {
    throw new Error(`splats.read: SPZ version ${version} unsupported (v2 and v3 supported).`);
  }
  const points = view.getUint32(8, true);
  const [sourceDegree, fractionalBits] = [raw[12]!, raw[13]!];
  if (sourceDegree > 4 || fractionalBits > 24) {
    throw new RangeError(
      `splats.read: SPZ degree ${sourceDegree} or ${fractionalBits} bits too high.`,
    );
  }
  const sourceBytes = SH_BAND_COEFFS[sourceDegree as 0 | 1 | 2 | 3 | 4] * 3;
  const degree = capped(Math.min(sourceDegree, 3) as Degree, options.degree);
  const keepBytes = SH_COEFFS[degree] * 3;
  const signs = shSigns(SH_COEFFS[degree]);
  const count = clampCount(points, options.maxCount);

  const alphaOff = 16 + points * 9;
  const colorOff = alphaOff + points;
  const scaleOff = colorOff + points * 3;
  const rotOff = scaleOff + points * 3;
  const rotStride = version === 3 ? 4 : 3;
  const shOff = rotOff + points * rotStride;
  if (raw.byteLength < shOff + points * sourceBytes) {
    throw new RangeError('splats.read: SPZ payload is truncated.');
  }

  let axes = SPZ_RUB;
  if (raw[14]! & 2) {
    // Records of a type, a byte length and a payload
    let at = shOff + points * sourceBytes;
    for (; at + 12 <= raw.byteLength; at += 8 + view.getUint32(at + 4, true)) {
      if (view.getUint32(at, true) === SPZ_AXES) axes = view.getUint32(at + 8, true) || SPZ_RUB;
    }
  }
  if (axes !== SPZ_RUB && axes !== SPZ_RDF) {
    throw new Error(
      `splats.read: SPZ coordinate system ${axes} unsupported (RUB and RDF supported).`,
    );
  }

  const flip = axes === SPZ_RDF;
  const posScale = 1 / (1 << fractionalBits);
  const read24 = (at: number) => {
    const v = raw[at]! | (raw[at + 1]! << 8) | (raw[at + 2]! << 16);
    return (v & 0x800000 ? v | ~0xffffff : v) * posScale;
  };
  const sourceOf = (i: number) => Math.floor((i * points) / count);
  const out = packer(count, flip, {
    pointOf(i) {
      const p = 16 + sourceOf(i) * 9;
      return [read24(p), read24(p + 3), read24(p + 6)];
    },
    opacityOf: (i) => raw[alphaOff + sourceOf(i)]! / 255,
  });
  const sh = shBytes(count, degree);
  const shStride = SH_WORDS[degree] * 4;
  const color = (at: number) => 0.5 + SH_C0 * ((raw[at]! / 255 - 0.5) / 0.15);
  const scale = (at: number) => Math.exp(raw[at]! / 16 - 10);
  for (let i = 0; i < count; i++) {
    const src = sourceOf(i);
    const [p, c, s] = [16 + src * 9, colorOff + src * 3, scaleOff + src * 3];
    const q = [0, 0, 0, 0];
    if (version === 3) {
      // Smallest three: 2-bit index of the largest component, then 9-bit magnitudes and signs
      let comp = view.getUint32(rotOff + src * 4, true);
      const largest = comp >>> 30;
      let sumSq = 0;
      for (let k = 3; k >= 0; k--) {
        if (k === largest) continue;
        const mag = ((comp & 511) / 511) * Math.SQRT1_2;
        q[k] = comp & 512 ? -mag : mag;
        sumSq += mag * mag;
        comp >>>= 10;
      }
      q[largest] = Math.sqrt(Math.max(0, 1 - sumSq));
    } else {
      const r = rotOff + src * 3;
      for (let k = 0; k < 3; k++) q[k] = raw[r + k]! / 127.5 - 1;
      q[3] = Math.sqrt(Math.max(0, 1 - q[0]! ** 2 - q[1]! ** 2 - q[2]! ** 2));
    }
    const row = out.put(
      i,
      [read24(p), read24(p + 3), read24(p + 6)],
      [scale(s), scale(s + 1), scale(s + 2)],
      q,
      [color(c), color(c + 1), color(c + 2)],
      raw[alphaOff + src]! / 255,
    );
    if (!sh) continue;
    for (let j = 0; j < keepBytes; j++) {
      const value = (raw[shOff + src * sourceBytes + j]! - 128) / 128;
      sh[row * shStride + j] = quantizeSh(flip ? value * signs[j]! : value);
    }
  }
  return out.data(degree, shWords(sh), true, (raw[14]! & 1) !== 0);
}

const book = (codes?: readonly number[]) => Array.isArray(codes) && codes.length >= 256;

/** Validates SOG v2/v3 metadata and decoded planes; shared by `readSog` and `stream`. */
export function validateSog(
  meta: SogMeta,
  pictures: SogPictures,
  requestedDegree: Degree | undefined,
  caller = 'splats.readSog',
): { readonly sourceBands: 0 | 1 | 2 | 3 | 4; readonly degree: Degree } {
  const check = (ok: unknown, message: string) => {
    if (!ok) throw new RangeError(`${caller}: ${message}`);
  };
  check(
    meta.version === 2 || meta.version === 3,
    `expected SOG version 2 or 3, got ${meta.version}.`,
  );
  check(meta.count >= 1 && meta.count % 1 === 0, 'SOG count must be a positive integer.');
  check(meta.means?.mins?.length >= 3 && meta.means.maxs?.length >= 3, 'SOG means need 3 axes.');
  check(book(meta.scales?.codebook) && book(meta.sh0?.codebook), 'SOG needs 256-entry codebooks.');

  const { width, height } = pictures.meansL;
  check(
    width * height >= meta.count,
    `means_l (${width}×${height}) holds fewer texels than count.`,
  );
  for (const [name, pic] of Object.entries(pictures) as [string, images.Picture][]) {
    if (name !== 'shN')
      check(pic.width === width && pic.height === height, `${name} size ≠ means_l.`);
  }

  const bands = meta.shN ? meta.shN.bands : 0;
  check([0, 1, 2, 3, 4].includes(bands), `shN.bands must be 1–4, got ${bands}.`);
  const sourceBands = bands as 0 | 1 | 2 | 3 | 4;
  const degree = capped(Math.min(sourceBands, 3) as Degree, requestedDegree);
  if (degree > 0) {
    const { shN } = meta;
    check(shN && pictures.shN, 'shN metadata requires `pictures.shN` ({ labels, centroids }).');
    const { count } = shN!;
    check(count >= 1 && count % 1 === 0 && book(shN!.codebook), 'invalid shN palette.');
    const { labels, centroids } = pictures.shN!;
    check(labels.width === width && labels.height === height, 'shN.labels does not match means_l.');
    const [w, h] = [Math.min(count, 64) * SH_BAND_COEFFS[sourceBands], Math.ceil(count / 64)];
    check(
      centroids.width >= w && centroids.height >= h,
      `shN.centroids is smaller than ${w}×${h}.`,
    );
  }
  return { sourceBands, degree };
}

/**
 * Validates SOG v2/v3 metadata and decoded texture planes into opaque Y-up `Data` for `create`.
 * @param meta parsed SOG `meta.json`
 * @param pictures decoded WebP planes matching `meta`
 * @returns opaque `Data` ready for `create`
 */
export function readSog(meta: SogMeta, pictures: SogPictures, options: ReadSogOptions = {}): Data {
  const { sourceBands, degree } = validateSog(meta, pictures, options.degree);
  const [mins, maxs] = [meta.means.mins.map(unlog), meta.means.maxs.map(unlog)];
  const antialiased = meta.model === 'antialiased';
  return {
    count: clampCount(meta.count, options.maxCount),
    degree,
    bounds: { min: [mins[0]!, -maxs[1]!, -maxs[2]!], max: [maxs[0]!, -mins[1]!, -mins[2]!] },
    source: { kind: 'sog', sourceBands, antialiased, meta, pictures },
  };
}

/** Reads a ZIP archive via its central directory (supports stored & raw-deflate entries). */
export function unzip(bytes: Uint8Array): Map<string, () => Promise<Uint8Array>> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u16 = (at: number) => view.getUint16(at, true);
  const u32 = (at: number) => view.getUint32(at, true);
  let end = bytes.byteLength - 22;
  const last = Math.max(0, end - 0xffff);
  while (end >= last && u32(end) !== 0x06054b50) end--;
  if (end < last) throw new Error('splats.read: .sog archive has no ZIP end record.');
  const files = new Map<string, () => Promise<Uint8Array>>();
  for (let n = 0, at = u32(end + 16); n < u16(end + 10); n++) {
    if (at + 46 > bytes.byteLength || u32(at) !== 0x02014b50) {
      throw new Error('splats.read: damaged ZIP central directory.');
    }
    const [method, packed, nameLen] = [u16(at + 10), u32(at + 20), u16(at + 28)];
    const local = u32(at + 42);
    const name = decodeUtf8(bytes.subarray(at + 46, at + 46 + nameLen));
    at += 46 + nameLen + u16(at + 30) + u16(at + 32);
    const start = local + 30 + u16(local + 26) + u16(local + 28);
    const body = bytes.subarray(start, start + packed);
    files.set(name, async () => {
      if (method === 0) return body;
      if (method === 8) return decompress(body, 'deflate-raw');
      throw new Error(`splats.read: unsupported ZIP method ${method}.`);
    });
  }
  return files;
}

/** Opens a `.sog` archive: its parsed `meta.json` and a reader for the files beside it. */
export async function openSog(bytes: Uint8Array, name: string) {
  const files = unzip(bytes);
  const [path, entry] =
    [...files].find(([p]) => p === 'meta.json' || p.endsWith('/meta.json')) ?? [];
  if (!entry) throw new Error(`${name} lacks meta.json.`);
  const prefix = path!.slice(0, -'meta.json'.length);
  return {
    meta: JSON.parse(decodeUtf8(await entry())) as SogMeta,
    read(file: string) {
      const found = files.get(`${prefix}${file}`) ?? files.get(file);
      if (!found) throw new Error(`${name} lacks ${file}.`);
      return found();
    },
  };
}

const closePicture = (pic: images.Picture | undefined) => {
  if (pic && 'close' in pic && typeof pic.close === 'function') pic.close();
};

/** Closes every decoded plane that holds a bitmap. */
export function closePictures({ shN, ...planes }: SogPictures) {
  [...Object.values(planes), shN?.labels, shN?.centroids].forEach(closePicture);
}

/**
 * Closes the bitmaps a SOG capture was decoded into, which a browser otherwise frees late. Call it
 * once `create` has made every cloud you want from it. Other captures hold none.
 * @param capture the `Data` from `read` or `readSog`
 * @returns nothing
 */
export function close(capture: Data): void {
  if (capture.source.kind === 'sog') closePictures(capture.source.pictures);
}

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
  const shN = meta.shN && degree !== 0 ? meta.shN : undefined;
  const settled = await Promise.allSettled(
    [
      meta.means?.files?.[0] ?? 'means_l.webp',
      meta.means?.files?.[1] ?? 'means_u.webp',
      meta.quats?.files?.[0] ?? 'quats.webp',
      meta.scales?.files?.[0] ?? 'scales.webp',
      meta.sh0?.files?.[0] ?? 'sh0.webp',
      ...(shN ? [shN.files?.[0] ?? 'shN_centroids.webp', shN.files?.[1] ?? 'shN_labels.webp'] : []),
    ].map(async (name) => {
      const img = { bytes: await readFile(name), mimeType: 'image/webp' };
      return decode ? decode(img) : images.decodeBitmap(img);
    }),
  );
  const pics = settled.map((r) => (r.status === 'fulfilled' ? r.value : undefined));
  const failed = settled.find((r) => r.status === 'rejected');
  if (failed) {
    pics.forEach(closePicture);
    throw failed.reason;
  }
  const [meansL, meansU, quats, scales, sh0, centroids, labels] = pics as images.Picture[];
  return {
    meansL: meansL!,
    meansU: meansU!,
    quats: quats!,
    scales: scales!,
    sh0: sh0!,
    ...(centroids && labels && { shN: { centroids, labels } }),
  };
}

async function readSogZip(bytes: Uint8Array, options: ReadOptions): Promise<Data> {
  const archive = await openSog(bytes, 'splats.read: .sog archive');
  const { meta } = archive;
  if (meta.version !== 2 && meta.version !== 3) {
    throw new Error(`splats.read: expected SOG version 2 or 3, received ${meta.version}.`);
  }
  const pictures = await loadSogUnit(meta, archive.read, options.degree, options.decode);
  try {
    return readSog(meta, pictures, options);
  } catch (error) {
    closePictures(pictures);
    throw error;
  }
}

/**
 * Decodes a binary splat capture (`.ply`, `.spz`, `.sog` v2/v3, or legacy 32-byte `.splat`).
 * @param source raw file bytes to sniff and decode
 * @returns opaque Y-up display-encoded `Data`
 */
export async function read(source: Uint8Array, options: ReadOptions = {}): Promise<Data> {
  const magic =
    source.byteLength >= 4 && new DataView(source.buffer, source.byteOffset).getUint32(0, true);
  if (decodeUtf8(source.subarray(0, 3)) === 'ply' && (source[3] === 0x0a || source[3] === 0x0d)) {
    return readPly(source, options);
  }
  if (isGzip(source) || magic === SPZ_MAGIC) return readSpz(source, options);
  if (magic === ZIP_LOCAL) return readSogZip(source, options);
  if (source.byteLength > 0 && source.byteLength % 32 === 0) {
    const view = new DataView(source.buffer, source.byteOffset, 24);
    const f = (at: number) => view.getFloat32(at, true);
    if ([0, 4, 8].every((at) => Number.isFinite(f(at))) && [12, 16, 20].every((at) => f(at) >= 0)) {
      return readSplat(source, options);
    }
  }
  throw new Error('splats.read: unrecognized capture format (expected PLY, SPZ, .sog or .splat).');
}

// Manifest bounds are in PLY/SOG Y-down coordinates; flip Y and Z to match decoded splats
const flipped = ({ min, max }: LodNode['bound']): Bounds => ({
  min: [min[0]!, -max[1]!, -max[2]!],
  max: [max[0]!, -min[1]!, -min[2]!],
});
const finite3 = (b?: readonly number[]) =>
  b && b.length >= 3 && b.slice(0, 3).every(Number.isFinite);

/**
 * Validates a PlayCanvas streamed SOG (`lod-meta.json`) manifest and pairs it with `load`.
 * @param meta parsed `lod-meta.json` manifest
 * @param load async loader fetching chunk files by relative path
 * @returns opaque `Lod` descriptor for `stream`
 */
export function readLod(meta: LodMeta, load: Load, options: ReadLodOptions = {}): Lod {
  if (!meta.tree || !Array.isArray(meta.filenames) || meta.lodLevels < 1) {
    throw new Error('splats.readLod: invalid lod-meta.json manifest.');
  }
  const degree: Degree = options.degree ?? 1;
  const leaves: LodLeaf[] = [];
  const coarsestFiles = new Set<number>();
  const walk = (node: LodNode) => {
    if (node.children?.length) return node.children.forEach(walk);
    if (!node.lods) return;
    const lods = Array.from({ length: meta.lodLevels }, (_, level) => {
      const ref = node.lods![String(level)];
      if (!ref || ref.count <= 0) return undefined;
      const { file, offset, count } = ref;
      const ok = [file, offset, count].every(Number.isInteger) && file >= 0 && offset >= 0;
      if (!ok || file >= meta.filenames.length) {
        throw new RangeError(`splats.readLod: invalid LOD range ${JSON.stringify(ref)}.`);
      }
      return ref;
    });
    let coarsest = lods.length - 1;
    while (coarsest >= 0 && !lods[coarsest]) coarsest--;
    if (coarsest < 0) return;
    coarsestFiles.add(lods[coarsest]!.file);
    if (!finite3(node.bound?.min) || !finite3(node.bound?.max)) {
      throw new RangeError('splats.readLod: leaf node has invalid bound.');
    }
    const { min, max } = flipped(node.bound);
    const center = min.map((low, k) => (low + max[k]!) * 0.5) as [number, number, number];
    const radius = Math.hypot(...max.map((high, k) => high - min[k]!)) * 0.5;
    leaves.push({ min, max, center, radius, lods, coarsest });
  };
  walk(meta.tree);
  if (leaves.length === 0)
    throw new Error('splats.readLod: manifest tree has no renderable leaves.');

  return {
    count:
      meta.counts?.[0] ?? meta.count ?? leaves.reduce((s, l) => s + (l.lods[0]?.count ?? 0), 0),
    degree,
    levels: meta.lodLevels,
    bounds: flipped(meta.tree.bound),
    [LOD]: {
      meta,
      load,
      degree,
      ...(options.decode && { decode: options.decode }),
      antialiased: meta.model === 'antialiased',
      leaves,
      coarsestFiles: [...coarsestFiles],
    },
  };
}

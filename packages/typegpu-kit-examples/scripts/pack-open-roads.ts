// Packs the open roads' models from Kenney's CC0 packs into src/open-roads/models/kit.glb:
//
//   node packages/typegpu-kit-examples/scripts/pack-open-roads.ts <kenney>
//
// <kenney> is the "3D assets" folder of Kenney's Game Assets All-in-1. Each model is a root node
// named for it. The ground tiles keep their uvs, which name a swatch the scene colours itself. The
// other packs paint from textures of their own, so those models have each vertex's colour instead,
// are scaled to the tiles and stand centred on the ground.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import sharp from 'sharp';
import { GROUNDS, MODELS, PLANTS } from '../src/open-roads/tiles.ts';

const [kenney] = process.argv.slice(2);
if (!kenney) throw new Error('Usage: pack-open-roads.ts <kenney>');
const out = path.resolve(import.meta.dirname, '../src/open-roads/models/kit.glb');

interface Source {
  readonly kit: string;
  readonly file: string;
  readonly scale: number;
}
const from = (kit: string, scale: number, files: Record<string, string>) =>
  Object.entries(files).map(([name, file]): [string, Source] => [name, { kit, file, scale }]);

const CITY = 0.72;
const SOURCES = new Map<string, Source>([
  ...from('City Kit - Suburban', CITY, {
    'house-a': 'building-type-a',
    'house-c': 'building-type-c',
    'house-h': 'building-type-h',
    'house-j': 'building-type-j',
    'house-l': 'building-type-l',
    'house-p': 'building-type-p',
  }),
  ...from('City Kit - Commercial', CITY, {
    'shop-a': 'building-a',
    'shop-b': 'building-b',
    'shop-c': 'building-c',
    'shop-d': 'building-d',
    'shop-f': 'building-f',
    'shop-h': 'building-h',
    'tower-m': 'building-m',
    'tower-a': 'building-skyscraper-a',
    'tower-c': 'building-skyscraper-c',
  }),
  ...from('City Kit - Industrial', CITY, {
    'works-h': 'building-h',
    'works-j': 'building-j',
    'works-n': 'building-n',
    windmill: 'windmill',
  }),
  ...from('City Kit - Roads', 0.9, { lamp: 'light-curved' }),
  ...from('Mini Forest', 0.42, { tent: 'tent' }),
  ...from('Nature Kit', 0.46, {
    cactus: 'cactus_short',
    'cactus-tall': 'cactus_tall',
    palm: 'tree_palm',
    'palm-short': 'tree_palmShort',
  }),
  ...from('Watercraft Pack', 0.12, { sloop: 'boat-sail-a', ketch: 'boat-sail-b' }),
  ...from('Car Kit', 0.112, {
    sedan: 'sedan',
    suv: 'suv',
    taxi: 'taxi',
    van: 'van',
    truck: 'truck',
    delivery: 'delivery',
    police: 'police',
    hatchback: 'hatchback-sports',
  }),
]);
/** Where a kit keeps its GLBs, when not in `GLB format`. */
const FOLDERS = new Map([['Nature Kit', 'GLTF format']]);
/** The lamp stands at its origin, with its arm out to one side. */
const ORIGINS = new Set(['lamp']);

interface Json {
  readonly accessors: {
    readonly bufferView: number;
    readonly byteOffset?: number;
    readonly componentType: number;
    readonly count: number;
    readonly type: string;
  }[];
  readonly bufferViews: { readonly byteOffset?: number; readonly byteStride?: number }[];
  readonly images?: { readonly uri?: string }[];
  readonly textures?: { readonly source: number }[];
  readonly materials?: {
    readonly pbrMetallicRoughness?: {
      readonly baseColorFactor?: readonly number[];
      readonly baseColorTexture?: { readonly index: number };
    };
  }[];
  readonly meshes: {
    readonly primitives: {
      readonly attributes: Record<string, number>;
      readonly indices: number;
      readonly material?: number;
    }[];
  }[];
  readonly nodes: {
    readonly mesh?: number;
    readonly children?: number[];
    readonly translation?: readonly number[];
    readonly rotation?: readonly number[];
    readonly scale?: readonly number[];
    readonly matrix?: readonly number[];
  }[];
  readonly scenes: { readonly nodes: number[] }[];
}

const ARRAYS = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const WIDTHS: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };

/** One accessor's values, tightly packed. */
function read(json: Json, bin: Buffer, index: number) {
  const { bufferView, byteOffset = 0, componentType, count, type } = json.accessors[index]!;
  const { byteOffset: start = 0, byteStride } = json.bufferViews[bufferView]!;
  const Typed = ARRAYS[componentType as keyof typeof ARRAYS];
  const width = WIDTHS[type]!;
  const stride = byteStride ?? width * Typed.BYTES_PER_ELEMENT;
  const values: number[] = [];
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < width; k++) {
      const at = start + byteOffset + i * stride + k * Typed.BYTES_PER_ELEMENT;
      if (Typed === Float32Array) values.push(bin.readFloatLE(at));
      else values.push(bin.readUIntLE(at, Typed.BYTES_PER_ELEMENT));
    }
  }
  return values;
}

type Matrix = readonly number[];
const IDENTITY: Matrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const multiply = (a: Matrix, b: Matrix): Matrix =>
  Array.from({ length: 16 }, (_, i) => {
    const row = i % 4;
    const column = i - row;
    return [0, 1, 2, 3].reduce((sum, k) => sum + a[row + k * 4]! * b[column + k]!, 0);
  });
function matrixOf(node: Json['nodes'][number]): Matrix {
  if (node.matrix) return node.matrix;
  const [x, y, z, w] = (node.rotation ?? [0, 0, 0, 1]) as [number, number, number, number];
  const [sx, sy, sz] = (node.scale ?? [1, 1, 1]) as [number, number, number];
  const [tx, ty, tz] = (node.translation ?? [0, 0, 0]) as [number, number, number];
  return [
    ...[1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)].map((v) => v * sx),
    0,
    ...[2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)].map((v) => v * sy),
    0,
    ...[2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)].map((v) => v * sz),
    0,
    tx,
    ty,
    tz,
    1,
  ];
}

interface Image {
  readonly data: Buffer;
  readonly width: number;
  readonly height: number;
}
const images = new Map<string, Promise<Image>>();
const imageOf = (file: string) => {
  const known = images.get(file);
  if (known) return known;
  const loading = sharp(file)
    .toColourspace('srgb')
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true })
    .then(({ data, info }) => ({ data, width: info.width, height: info.height }));
  images.set(file, loading);
  return loading;
};
const linear = (byte: number) => {
  const c = byte / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
};

interface Vertex {
  readonly position: readonly number[];
  readonly normal: readonly number[];
  readonly uv: readonly number[];
  readonly color: readonly number[];
}

/** The texel a texture coordinate falls in. */
const texel = (along: number, size: number) =>
  Math.min(size - 1, Math.floor((along - Math.floor(along)) * size));

/** Every triangle of a model in one list, with its nodes' transforms applied. */
async function load(file: string): Promise<{ vertices: Vertex[]; indices: number[] }> {
  const bytes = readFileSync(file);
  const jsonLength = bytes.readUInt32LE(12);
  const json = JSON.parse(bytes.subarray(20, 20 + jsonLength).toString()) as Json;
  const bin = bytes.subarray(28 + jsonLength);
  const vertices: Vertex[] = [];
  const indices: number[] = [];

  const visit = async (index: number, above: Matrix) => {
    const node = json.nodes[index]!;
    const m = multiply(above, matrixOf(node));
    const turn = (v: readonly number[], w: number) =>
      [0, 1, 2].map((r) => m[r]! * v[0]! + m[r + 4]! * v[1]! + m[r + 8]! * v[2]! + m[r + 12]! * w);
    for (const { attributes, indices: list, material } of json.meshes[node.mesh ?? -1]
      ?.primitives ?? []) {
      const paint = json.materials?.[material ?? -1]?.pbrMetallicRoughness;
      const texture = paint?.baseColorTexture;
      const uri = texture && json.images?.[json.textures![texture.index]!.source]?.uri;
      const image = uri && (await imageOf(path.join(path.dirname(file), decodeURIComponent(uri))));
      const positions = read(json, bin, attributes.POSITION!);
      const normals = read(json, bin, attributes.NORMAL!);
      const uvs = read(json, bin, attributes.TEXCOORD_0!);
      const base = vertices.length;
      for (let i = 0; i < positions.length / 3; i++) {
        const normal = turn(normals.slice(i * 3, i * 3 + 3), 0);
        const length = Math.hypot(...normal) || 1;
        const uv = uvs.slice(i * 2, i * 2 + 2);
        let color: number[] = [...(paint?.baseColorFactor ?? [1, 1, 1])].slice(0, 3);
        if (image) {
          const at = (texel(uv[1]!, image.height) * image.width + texel(uv[0]!, image.width)) * 3;
          color = color.map((factor, k) => factor * linear(image.data[at + k]!));
        }
        vertices.push({
          position: turn(positions.slice(i * 3, i * 3 + 3), 1),
          normal: normal.map((v) => v / length),
          uv,
          color,
        });
      }
      for (const i of read(json, bin, list)) indices.push(base + i);
    }
    for (const child of node.children ?? []) await visit(child, m);
  };
  for (const node of json.scenes[0]!.nodes) await visit(node, IDENTITY);
  return { vertices, indices };
}

/** Scales a model to the tiles, and stands it on the ground with its middle at the origin. */
function placed(vertices: readonly Vertex[], scale: number, centred: boolean) {
  const span = (axis: number) => {
    const along = vertices.map(({ position }) => position[axis]!);
    return [Math.min(...along), Math.max(...along)] as const;
  };
  const [x, y, z] = [0, 1, 2].map(span);
  const middle = centred ? [(x![0] + x![1]) / 2, y![0], (z![0] + z![1]) / 2] : [0, y![0], 0];
  return vertices.map((vertex) => ({
    ...vertex,
    position: vertex.position.map((v, axis) => (v - middle[axis]!) * scale),
  }));
}

/**
 * The triangles of the tile pack that face out. It has every surface twice, once inside out, and
 * the volume of those is negative.
 */
function facingOut(vertices: readonly Vertex[], indices: readonly number[]) {
  const triangles = Array.from({ length: indices.length / 3 }, (_, t) =>
    indices.slice(t * 3, t * 3 + 3),
  );
  const places = triangles.map((corners) =>
    corners.map((i) => vertices[i]!.position.map((v) => v.toFixed(4)).join()),
  );
  const edges = new Map<string, number[]>();
  for (const [t, [a, b, c]] of places.entries()) {
    for (const edge of [`${a} ${b}`, `${b} ${c}`, `${c} ${a}`]) {
      edges.set(edge, [...(edges.get(edge) ?? []), t]);
    }
  }
  const volumeOf = (t: number) => {
    const [a, b, c] = triangles[t]!.map((i) => vertices[i]!.position as [number, number, number]);
    return [0, 1, 2].reduce((sum, axis) => {
      const [k, l] = [(axis + 1) % 3, (axis + 2) % 3];
      return sum + a![axis]! * (b![k]! * c![l]! - b![l]! * c![k]!);
    }, 0);
  };

  const kept: number[] = [];
  const left = new Set(triangles.keys());
  for (const first of left) {
    const surface = [first];
    left.delete(first);
    for (const t of surface) {
      const here = places[t]!;
      for (const [k, corner] of here.entries()) {
        const across = (edges.get(`${here[(k + 1) % 3]} ${corner}`) ?? []).filter(
          (other) => !places[other]!.every((place) => here.includes(place)),
        );
        if (across.length === 1 && left.delete(across[0]!)) surface.push(across[0]!);
      }
    }
    if (surface.reduce((sum, t) => sum + volumeOf(t), 0) > 0) kept.push(...surface);
  }
  return kept.toSorted((a, b) => a - b).flatMap((t) => triangles[t]!);
}

const doc = {
  asset: { version: '2.0', generator: 'open roads pack' },
  extensionsUsed: ['KHR_mesh_quantization'],
  extensionsRequired: ['KHR_mesh_quantization'],
  scene: 0,
  scenes: [{ nodes: [] as number[] }],
  nodes: [] as object[],
  meshes: [] as object[],
  materials: [{ pbrMetallicRoughness: { metallicFactor: 0 } }],
  accessors: [] as object[],
  bufferViews: [] as object[],
  buffers: [] as object[],
};
const chunks: Buffer[] = [];
let length = 0;

const COMPONENTS = new Map<unknown, number>([
  [Int8Array, 5120],
  [Uint16Array, 5123],
  [Float32Array, 5126],
]);

/** Appends an accessor of its own view, `stride` elements to each of its vertices. */
function append(
  values: Float32Array | Uint16Array | Int8Array,
  type: string,
  { stride = WIDTHS[type]!, normalized = false } = {},
) {
  const bytes = Buffer.from(values.buffer);
  const padded = Buffer.alloc(Math.ceil(bytes.length / 4) * 4);
  bytes.copy(padded);
  const width = WIDTHS[type]!;
  doc.bufferViews.push({
    buffer: 0,
    byteOffset: length,
    byteLength: bytes.length,
    ...(stride !== width && { byteStride: stride * values.BYTES_PER_ELEMENT }),
  });
  chunks.push(padded);
  length += padded.length;

  const bounds = (pick: (a: number, b: number) => number) =>
    Array.from({ length: width }, (_, k) => {
      let found = values[k]!;
      for (let i = k; i < values.length; i += stride) found = pick(found, values[i]!);
      return found;
    });
  doc.accessors.push({
    bufferView: doc.bufferViews.length - 1,
    componentType: COMPONENTS.get(values.constructor),
    count: values.length / stride,
    type,
    ...(normalized ? { normalized } : { min: bounds(Math.min), max: bounds(Math.max) }),
  });
  return doc.accessors.length - 1;
}

const native = new Set<string>([...GROUNDS, ...PLANTS].filter((name) => !SOURCES.has(name)));
for (const name of MODELS) {
  const source = SOURCES.get(name) ?? { kit: 'Road Block Kit', file: name, scale: 1 };
  if (!native.has(name) && !SOURCES.has(name)) throw new Error(`${name} has no source.`);
  const model = await load(
    path.join(
      kenney,
      source.kit,
      'Models',
      FOLDERS.get(source.kit) ?? 'GLB format',
      `${source.file}.glb`,
    ),
  );
  const vertices = native.has(name)
    ? model.vertices
    : placed(model.vertices, source.scale, !ORIGINS.has(name));
  const indices = native.has(name) ? facingOut(vertices, model.indices) : model.indices;

  // The packs repeat many vertices
  const kept: Vertex[] = [];
  const seen = new Map<string, number>();
  const remapped = indices.map((i) => {
    const vertex = vertices[i]!;
    const paint = native.has(name) ? vertex.uv : vertex.color;
    const key = [...vertex.position, ...vertex.normal, ...paint].map((v) => v.toFixed(4)).join();
    const known = seen.get(key);
    if (known !== undefined) return known;
    seen.set(key, kept.length);
    return kept.push(vertex) - 1;
  });
  if (kept.length > 0xffff) throw new Error(`${name} has ${kept.length} vertices.`);

  const normals = kept.flatMap(({ normal }) => [...normal.map((v) => Math.round(v * 127)), 0]);
  const colors = kept.flatMap(({ color }) => [...color.map((v) => Math.round(v * 0xffff)), 0xffff]);
  doc.meshes.push({
    name,
    primitives: [
      {
        attributes: {
          POSITION: append(Float32Array.from(kept.flatMap(({ position }) => position)), 'VEC3'),
          NORMAL: append(Int8Array.from(normals), 'VEC3', { stride: 4, normalized: true }),
          ...(native.has(name)
            ? { TEXCOORD_0: append(Float32Array.from(kept.flatMap(({ uv }) => uv)), 'VEC2') }
            : { COLOR_0: append(Uint16Array.from(colors), 'VEC4', { normalized: true }) }),
        },
        indices: append(Uint16Array.from(remapped), 'SCALAR'),
        material: 0,
      },
    ],
  });
  doc.nodes.push({ name, mesh: doc.meshes.length - 1 });
  doc.scenes[0]!.nodes.push(doc.nodes.length - 1);
}
doc.buffers.push({ byteLength: length });

const text = Buffer.from(JSON.stringify(doc));
const json = Buffer.concat([text, Buffer.alloc((4 - (text.length % 4)) % 4, 0x20)]);
const header = Buffer.alloc(20);
header.write('glTF', 0);
header.writeUInt32LE(2, 4);
header.writeUInt32LE(28 + json.length + length, 8);
header.writeUInt32LE(json.length, 12);
header.write('JSON', 16);
const binHeader = Buffer.alloc(8);
binHeader.writeUInt32LE(length, 0);
binHeader.write('BIN\0', 4);

mkdirSync(path.dirname(out), { recursive: true });
writeFileSync(out, Buffer.concat([header, json, binHeader, ...chunks]));
process.stdout.write(`kit.glb: ${MODELS.length} models, ${28 + json.length + length} bytes\n`);

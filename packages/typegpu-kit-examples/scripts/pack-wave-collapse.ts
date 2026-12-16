// Packs the wave collapse's tiles from Kenney's Road Block Kit (CC0) into models/tiles.glb:
//
//   node packages/typegpu-kit-examples/scripts/pack-wave-collapse.ts <kit>
//
// <kit> is the kit's "Models/GLB format" folder. Each model is a root node named for it. The kit's
// texture holds flat swatches, which the scene colours itself from each vertex's uv, so the file
// keeps positions, normals and uvs, and leaves the image and the tangents out.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { MODELS } from '../src/wave-collapse/tiles.ts';

const [kit] = process.argv.slice(2);
if (!kit) throw new Error('Usage: pack-wave-collapse.ts <kit>');
const out = path.resolve(import.meta.dirname, '../src/wave-collapse/models/tiles.glb');

interface Accessor {
  readonly bufferView: number;
  readonly byteOffset?: number;
  readonly componentType: number;
  readonly count: number;
  readonly type: string;
}
interface View {
  readonly byteOffset?: number;
  readonly byteLength: number;
  readonly byteStride?: number;
}
interface Primitive {
  readonly attributes: Record<string, number>;
  readonly indices: number;
}
interface Source {
  readonly accessors: Accessor[];
  readonly bufferViews: View[];
  readonly meshes: { readonly primitives: Primitive[] }[];
}

const ARRAYS = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const WIDTHS: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3 };

/** One accessor's values, tightly packed. */
function read(json: Source, bin: Buffer, index: number) {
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

const doc = {
  asset: { version: '2.0', generator: 'wave collapse pack' },
  scene: 0,
  scenes: [{ nodes: [] as number[] }],
  nodes: [] as object[],
  meshes: [] as object[],
  materials: [{ pbrMetallicRoughness: { metallicFactor: 0 }, doubleSided: false }],
  accessors: [] as object[],
  bufferViews: [] as object[],
  buffers: [] as object[],
};
const chunks: Buffer[] = [];
let length = 0;

/** Appends an accessor of its own view, padded to four bytes. */
function append(values: Float32Array | Uint16Array, type: string) {
  const bytes = Buffer.from(values.buffer);
  const padded = Buffer.alloc(Math.ceil(bytes.length / 4) * 4);
  bytes.copy(padded);
  doc.bufferViews.push({ buffer: 0, byteOffset: length, byteLength: bytes.length });
  chunks.push(padded);
  length += padded.length;

  const width = WIDTHS[type]!;
  const columns = Array.from({ length: width }, (_, k) =>
    Array.from(values).filter((_value, i) => i % width === k),
  );
  doc.accessors.push({
    bufferView: doc.bufferViews.length - 1,
    componentType: values instanceof Float32Array ? 5126 : 5123,
    count: values.length / width,
    type,
    min: columns.map((column) => Math.min(...column)),
    max: columns.map((column) => Math.max(...column)),
  });
  return doc.accessors.length - 1;
}

for (const name of MODELS) {
  const file = readFileSync(path.join(kit, `${name}.glb`));
  const jsonLength = file.readUInt32LE(12);
  const json = JSON.parse(file.subarray(20, 20 + jsonLength).toString()) as Source;
  const bin = file.subarray(28 + jsonLength);
  const primitives = json.meshes.flatMap((mesh) => mesh.primitives);
  if (primitives.length !== 1) throw new Error(`${name} has ${primitives.length} primitives.`);
  const { attributes, indices } = primitives[0]!;

  const floats = (key: string) => new Float32Array(read(json, bin, attributes[key]!));
  doc.meshes.push({
    name,
    primitives: [
      {
        attributes: {
          POSITION: append(floats('POSITION'), 'VEC3'),
          NORMAL: append(floats('NORMAL'), 'VEC3'),
          TEXCOORD_0: append(floats('TEXCOORD_0'), 'VEC2'),
        },
        indices: append(new Uint16Array(read(json, bin, indices)), 'SCALAR'),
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
process.stdout.write(`tiles.glb: ${MODELS.length} models, ${28 + json.length + length} bytes\n`);

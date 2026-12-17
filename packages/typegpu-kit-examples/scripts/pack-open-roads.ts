// Packs the open roads' models from Kenney's CC0 packs into src/open-roads/models/kit.glb:
//
//   node packages/typegpu-kit-examples/scripts/pack-open-roads.ts <kenney>
//
// <kenney> is the "3D assets" folder of Kenney's Game Assets All-in-1. Each of `MESHES` is a root
// node named for it, and its vertex colours hold the bytes of its paints. The ground tiles keep a
// swatch the scene colours itself. The other packs' models are painted from their own textures,
// scaled to the tiles and stood on the ground: buildings on their lots, and the rest centred

import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { linearToSrgb, srgbToLinear } from '@typegpu/color';
import * as gltf from '@typegpu/kit/gltf';
import sharp from 'sharp';
import { d } from 'typegpu';
import { GRASS_SWATCH, PAINTED, TINTED } from '../src/open-roads/paint.ts';
import { BUILDINGS, CARS, MESHES, STANDING } from '../src/open-roads/tiles.ts';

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
/** Where a model is from, unless it is a tile or a plant of the Road Block Kit by its own name. */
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
/**
 * The tile kit has every surface twice, first as it faces out and then inside out. In these planes,
 * by axis and place, some are the other way round, and all face the way given here.
 */
const PLANES: Record<string, readonly [axis: number, at: number, way: number]> = {
  'grass-road-pedestrian': [1, 0.2, 1],
  'pavement-road-pedestrian': [1, 0.2, 1],
  'grass-river-bridge': [0, -0.375, -1],
};
const BUILT = new Set<string>(Object.values(BUILDINGS).flat());
/** How far a building stands back from its lot's edge, in tiles. */
const SETBACK = 0.05;
/** Below this, in tiles, the green of a house is its hedges rather than its roof. */
const EAVES = 0.2;
/** How much greener a colour is than red and blue to be a house's roof. */
const MINT = 1.15;
/** How fine the detail is that stays in what is drawn from afar, in tiles. */
const GRAIN = 0.03;

interface Vertex {
  readonly position: readonly number[];
  readonly normal: readonly number[];
  readonly paint: readonly number[];
}
/** The corners of its triangles, three by three. */
type Shape = readonly Vertex[];

const three = (values: ArrayLike<number>, i: number) =>
  [0, 1, 2].map((axis) => values[i * 3 + axis]!);
const keyOf = (values: readonly number[]) => values.map((v) => v.toFixed(4)).join();
const inThrees = (corners: Shape) =>
  Array.from({ length: corners.length / 3 }, (_, t) => corners.slice(t * 3, t * 3 + 3));

/** The paint of a vertex in another kit's colour. Houses have their roofs left to tint. */
function paintOf(name: string, linear: d.v3f, y: number) {
  const { x: r, y: g, z: b } = linearToSrgb(linear);
  const mint = name.startsWith('house-') && g > r * MINT && g > b * MINT;
  const roof = mint && y > EAVES;
  let shown = [r, g, b];
  if (roof) shown = [g, g, g];
  else if (mint) shown = [g * 0.6, g * 0.78, g * 0.36];
  else if (/^(palm|cactus)/.test(name) && g > r) shown = [g * 0.5, g * 0.72, g * 0.3];
  return [roof ? TINTED : PAINTED, ...shown.map((c) => Math.round(Math.min(c, 1) * 255))];
}

/** The texel a texture coordinate falls in. */
const texel = (along: number, size: number) =>
  Math.min(size - 1, Math.floor((along - Math.floor(along)) * size));

/** A model as its kit has it, painted and scaled, where it stands. */
async function load(name: string): Promise<Shape> {
  const source = SOURCES.get(name);
  const { kit, file, scale } = source ?? { kit: 'Road Block Kit', file: name, scale: 1 };
  const folder = kit === 'Nature Kit' ? 'GLTF format' : 'GLB format';
  const { meshes, images } = await gltf.load(
    path.join(kenney!, kit, 'Models', folder, `${file}.glb`),
    {
      fetch: async (url) => {
        const bytes = Uint8Array.from(await readFile(decodeURIComponent(url)));
        return { ok: true, status: 200, arrayBuffer: async () => bytes.buffer };
      },
    },
  );
  const pictures = await Promise.all(
    images.map(({ bytes }) =>
      sharp(bytes).toColourspace('srgb').removeAlpha().raw().toBuffer({ resolveWithObject: true }),
    ),
  );

  const spans = [0, 1, 2].map((axis) => {
    const along = meshes.flatMap(({ positions }) =>
      Array.from({ length: positions.length / 3 }, (_, i) => positions[i * 3 + axis]!),
    );
    return [Math.min(...along), Math.max(...along)] as const;
  });
  const middle = spans.map(([least, most], axis) => (axis === 1 ? least : (least + most) / 2));
  // The lamp stands at its origin, with its arm out to one side
  if (name === 'lamp') [middle[0], middle[2]] = [0, 0];
  // A building's front is at the edge of its lot
  if (BUILT.has(name)) middle[2] = spans[2]![0] + (0.5 - SETBACK) / scale;

  return meshes.flatMap(({ positions, normals, uvs, indices, material }) => {
    const texture = material.textures.color;
    const picture = texture && pictures[texture.image];
    const vertices = Array.from({ length: positions.length / 3 }, (_, i): Vertex => {
      const [u, v] = [uvs[i * 2]!, uvs[i * 2 + 1]!];
      const normal = three(normals, i);
      if (!source) {
        const swatch = name === 'rocks' ? GRASS_SWATCH : Math.floor(u * 16);
        return { position: three(positions, i), normal, paint: [swatch, 0, 0, 0] };
      }
      const position = three(positions, i).map((at, axis) => (at - middle[axis]!) * scale);
      let color = d.vec3f(...(material.color.slice(0, 3) as [number, number, number]));
      if (picture) {
        const { width, height } = picture.info;
        const [r, g, b] = three(picture.data, texel(v, height) * width + texel(u, width));
        color = color.mul(srgbToLinear(d.vec3f(r!, g!, b!).div(255)));
      }
      return { position, normal, paint: paintOf(name, color, position[1]!) };
    });
    const corners = Array.from(indices, (i) => vertices[i]!);
    if (source) return corners;
    const faces = Map.groupBy(inThrees(corners), (triangle) =>
      triangle
        .map(({ position }) => keyOf(position))
        .toSorted()
        .join(' '),
    );
    const [axis, at, way] = PLANES[name] ?? [0, NaN, 1];
    return [...faces.values()].flatMap(([first, second]) => {
      const lies = first!.every(({ position }) => Math.abs(position[axis]! - at) < 1e-4);
      return lies && first![0]!.normal[axis]! * way < 0 ? second! : first!;
    });
  });
}

/** The cell of a fine grid that a vertex lies in. */
const cellOf = ({ position }: Vertex) => position.map((v) => Math.round(v / GRAIN)).join();

/**
 * A shape as it looks from afar: all corners in the same cell of a grid go where the middle of them
 * is, and the triangles that takes the area from are left out.
 */
function fromAfar(shape: Shape): Shape {
  const cells = Map.groupBy(new Set(shape), cellOf);
  const middles = new Map(
    [...cells].map(([cell, held]) => [
      cell,
      [0, 1, 2].map((axis) => held.reduce((sum, v) => sum + v.position[axis]!, 0) / held.length),
    ]),
  );
  const faces = new Set<string>();
  return inThrees(shape)
    .filter((triangle) => {
      const around = triangle.map(cellOf);
      // The same three the other way round are the back of something thin
      const first = around.indexOf(around.toSorted()[0]!);
      const face = [...around.slice(first), ...around.slice(0, first)].join(' ');
      return new Set(around).size === 3 && !faces.has(face) && faces.add(face);
    })
    .flatMap((triangle) =>
      triangle.map((vertex) => ({ ...vertex, position: middles.get(cellOf(vertex))! })),
    );
}

/** A quad from its corner along `u` and `v`, facing the way `u` turns to `v`. */
function quad(corner: readonly number[], u: readonly number[], v: readonly number[]): Shape {
  const normal = [0, 1, 2].map((axis) => {
    const [k, l] = [(axis + 1) % 3, (axis + 2) % 3];
    return Math.sign(u[k]! * v[l]! - u[l]! * v[k]!);
  });
  const at = (s: number, t: number) => ({
    position: corner.map((value, axis) => value + u[axis]! * s + v[axis]! * t),
    normal,
    paint: [0, 0, 0, 0],
  });
  return [at(0, 0), at(1, 0), at(1, 1), at(0, 0), at(1, 1), at(0, 1)];
}
/** A box a tile across with no bottom, from 0 to 1, and the bed it stands in at -1. */
const PATCHES = 3;
const deck = [
  ...quad([-0.5, 1, -0.5], [0, 0, 1], [1, 0, 0]),
  ...quad([-0.5, 0, -0.5], [0, 1, 0], [1, 0, 0]),
  ...quad([0.5, 0, -0.5], [0, 1, 0], [0, 0, 1]),
  ...quad([0.5, 0, 0.5], [0, 1, 0], [-1, 0, 0]),
  ...quad([-0.5, 0, 0.5], [0, 1, 0], [0, 0, -1]),
  // In patches, which keep it under uneven ground
  ...Array.from({ length: PATCHES ** 2 }, (_, i) => {
    const at = [(i % PATCHES) / PATCHES - 0.5, -1, Math.floor(i / PATCHES) / PATCHES - 0.5];
    return quad(at, [0, 0, 1 / PATCHES], [1 / PATCHES, 0, 0]);
  }).flat(),
];

const shapes = new Map<string, Shape>([['deck', deck]]);
for (const name of MESHES)
  if (!shapes.has(name) && !name.endsWith(' afar')) shapes.set(name, await load(name));
for (const name of [...STANDING, ...CARS]) {
  const shape = shapes.get(name)!;
  // The post of a lamp is thinner than the detail that goes
  shapes.set(`${name} afar`, name === 'lamp' ? shape : fromAfar(shape));
}

const chunks: Buffer[] = [];
const bufferViews: object[] = [];
const accessors: object[] = [];
let length = 0;
/** Appends an accessor of its own view, and returns its index. */
function append(values: Float32Array | Int8Array | Uint8Array | Uint16Array, accessor: object) {
  const bytes = Buffer.alloc(Math.ceil(values.byteLength / 4) * 4);
  bytes.set(new Uint8Array(values.buffer));
  // Normals are three bytes and one to spare
  const stride = values instanceof Int8Array && { byteStride: 4 };
  bufferViews.push({ buffer: 0, byteOffset: length, byteLength: values.byteLength, ...stride });
  chunks.push(bytes);
  length += bytes.length;
  return accessors.push({ bufferView: bufferViews.length - 1, ...accessor }) - 1;
}

const meshes = MESHES.map((name) => {
  const numbers = new Map<string, number>();
  const kept: Vertex[] = [];
  const indices = shapes.get(name)!.map((vertex) => {
    const key = keyOf([...vertex.position, ...vertex.normal, ...vertex.paint]);
    if (!numbers.has(key)) numbers.set(key, kept.push(vertex) - 1);
    return numbers.get(key)!;
  });
  const positions = Float32Array.from(kept.flatMap(({ position }) => position));
  const [min, max] = [Math.min, Math.max].map((pick) =>
    [0, 1, 2].map((axis) =>
      kept.reduce((a, _, i) => pick(a, positions[i * 3 + axis]!), positions[axis]!),
    ),
  );
  const normals = kept.flatMap(({ normal }) => [...normal.map((v) => Math.round(v * 127)), 0]);
  const colors = Uint8Array.from(kept.flatMap(({ paint }) => paint));
  const count = kept.length;
  const attributes = {
    POSITION: append(positions, { componentType: 5126, type: 'VEC3', count, min, max }),
    NORMAL: append(Int8Array.from(normals), {
      componentType: 5120,
      type: 'VEC3',
      count,
      normalized: true,
    }),
    COLOR_0: append(colors, { componentType: 5121, type: 'VEC4', count, normalized: true }),
  };
  const listed = { componentType: 5123, type: 'SCALAR', count: indices.length };
  return { name, primitives: [{ attributes, indices: append(Uint16Array.from(indices), listed) }] };
});

const doc = {
  asset: { version: '2.0', generator: 'open roads pack' },
  extensionsUsed: ['KHR_mesh_quantization'],
  extensionsRequired: ['KHR_mesh_quantization'],
  scene: 0,
  scenes: [{ nodes: meshes.map((_, i) => i) }],
  nodes: meshes.map(({ name }, mesh) => ({ name, mesh })),
  meshes,
  accessors,
  bufferViews,
  buffers: [{ byteLength: length }],
};
const text = JSON.stringify(doc);
const json = Buffer.from(text.padEnd(Math.ceil(text.length / 4) * 4));
/** A chunk of a GLB, after its length and its name. */
const chunk = (name: string, bytes: Buffer) => {
  const header = Buffer.from(`    ${name}`);
  header.writeUInt32LE(bytes.length);
  return Buffer.concat([header, bytes]);
};
const body = Buffer.concat([chunk('JSON', json), chunk('BIN\0', Buffer.concat(chunks))]);
const header = Buffer.from('glTF        ');
header.writeUInt32LE(2, 4);
header.writeUInt32LE(header.length + body.length, 8);
await writeFile(out, Buffer.concat([header, body]));
process.stdout.write(`kit.glb: ${MESHES.length} meshes, ${header.length + body.length} bytes\n`);

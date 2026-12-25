import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import * as gltf from '../../src/gltf/read.ts';
import { builder, glb } from './glb.ts';

// KayKit's hex_grass tile (CC0, Kay Lousberg), packed by gltf-transform as floats, and again
// quantized: normalized shorts and bytes, posed by its node.
const fixture = (name: string) => readFileSync(new URL(`fixtures/${name}`, import.meta.url));

/** The values with -0 as 0, which `toEqual` tells apart. */
const plain = (values: ArrayLike<number>) => Array.from(values, (v) => v + 0);

/** Whether every vertex of `a` has one in `b` within `tolerance`, so files compare in any order. */
function same(a: Float32Array, b: Float32Array, width: number, tolerance: number) {
  const vertex = (values: Float32Array, i: number) => values.subarray(i * width, (i + 1) * width);
  const near = (p: Float32Array, q: Float32Array) =>
    p.every((value, c) => Math.abs(value - q[c]) <= tolerance);

  const count = b.length / width;
  return (
    a.length === b.length &&
    Array.from({ length: count }, (_, i) => vertex(a, i)).every((p) =>
      Array.from({ length: count }, (_, j) => vertex(b, j)).some((q) => near(p, q)),
    )
  );
}

/** One triangle in the xy plane, counter-clockwise seen from +z. */
const TRIANGLE = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);

/** A file of `TRIANGLE` under one node, its POSITION accessor 0 and its view 0, to break. */
function triangle() {
  const file = builder();
  const position = file.accessor(TRIANGLE, 'VEC3');
  Object.assign(file.json, {
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: position } }] }],
  });
  return file;
}

/** Reads a file that needs the extension `name`. */
const needing = (name: string) => () => {
  const { json, build } = triangle();
  json.extensionsRequired = [name];
  return gltf.read(build());
};

/** A base at x = 1, with a barrel above it, turned a quarter about y and twice as big. */
function turret(barrel: object = {}) {
  const file = builder();
  const position = file.accessor(TRIANGLE, 'VEC3');
  const primitive = { attributes: { POSITION: position }, material: 0 };
  const quarter = Math.SQRT1_2;
  Object.assign(file.json, {
    scenes: [{ nodes: [0] }],
    nodes: [
      { name: 'base', mesh: 0, translation: [1, 0, 0], children: [1] },
      {
        name: 'barrel',
        mesh: 0,
        translation: [0, 0.5, 0],
        rotation: [0, quarter, 0, quarter],
        scale: [2, 2, 2],
        ...barrel,
      },
    ],
    meshes: [{ primitives: [primitive] }],
    materials: [{ name: 'colormap' }],
  });
  return file.build();
}

/** A mesh of two materials under three nodes, one of them in the part 'sign'. */
function town() {
  const file = builder();
  const position = file.accessor(TRIANGLE, 'VEC3');
  const quarter = Math.SQRT1_2;
  Object.assign(file.json, {
    scenes: [{ nodes: [0, 1, 2, 3] }],
    nodes: [
      { mesh: 0, translation: [4, 0, 0] },
      { mesh: 0, rotation: [0, quarter, 0, quarter], scale: [2, 2, 2] },
      { name: 'sign', mesh: 0, translation: [0, 3, 0] },
      { mesh: 1, matrix: [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1] },
    ],
    meshes: [
      {
        primitives: [
          { attributes: { POSITION: position }, material: 0 },
          { attributes: { POSITION: position }, material: 1 },
        ],
      },
      { primitives: [{ attributes: { POSITION: position }, material: 0 }] },
    ],
    materials: [{ name: 'wood' }, { name: 'stone' }],
  });
  return file.build();
}

describe('gltf.read', () => {
  it('reads a KayKit tile: interleaved floats, its material and its atlas', () => {
    const model = gltf.read(fixture('hex_grass.glb'));
    expect(model.meshes).toHaveLength(1);

    const [mesh] = model.meshes;
    expect(mesh!.positions).toHaveLength(70 * 3);
    expect(mesh!.indices).toHaveLength(108);
    expect(Math.max(...mesh!.positions.filter((_, i) => i % 3 === 2))).toBeCloseTo(1.1547, 4);

    for (let i = 0; i < 70; i++) {
      const [x, y, z] = mesh!.normals.subarray(i * 3, i * 3 + 3);
      expect(Math.hypot(x!, y!, z!)).toBeCloseTo(1, 5);
    }

    expect(mesh!.material).toMatchObject({
      name: 'hexagons_medieval',
      color: [1, 1, 1, 1],
      roughness: 0.5,
      metallic: 0,
      alpha: 'opaque',
      textures: {
        color: {
          image: 0,
          sampler: { magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' },
        },
      },
    });
    expect(model.images[0].mimeType).toBe('image/png');
    expect([...model.images[0].bytes.subarray(1, 4)]).toEqual([0x50, 0x4e, 0x47]);
  });

  it('dequantizes normalized integers and poses them by their node', () => {
    const floats = gltf.read(fixture('hex_grass.glb')).meshes[0];
    const quantized = gltf.read(fixture('hex_grass_quantized.glb')).meshes[0];

    // Positions and uvs are 16-bit there, and normals 8-bit.
    expect(same(quantized.positions, floats.positions, 3, 2e-4)).toBe(true);
    expect(same(quantized.uvs, floats.uvs, 2, 2e-4)).toBe(true);
    expect(same(quantized.normals, floats.normals, 3, 0.01)).toBe(true);
  });

  it('poses meshes through the node tree, normals by the inverse transpose', () => {
    const file = builder();
    const position = file.accessor(TRIANGLE, 'VEC3');
    const normal = file.accessor(new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]), 'VEC3');
    Object.assign(file.json, {
      scenes: [{ nodes: [0] }],
      nodes: [
        { translation: [10, 0, 0], children: [1] },
        // Twice as wide along x, and turned a quarter about z: x goes to y.
        { rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2], scale: [2, 1, 1], mesh: 0 },
      ],
      meshes: [{ primitives: [{ attributes: { POSITION: position, NORMAL: normal } }] }],
    });

    const [mesh] = gltf.read(file.build()).meshes;
    expect(plain(mesh!.positions.map((v) => +v.toFixed(5)))).toEqual([10, 0, 0, 10, 2, 0, 9, 0, 0]);
    expect(plain(mesh!.normals.subarray(0, 3).map((v) => +v.toFixed(5)))).toEqual([-1, 0, 0]);
    expect([...mesh!.indices]).toEqual([0, 1, 2]);
  });

  it('joins every primitive of a material, and gives the rest glTF defaults', () => {
    const file = builder();
    const position = file.accessor(TRIANGLE, 'VEC3');
    const primitive = { attributes: { POSITION: position } };
    Object.assign(file.json, {
      nodes: [{ mesh: 0 }, { mesh: 0, translation: [0, 0, 5] }],
      meshes: [{ primitives: [primitive] }],
    });

    const { meshes } = gltf.read(file.build());
    expect(meshes).toHaveLength(1);
    expect([...meshes[0].indices]).toEqual([0, 1, 2, 3, 4, 5]);
    expect(meshes[0].material).toMatchObject({ color: [1, 1, 1, 1], roughness: 1, metallic: 1 });
  });

  describe('parts', () => {
    it('keeps a named node out of the meshes, posed about its own origin', () => {
      const model = gltf.read(turret(), { parts: ['barrel'] });
      const { barrel } = model.parts;

      expect(model.meshes).toHaveLength(1);
      expect([...model.meshes[0].positions]).toEqual([1, 0, 0, 2, 0, 0, 1, 1, 0]);

      expect(barrel.meshes).toHaveLength(1);
      expect(barrel.images).toBe(model.images);
      expect(barrel.meshes[0].material.name).toBe('colormap');
      expect(plain(barrel.meshes[0].positions)).toEqual([0, 0, 0, 2, 0, 0, 0, 2, 0]);
      expect(barrel.position).toEqual([1, 0.5, 0]);
      for (const [axis, value] of [0, Math.SQRT1_2, 0, Math.SQRT1_2].entries()) {
        expect(barrel.rotation[axis]).toBeCloseTo(value, 6);
      }
    });
  });

  it('reads emission and occlusion strength, the textures and their samplers', () => {
    const file = builder();
    const position = file.accessor(TRIANGLE, 'VEC3');
    const png = file.view(new Uint8Array([0x89, 0x50, 0x4e, 0x47]));
    const webp = file.view(new Uint8Array([0x52, 0x49, 0x46, 0x46]));
    Object.assign(file.json, {
      nodes: [{ mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: position }, material: 0 }] }],
      materials: [
        {
          pbrMetallicRoughness: { metallicRoughnessTexture: { index: 0 } },
          normalTexture: { index: 1, scale: 0.5 },
          occlusionTexture: { index: 0, strength: 0.25 },
          emissiveFactor: [1, 0.5, 0],
          extensions: { KHR_materials_emissive_strength: { emissiveStrength: 4 } },
          alphaMode: 'MASK',
          doubleSided: true,
        },
      ],
      textures: [{ source: 0, sampler: 0 }, { extensions: { EXT_texture_webp: { source: 1 } } }],
      samplers: [{ magFilter: 9728, minFilter: 9984, wrapS: 33071, wrapT: 33648 }],
      images: [
        { bufferView: png, mimeType: 'image/png' },
        { bufferView: webp, mimeType: 'image/webp' },
      ],
    });

    const { meshes, images } = gltf.read(file.build());
    expect(meshes[0].material).toMatchObject({
      emission: [4, 2, 0],
      normalScale: 0.5,
      occlusionStrength: 0.25,
      alpha: 'mask',
      alphaCutoff: 0.5,
      doubleSided: true,
      textures: {
        metallicRoughness: {
          image: 0,
          sampler: {
            addressModeU: 'clamp-to-edge',
            addressModeV: 'mirror-repeat',
            magFilter: 'nearest',
            minFilter: 'nearest',
            mipmapFilter: 'nearest',
          },
        },
        normal: { image: 1, sampler: { addressModeU: 'repeat', minFilter: 'linear' } },
        occlusion: { image: 0 },
      },
    });
    expect(images.map((image) => image.mimeType)).toEqual(['image/png', 'image/webp']);

    // Copies, so a texture cache that keeps them doesn't keep the file.
    expect(images.map((image) => image.bytes.buffer.byteLength)).toEqual([4, 4]);
    expect([...images[1].bytes]).toEqual([0x52, 0x49, 0x46, 0x46]);
  });

  it('reads nothing outside the file, its chunks or their buffer views', () => {
    const file = triangle().build();
    expect(() => gltf.read(file.subarray(0, -4))).toThrow('The binary glTF is incomplete');

    const long = file.slice();
    new DataView(long.buffer).setUint32(12, 1000, true);
    expect(() => gltf.read(long)).toThrow('A chunk of the binary glTF runs past its end.');

    // Moved 4 bytes on, the view ends past the binary chunk, at the end of a larger buffer.
    const past = triangle();
    Object.assign(past.json.bufferViews[0], { byteOffset: 4 });
    const bytes = past.build();
    const larger = new Uint8Array(bytes.byteLength + 64);
    larger.set(bytes);

    expect(() => gltf.read(larger.subarray(0, bytes.byteLength))).toThrow(
      'Buffer view 0 exceeds buffer 0. It ends at byte 40, but the buffer has 36 bytes.',
    );

    // A view into a second buffer, which a .glb keeps in a file beside it.
    const outside = triangle();
    Object.assign(outside.json.bufferViews[0], { buffer: 1 });
    expect(() => gltf.read(outside.build())).toThrow(
      'The model keeps data outside its binary chunk; load it with `gltf.load`',
    );

    const broken = glb({ asset: { version: '2.0' }, nodes: [{ mesh: 0 }] }).slice();
    broken[20] = 0x5b;
    expect(() => gltf.read(broken)).toThrow('The binary glTF contains invalid JSON');
  });

  describe('placements', () => {
    it('reads each mesh once per material, in its own space, and where each node places it', () => {
      const model = gltf.read(town(), { placements: true, parts: ['sign'] });
      expect(model.meshes.map((mesh) => mesh.material.name)).toEqual(['wood', 'stone', 'wood']);
      expect(plain(model.meshes[0].positions)).toEqual(plain(TRIANGLE));

      const placed = model.placements.map(({ mesh, position, rotation, scale }) => ({
        mesh,
        position: plain(position),
        rotation: plain(rotation.map((v) => +v.toFixed(5))),
        scale: plain(scale.map((v) => +v.toFixed(5))),
      }));
      const half = +Math.SQRT1_2.toFixed(5);
      expect(placed).toEqual([
        { mesh: 0, position: [4, 0, 0], rotation: [0, 0, 0, 1], scale: [1, 1, 1] },
        { mesh: 1, position: [4, 0, 0], rotation: [0, 0, 0, 1], scale: [1, 1, 1] },
        { mesh: 0, position: [0, 0, 0], rotation: [0, half, 0, half], scale: [2, 2, 2] },
        { mesh: 1, position: [0, 0, 0], rotation: [0, half, 0, half], scale: [2, 2, 2] },
        { mesh: 2, position: [5, 6, 7], rotation: [0, 0, 0, 1], scale: [1, 1, 1] },
      ]);
      // A mirrored node's mesh is mirrored itself, and its triangle still faces its normal
      const { positions, normals, indices } = model.meshes[2];
      const [a, b, c] = [...indices].map((i) => positions.subarray(i * 3, i * 3 + 3));
      expect(Math.min(...positions)).toBe(-1);
      const facing = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      expect(Math.sign(facing)).toBe(Math.sign(normals[2]));
      expect(facing).toBeGreaterThan(0);
      // A part is read as without placements.
      expect(model.parts.sign.position).toEqual([0, 3, 0]);
      expect(model.parts.sign.meshes).toHaveLength(2);
    });
  });

  it('reads TEXCOORD_1 as uvs1 where a texture samples it or the read asks for it', () => {
    const file = triangle();
    const second = file.accessor(new Float32Array([0.5, 0, 1, 0.5, 0, 1]), 'VEC2');
    const read = (material: object, options: { uvs1?: boolean } = {}) => {
      Object.assign(file.json, {
        meshes: [
          { primitives: [{ attributes: { POSITION: 0, TEXCOORD_1: second }, material: 0 }] },
        ],
        materials: [material],
        textures: [{ source: 0 }],
        images: [{ bufferView: 0, mimeType: 'image/png' }],
      });
      return gltf.read(file.build(), options).meshes[0];
    };

    const lightmapped = read({ emissiveTexture: { index: 0, texCoord: 1 } });
    expect([...lightmapped.uvs1!]).toEqual([0.5, 0, 1, 0.5, 0, 1]);
    expect(lightmapped.material.textures.emission!.uvSet).toBe(1);
    // Exporters write every uv set, and one no texture samples stays out of the mesh
    expect(read({ emissiveTexture: { index: 0 } })).not.toHaveProperty('uvs1');
    // A lightmap the program samples itself asks for it
    const asked = read({ emissiveTexture: { index: 0 } }, { uvs1: true });
    expect([...asked.uvs1!]).toEqual([0.5, 0, 1, 0.5, 0, 1]);
  });

  it('turns strips and fans into lists with consistent +z winding', () => {
    const file = builder();
    const sq = file.accessor(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]), 'VEC3');
    const strip = file.accessor(new Uint16Array([0, 1, 2, 3]), 'SCALAR');
    const fan = file.accessor(new Uint16Array([0, 1, 3, 2]), 'SCALAR');
    Object.assign(file.json, {
      nodes: [{ mesh: 0 }],
      meshes: [
        {
          primitives: [
            { attributes: { POSITION: sq }, indices: strip, mode: 5, material: 0 },
            { attributes: { POSITION: sq }, indices: fan, mode: 6, material: 1 },
          ],
        },
      ],
      materials: [{}, {}],
    });
    const [strips, fans] = gltf.read(file.build()).meshes;
    const up = Array.from({ length: 6 }, () => [0, 0, 1]).flat();
    expect(plain(strips!.normals)).toEqual(up);
    expect(plain(fans!.normals)).toEqual(up);
  });

  it('applies sparse accessor overrides and rejects out-of-range sparse indices', () => {
    const file = triangle();
    const slots = file.view(new Uint8Array([2]));
    const moved = file.view(new Float32Array([0, 3, 0]));
    file.json.accessors.push({
      bufferView: 0,
      componentType: 5126,
      count: 3,
      type: 'VEC3',
      sparse: {
        count: 1,
        indices: { bufferView: slots, componentType: 5121 },
        values: { bufferView: moved },
      },
    });
    Object.assign(file.json, { meshes: [{ primitives: [{ attributes: { POSITION: 1 } }] }] });
    expect([...gltf.read(file.build()).meshes[0]!.positions]).toEqual([0, 0, 0, 1, 0, 0, 0, 3, 0]);

    const bad = triangle();
    bad.json.accessors.push({
      bufferView: 0,
      componentType: 5126,
      count: 3,
      type: 'VEC3',
      sparse: {
        count: 1,
        indices: { bufferView: bad.view(new Uint8Array([5])), componentType: 5121 },
        values: { bufferView: bad.view(new Float32Array([0, 3, 0])) },
      },
    });
    Object.assign(bad.json, { meshes: [{ primitives: [{ attributes: { POSITION: 1 } }] }] });
    expect(() => gltf.read(bad.build())).toThrow();
  });

  it('reads normalized vertex colours and fills white where a joined primitive has none', () => {
    const file = builder();
    const pos = file.accessor(TRIANGLE, 'VEC3');
    const norm = file.accessor(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 'VEC3');
    const col = file.accessor(
      new Uint8Array([255, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 51]),
      'VEC4',
      {
        normalized: true,
      },
    );
    Object.assign(file.json, {
      nodes: [{ mesh: 0 }],
      meshes: [
        {
          primitives: [
            { attributes: { POSITION: pos, NORMAL: norm, COLOR_0: col } },
            { attributes: { POSITION: pos, NORMAL: norm } },
          ],
        },
      ],
    });
    const [mesh] = gltf.read(file.build()).meshes;
    const got = plain(mesh!.extra!.color!.map((v) => Math.round(v * 255)));
    expect(got).toEqual([255, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 51, ...Array(12).fill(255)]);
  });

  it('names the command that converts a model it needs an extension to read', () => {
    expect(needing('EXT_meshopt_compression')).toThrow('`gltf-transform copy in.glb out.glb`');
    expect(needing('KHR_meshopt_compression')).toThrow('`gltfpack -i in.glb -o out.glb`');
    expect(needing('KHR_constructor')).toThrow("which gltf.read doesn't support.");
  });

  it('refuses node cycles, second parents and models exceeding maxBytes before reading', () => {
    const loop = triangle();
    Object.assign(loop.json, {
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0, children: [1] }, { children: [0] }],
    });
    expect(() => gltf.read(loop.build())).toThrow('Node 0 is its own ancestor.');

    const shared = triangle();
    Object.assign(shared.json, {
      nodes: [{ children: [1, 1] }, { mesh: 0 }],
    });
    expect(() => gltf.read(shared.build())).toThrow('Node 1 appears twice');

    const crowd = triangle();
    Object.assign(crowd.json.accessors[0], { count: 1e6 });
    Object.assign(crowd.json, { nodes: Array.from({ length: 10 }, () => ({ mesh: 0 })) });
    expect(() => gltf.read(crowd.build())).toThrow('exceeds the `maxBytes` limit');
    expect(() => gltf.read(crowd.build(), { placements: true, maxBytes: 2 ** 20 })).toThrow(
      'exceeds the `maxBytes` limit',
    );
  });
});

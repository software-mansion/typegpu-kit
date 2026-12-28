import { recordingRoot } from '@typegpu/kit/testing';
import { meshes } from '@typegpu/kit/geometry';
import { d, tgpu } from 'typegpu';
import { describe, expect, it, onTestFinished, vi } from 'vitest';
import * as materials from '../../src/render/materials.ts';
import * as meshPool from '../../src/render/meshPool.ts';

/** A quad facing +z, with `material`'s factors and textures. */
function quad(material: Partial<meshPool.MaterialData> = {}): meshPool.MeshData {
  return {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, -1, 1, 0, 0, 0, 0, 1]),
    uvs: new Float32Array([0, 1, 1, 1, 1, 0, 0.5, 0.25]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    material: {
      color: [1, 1, 1, 1],
      roughness: 1,
      metallic: 1,
      emission: [0, 0, 0],
      textures: {},
      ...material,
    },
  };
}

/** A float from the bits a mesh's box holds it in. */
function fromOrdered(bits: number) {
  const word = new Uint32Array([bits >= 0x80000000 ? bits ^ 0x80000000 : ~bits]);
  return new Float32Array(word.buffer)[0];
}

/** Two quads, the second changed by `mesh`. */
const quads = (mesh: Partial<meshPool.MeshData>) => ({
  meshes: [quad(), { ...quad(), ...mesh }],
  images: [],
});

describe('meshPool', () => {
  it('allocates for what it holds and bakes it when a pipeline first reads it, then takes what it has room for', () => {
    const { root, log } = recordingRoot();
    const none = meshPool.create(root);
    expect(() => none.indices).toThrow('which is empty');
    none.destroy();
    const pool = meshPool.create(root, { room: { vertices: 24, indices: 36 } });
    const box = meshes.box();
    const [indexed] = pool.add(box).meshes;
    const [flat] = pool.add(meshes.unindexed(box)).meshes;
    // An unindexed shape gets one index per vertex
    expect(indexed).toMatchObject({ vertexCount: 24, indexCount: 36 });
    expect(flat).toMatchObject({ vertexCount: 36, indexCount: 36 });
    expect(flat!.baseVertex - indexed!.baseVertex).toBe(24);
    expect(flat!.firstIndex - indexed!.firstIndex).toBe(36);
    expect(pool.meshes).toEqual([indexed, flat]);
    expect(pool.texturesOf(0)).toBe(pool.texturesOf(1));
    expect([log.pipelines, log.events]).toEqual([0, []]);

    const bake = ['begin-compute', 'dispatch', 'end-compute', 'submit'];
    void pool.indices;
    expect(log.events).toEqual([...bake, ...bake]);
    pool.add(box);
    expect(log.events).toEqual([...bake, ...bake, ...bake]);
    expect(() => pool.add(box)).toThrow('has 0 vertices and 0 indices left');
    const posed = { ...quad(), joints: new Uint16Array(16), weights: new Float32Array(16) };
    expect(() => pool.add({ meshes: [posed], images: [] })).toThrow('holds no joints');
    const baked = { ...quad(), uvs1: new Float32Array(8) };
    expect(() => pool.add({ meshes: [baked], images: [] })).toThrow('holds no uvs1');
    pool.destroy();
    expect(log.alive({ uniforms: false })).toEqual([]);
  });

  it('binds a second uv set for uv1At only when a mesh has one, and reads zero without, even piped after one with', async () => {
    const { root, log } = recordingRoot();
    const out = root.createBuffer(d.vec2f).$usage('storage').as('mutable');
    const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const uvs = meshPool.textureLayout.$.reading.uvs.color;
      out.$ = materials.uvOf(uvs, d.vec2f(), meshPool.uv1At(d.u32(0)));
    });
    const [plain, lit] = [quad(), { ...quad(), uvs1: new Float32Array(8) }].map((mesh) => {
      const pool = meshPool.create(root);
      pool.add({ meshes: [mesh], images: [] });
      return pool;
    });
    for (const piped of [
      root.pipe(plain!.inject()),
      root.pipe(lit!.inject()),
      root.pipe(lit!.inject()).pipe(plain!.inject()),
    ]) {
      await piped.createComputePipeline({ compute }).initAsync();
    }

    // Each kernel also binds its output.
    const shaders = log.shaders.slice(-3);
    expect(shaders.map((wgsl) => wgsl.match(/var<storage/g)!.length - 1)).toEqual([0, 1, 0]);
    // Without the set, textures read the first one with no choice between them
    expect(shaders.map((wgsl) => wgsl.includes('select('))).toEqual([false, true, false]);
  });

  it('copies a model in with a write per buffer, and starts its instances at its factors', () => {
    const { root, log, bytes } = recordingRoot();
    const pool = meshPool.create(root);
    pool.add(meshes.box());
    const second = quad({ color: [1, 0.5, 0, 0.25], roughness: 0.5, metallic: 0 });
    const mesh = pool.add({ meshes: [quad(), second], images: [] }).meshes[1]!;
    expect(mesh.material).toEqual({
      color: [1, 0.5, 0],
      roughness: 0.5,
      metallic: 0,
      emission: [0, 0, 0],
      opacity: 0.25,
    });
    const box = log.writes.find((write) => write.size === 24 && write.offset === 2 * 24);
    // A mesh of the same arrays, such as one in another colour, shares their vertices
    const again = pool.add({ meshes: [{ ...second, material: quad().material }], images: [] });
    expect(again.meshes[0]).toMatchObject({ index: 3, baseVertex: mesh.baseVertex });
    void pool.indices;
    // No pipeline but the box's: the arrays are written as they are, normals and uvs packed
    expect(log.pipelines).toBe(1);
    const [positions, attributes, indices] = log.writes.slice(-3);
    expect([positions!.offset, attributes!.offset, indices!.offset]).toEqual([
      mesh.baseVertex * 12,
      mesh.baseVertex * 8,
      mesh.firstIndex * 4,
    ]);
    // The quad's box, from (0, 0, 0) to (1, 1, 0), in bits whose unsigned order is the floats'.
    const bits = new Uint32Array(bytes(box!.buffer).buffer, 2 * 24, 6);
    expect([...bits].map(fromOrdered)).toEqual([0, 0, 0, 1, 1, 0]);
    expect([...new Uint32Array(bytes(indices!.buffer).buffer, mesh.firstIndex * 4, 6)]).toEqual([
      0, 1, 2, 0, 2, 3,
    ]);

    // +z folds to the centre, -z to a corner and +x to an edge; uvs are half floats.
    const words = new Uint32Array(bytes(attributes!.buffer).buffer, mesh.baseVertex * 8, 8);
    expect([...words].map((word) => word.toString(16))).toEqual([
      '0',
      '3c000000',
      '7fff7fff',
      '3c003c00',
      '7fff',
      '3c00',
      '0',
      '34003800',
    ]);
  });

  it('samples with the anisotropy it was created with', () => {
    const { root } = recordingRoot();
    const sampler = vi.spyOn(root, 'createSampler');
    meshPool.create(root, { anisotropy: 8 });
    expect(sampler.mock.calls.map(([options]) => options.maxAnisotropy)).toEqual([8]);
  });

  it('keeps vertex colours once a mesh has one that is not white', () => {
    const { root, log } = recordingRoot();
    const adding = (color: number) => {
      const pool = meshPool.create(root);
      const added = pool.add(quads({ colors: new Float32Array(16).fill(color) })).meshes;
      const before = log.writes.length;
      void pool.indices;
      return { colored: added.map((each) => each.colored), writes: log.writes.length - before };
    };
    // Positions, normals with uvs and indices, for each quad
    expect(adding(1)).toEqual({ colored: [false, false], writes: 6 });
    expect(adding(0.5)).toEqual({ colored: [false, true], writes: 7 });
  });

  it('decodes an image again after it failed, from its bytes where a Blob throws, as on React Native', async () => {
    const decode = vi.fn(async (_source: unknown, _options?: ImageBitmapOptions) => {
      throw new Error('Not a PNG.');
    });
    vi.stubGlobal('createImageBitmap', decode);
    onTestFinished(() => {
      vi.unstubAllGlobals();
    });

    const { root } = recordingRoot();
    const pool = meshPool.create(root);
    const png = { bytes: new Uint8Array([1, 2, 3]), mimeType: 'image/png' };
    const textured = quad({ textures: { color: { image: 0 } } });
    const options = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };

    await expect(pool.add({ meshes: [textured], images: [png] }).ready).rejects.toThrow(
      'Not a PNG.',
    );
    expect(decode.mock.calls[0][0]).toBeInstanceOf(Blob);

    // React Native's Blob, which throws on bytes.
    vi.stubGlobal('Blob', function Blob() {
      throw new Error("Creating blobs from 'ArrayBuffer' and 'ArrayBufferView' are not supported");
    });
    await expect(pool.add({ meshes: [textured], images: [png] }).ready).rejects.toThrow(
      'Not a PNG.',
    );
    expect(decode.mock.calls[1]).toEqual([png.bytes, options]);
  });
});

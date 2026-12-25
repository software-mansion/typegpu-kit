import { recordingRoot } from '@typegpu/kit/testing';
import { meshes } from '@typegpu/kit/geometry';
import { d, tgpu } from 'typegpu';
import { describe, expect, it, onTestFinished, vi } from 'vitest';
import * as frames from '../../src/frames.ts';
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
  it('borrows indexed ranges and shader reads from the owning pool', () => {
    const { root, log } = recordingRoot();
    const pool = meshPool.create(root, meshPool.roomFor([quad(), quad()]));
    const {
      meshes: [, mesh],
    } = pool.add(quads({}));
    const alive = log.alive();
    const geometry = meshPool.source(pool, mesh);
    expect(geometry).toMatchObject({ firstIndex: 6, indexCount: 6, baseVertex: 4, vertexCount: 4 });
    expect(geometry.indices).toBe(pool.indices);
    expect(geometry.inject()).toBe(pool.inject());
    expect(geometry).not.toHaveProperty('destroy');
    expect(log.alive()).toEqual(alive);
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [] });
    const set = vi.spyOn(pass, 'setIndexBuffer');
    geometry.bind(pass);
    expect(set).toHaveBeenCalledWith(pool.indices, 'uint32');
    pass.end();
    expect(() => meshPool.source(pool, { ...mesh })).toThrow('another pool');
    pool.destroy();
    expect(log.alive({ uniforms: false })).toEqual([]);
  });

  it('bakes each shape into the next ranges, each in a pass submitted at once', () => {
    const { root, log } = recordingRoot();
    const pool = meshPool.create(root, { vertices: 100, indices: 200, capacity: 4 });
    const box = meshes.box();

    const indexed = pool.add(box);
    const flat = pool.add(meshes.unindexed(box));

    expect(indexed).toMatchObject({
      index: 0,
      firstIndex: 0,
      indexCount: 36,
      baseVertex: 0,
      vertexCount: 24,
    });
    // An unindexed shape gets one index per vertex.
    expect(flat).toMatchObject({
      index: 1,
      firstIndex: 36,
      indexCount: 36,
      baseVertex: 24,
      vertexCount: 36,
    });
    expect(pool.meshes).toEqual([indexed, flat]);
    // An instance of a shape starts as white chalk.
    expect(flat.material).toEqual({
      color: [1, 1, 1],
      roughness: 1,
      metallic: 0,
      emission: [0, 0, 0],
      opacity: 1,
    });
    for (const index of [-1, 0.5, 2]) expect(() => pool.texturesOf(index)).toThrow('no mesh');
    expect(pool.texturesOf(0)).toBe(pool.texturesOf(1));
    expect(log.pipelines).toBe(2);
    expect(log.events).toEqual([
      'begin-compute',
      'dispatch',
      'end-compute',
      'submit',
      'begin-compute',
      'dispatch',
      'end-compute',
      'submit',
    ]);
  });

  it('refills a shape in place, resetting its box first, and creates nothing at all', () => {
    const { root, log } = recordingRoot();
    const pool = meshPool.create(root, { vertices: 100, indices: 200, capacity: 4 });
    const box = meshes.box();
    const mesh = pool.add(box);
    const added = { ...mesh };
    const kept = () => log.alive().filter((name) => /ranges|startingBoxes/.test(name));
    expect(kept()).toEqual(['[Buffer "startingBoxes"]', '[Buffer "ranges"]']);

    const smaller = { ...box, vertexCount: 12, indexCount: 18 };
    const loop = frames.create(root, (frame) => pool.refill(mesh, smaller, frame));
    const steady = log.counts();
    log.events.length = 0;
    loop.run(0);
    expect(log.counts()).toEqual(steady);
    expect(log.events).toEqual([
      'copy-buffer',
      'begin-compute',
      'dispatch',
      'end-compute',
      'submit',
    ]);
    expect(log.pipelines).toBe(1);
    expect(mesh).toEqual(added);

    pool.destroy();
    expect(kept()).toEqual([]);
  });

  it('refuses a refill that the mesh or the encoder cannot take, before it changes anything', () => {
    const { root, log } = recordingRoot();
    const pool = meshPool.create(root, { vertices: 100, indices: 200, capacity: 4 });
    const box = meshes.box();
    const mesh = pool.add(box);
    const model = pool.add(quads({})).meshes[0]!;
    const other = meshPool.create(root, meshPool.roomFor([box])).add(box);
    const encoder = root.createCommandEncoder();
    const writes = log.writes.length;
    const events = log.events.length;

    expect(() => pool.refill(other, box, encoder)).toThrow('another pool');
    expect(() => pool.refill(model, box, encoder)).toThrow('Mesh 1 came from a model');
    expect(() => pool.refill(mesh, { ...box, topology: 'line-list' }, encoder)).toThrow(
      'got line-list',
    );
    expect(() => pool.refill(mesh, { ...box, vertexCount: -1 }, encoder)).toThrow('whole number');
    expect(() => pool.refill(mesh, { ...box, vertexCount: 1.5 }, encoder)).toThrow('whole number');
    const negativeIndices = { ...box, indexCount: -3 };
    const fiveIndices = { ...box, indexCount: 5 };
    const emptyWithIndices = { ...box, vertexCount: 0, indexCount: 3 };
    expect(() => pool.refill(mesh, negativeIndices, encoder)).toThrow('whole number');
    expect(() => pool.refill(mesh, fiveIndices, encoder)).toThrow('multiples of three');
    expect(() => pool.refill(mesh, emptyWithIndices, encoder)).toThrow('at least one vertex');
    expect(() => pool.refill(mesh, { ...box, vertexCount: 25 }, encoder)).toThrow(
      'Mesh 0 has room for 24 vertices and 36 indices. The shape needs 25 vertices and 36 indices.',
    );
    const longer = { ...box, indexCount: 39 };
    expect(() => pool.refill(mesh, longer, encoder)).toThrow('39 indices');
    // A shape whose vertexAt fails to compile leaves the encoder and uniform untouched
    const broken = {
      ...box,
      vertexAt: (() => ({})) as unknown as meshPool.Shape['vertexAt'],
    };
    expect(() => pool.refill(mesh, broken, encoder)).toThrow();
    expect([log.writes.length, log.events.length]).toEqual([writes, events]);

    pool.refill(mesh, box, encoder);
    expect(() => pool.refill(mesh, box, encoder)).toThrow('This encoder already bakes mesh 0');
    const fresh = pool.add(box, encoder);
    expect(() => pool.refill(fresh, box, encoder)).toThrow('This encoder already bakes mesh 3');
    encoder.submit();
    frames
      .create(root, (frame) => {
        pool.refill(mesh, box, frame);
        expect(() => pool.refill(mesh, box, frame.with({ dt: 0 }))).toThrow('already bakes');
        // The next batch has its own encoder
        frame.submit();
        pool.refill(mesh, box, frame);
      })
      .run(0);

    pool.destroy();
    const after = log.alive();
    expect(() => pool.refill(mesh, box, root.createCommandEncoder())).toThrow('destroyed');
    expect(log.alive()).toEqual(after);
  });

  it('discards a refill with its frame, and skips a discarded add once refilled', () => {
    const { root, log } = recordingRoot();
    const box = meshes.box();
    const pool = meshPool.create(root, meshPool.roomFor([box, box]));
    const host = frames.manual();

    // A refill in a discarded frame is discarded with it
    const mesh = pool.add(box);
    const frame = host.begin(root.createCommandEncoder(), 0);
    pool.refill(mesh, box, frame);
    const before = log.submissions;
    host.settle(frame, 'discarded');
    expect(log.submissions - before).toBe(0);

    // An add in a discarded frame skips resubmit if a refill already replaced it
    const addedFrame = host.begin(root.createCommandEncoder(), 0);
    const added = pool.add(box, addedFrame);
    const other = root.createCommandEncoder();
    pool.refill(added, box, other);
    other.submit();
    const beforeAdd = log.submissions;
    host.settle(addedFrame, 'discarded');
    expect(log.submissions - beforeAdd).toBe(0);
    pool.destroy();
  });

  it('binds a second uv set for uv1At only in a pool made with uvs1, and reads zero without, even piped after one with', async () => {
    const { root, log } = recordingRoot();
    const out = root.createBuffer(d.vec2f).$usage('storage').as('mutable');
    const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const uvs = meshPool.textureLayout.$.reading.uvs.color;
      out.$ = materials.uvOf(uvs, d.vec2f(), meshPool.uv1At(d.u32(0)));
    });
    const [plain, lit] = [false, true].map((uvs1) =>
      meshPool.create(root, { vertices: 16, indices: 16, capacity: 2, uvs1 }),
    );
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
    const pool = meshPool.create(root, { vertices: 100, indices: 200, capacity: 4 });
    pool.add(meshes.box());

    const model = pool.add({
      meshes: [quad(), quad({ color: [1, 0.5, 0, 0.25], roughness: 0.5, metallic: 0 })],
      images: [],
    });
    expect(model.meshes.map((mesh) => [mesh.index, mesh.baseVertex, mesh.firstIndex])).toEqual([
      [1, 24, 36],
      [2, 28, 42],
    ]);
    expect(model.meshes[1].material).toEqual({
      color: [1, 0.5, 0],
      roughness: 0.5,
      metallic: 0,
      emission: [0, 0, 0],
      opacity: 0.25,
    });
    // No pipeline: the arrays are written as they are, with normals and uvs packed on the CPU.
    expect(log.pipelines).toBe(1);

    const [positions, attributes, indices, box] = log.writes.slice(-4);
    expect([positions!.offset, attributes!.offset, indices!.offset, box!.offset]).toEqual([
      28 * 12,
      28 * 8,
      42 * 4,
      2 * 24,
    ]);
    // The quad's box, from (0, 0, 0) to (1, 1, 0), in bits whose unsigned order is the floats'.
    const bits = new Uint32Array(bytes(box!.buffer).buffer, 2 * 24, 6);
    expect([...bits].map(fromOrdered)).toEqual([0, 0, 0, 1, 1, 0]);
    expect([...new Uint32Array(bytes(indices!.buffer).buffer, 42 * 4, 6)]).toEqual([
      0, 1, 2, 0, 2, 3,
    ]);

    // +z folds to the centre, -z to a corner and +x to an edge; uvs are half floats.
    const words = new Uint32Array(bytes(attributes!.buffer).buffer, 28 * 8, 8);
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

  it('adds up the room of its items, and refuses a mesh whose vertices or indices do not fit', () => {
    const room = { meshes: 2, vertices: 10, indices: 20 };
    expect(meshPool.roomFor([quads({}), quad(), room, room])).toEqual({
      vertices: 32,
      indices: 58,
      capacity: 7,
    });

    const one = { meshes: [quad()], images: [] };
    for (const [vertices, indices] of [
      [100, 11],
      [7, 100],
    ]) {
      const pool = meshPool.create(recordingRoot().root, { vertices, indices, capacity: 3 });
      pool.add(one);
      expect(() => pool.add(one)).toThrow('needs 4 vertices and 6 indices');
    }
  });

  it('samples with the anisotropy it was created with', () => {
    const { root } = recordingRoot();
    const sampler = vi.spyOn(root, 'createSampler');
    meshPool.create(root, { capacity: 4, anisotropy: 8 });
    expect(sampler.mock.calls.map(([options]) => options.maxAnisotropy)).toEqual([8]);
  });

  it('keeps the extras it was created with, as their struct lays them out, zero where none', () => {
    const { root, log, bytes } = recordingRoot();
    const pool = meshPool.create(root, {
      vertices: 16,
      indices: 64,
      capacity: 4,
      extra: { tint: d.vec3f, weight: d.f32, layer: d.u32 },
    });
    const before = log.writes.length;
    const tint = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1]);
    const layer = new Uint32Array([7, 8, 9, 10]);
    const [plain, extra] = pool.add(quads({ extra: { tint, layer } })).meshes;

    // The plain quad gives none, so only the second writes them.
    expect(log.writes.length - before).toBe(9);
    const written = log.writes.at(-1)!;
    // A vec3f, an f32 beside it and a u32 take 20 bytes, laid 32 apart.
    expect(written.offset).toBe(extra!.baseVertex * 32);
    const held = bytes(written.buffer);
    const words = new Uint32Array(held.buffer, held.byteOffset, held.byteLength / 4);
    const floats = new Float32Array(held.buffer, held.byteOffset, held.byteLength / 4);
    const at = (v: number) => (extra!.baseVertex + v) * 8;
    expect([...floats.subarray(at(1), at(1) + 3)]).toEqual([0, 1, 0]);
    expect(floats[at(1) + 3]).toBe(0);
    expect(words[at(1) + 4]).toBe(8);
    expect([...words.subarray(at(-plain!.vertexCount), at(0))].every((word) => word === 0)).toBe(
      true,
    );
    expect(Object.keys(pool.extra)).toEqual(['tint', 'weight', 'layer']);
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
    const pool = meshPool.create(root, { capacity: 64 });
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

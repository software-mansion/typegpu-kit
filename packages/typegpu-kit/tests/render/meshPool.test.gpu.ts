import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, tgpu } from 'typegpu';
import { expect, it, vi } from 'vitest';
import * as frames from '../../src/frames.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as shading from '../../src/render/shading.ts';

it('bakes one shape added twice, around another, into each mesh its own ranges and box', async () => {
  const root = await gpuRoot();
  const brick = meshes.box({ width: 2, height: 3, depth: 4 });
  const pool = meshPool.create(root, { vertices: 200, indices: 400, capacity: 4 });
  const first = pool.add(brick);
  pool.add(meshes.plane());
  const second = pool.add(brick);

  const geometry = meshPool.source(pool, second);
  const { vertexCount } = geometry;
  const Baked = d.struct({ first: d.vec3f, second: d.vec3f, shape: d.vec3f });
  const output = root.createBuffer(d.arrayOf(Baked, vertexCount)).$usage('storage');
  const boxes = root.createBuffer(d.arrayOf(meshPool.Box, 2)).$usage('storage');
  const out = output.as('mutable');
  const bounds = boxes.as('mutable');
  const kernel = tgpu.computeFn({ workgroupSize: [1], in: { gid: d.builtin.globalInvocationId } })(
    ({ gid }) => {
      'use gpu';
      const i = gid.x;
      out.$[i] = Baked({
        first: geometry.positionAt(first.baseVertex + i),
        second: geometry.vertexAt(geometry.baseVertex + i).position,
        shape: brick.vertexAt(i).position,
      });
      if (i === 0) {
        bounds.$[0] = meshPool.boundsOf(first.index);
        bounds.$[1] = meshPool.boundsOf(second.index);
      }
    },
  );
  const reading = root.pipe(geometry.inject()).createComputePipeline({ compute: kernel });
  reading.dispatchWorkgroups(vertexCount);

  for (const { first: a, second: b, shape } of await output.read()) {
    expect([...a]).toEqual([...shape]);
    expect([...b]).toEqual([...shape]);
  }
  for (const { center, half } of await boxes.read()) {
    expect([...center]).toEqual([0, 0, 0]);
    expect([...half]).toEqual([1, 1.5, 2]);
  }
  const indices = await pool.indices.read();
  const own = (mesh: meshPool.Mesh) =>
    indices.slice(mesh.firstIndex, mesh.firstIndex + mesh.indexCount);
  expect(own(second)).toEqual(own(first));
  expect(new Set(own(first)).size).toBe(vertexCount);
  root.destroy();
});

it('unfolds normals, reconstructs world coordinates and evaluates GGX', async () => {
  const root = await gpuRoot();
  const result = root.createMutable(d.arrayOf(d.vec4f, 4));
  const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const pole = shading.octEncode(d.vec3f(0, 0, -1));
    result.$[0] = d.vec4f(pole, shading.octEncode(d.vec3f(0, 0, 1)));
    result.$[1] = d.vec4f(shading.octDecode(pole), shading.ggx(d.f32(1), 0.25));
    const folded = shading.octEncode(d.vec3f(-0.6, 0, -0.8));
    result.$[2] = d.vec4f(shading.octDecode(folded), shading.ggx(0.5, 0.25));
    const inverse = d.mat4x4f(
      d.vec4f(1, 0, 0, 0),
      d.vec4f(0, 1, 0, 0),
      d.vec4f(0, 0, 1, 0),
      d.vec4f(2, 0, 0, 2),
    );
    result.$[3] = d.vec4f(shading.reconstructWorldPos(d.vec2f(0.25, 0.125), 0.5, inverse), 1);
  });
  root.createComputePipeline({ compute }).dispatchWorkgroups(1);
  const [encoded, pole, folded, world] = await result.read();
  expect([...encoded]).toEqual([1, 1, 0, 0]);
  expect([...pole]).toEqual([0, 0, -1, 4]);
  expect(folded.x).toBeCloseTo(-0.6, 5);
  expect(folded.y).toBeCloseTo(0, 5);
  expect(folded.z).toBeCloseTo(-0.8, 5);
  expect(folded.w).toBeCloseTo(0.25 / 0.8125 ** 2, 5);
  expect([...world]).toEqual([0.75, 0.375, 0.25, 1]);
  root.destroy();
});

it('bakes the reserved mesh even when its frame is discarded', async () => {
  const root = await gpuRoot();
  const shape = meshes.box();
  const pool = meshPool.create(root, meshPool.roomFor([shape]));
  const host = frames.manual();
  const frame = host.begin(root.createCommandEncoder(), 0);
  const mesh = pool.add(shape, frame);
  host.settle(frame, 'discarded');
  expect(pool.meshes).toEqual([mesh]);
  const indices = await pool.indices.read();
  expect(new Set(indices).size).toBe(shape.vertexCount);
  root.destroy();
});

it('refills a mesh in place from a buffer, smaller, empty and full again, with one pipeline', async () => {
  const root = await gpuRoot();
  const ROOM = 6;
  const corners = root.createBuffer(d.arrayOf(d.vec4f, ROOM)).$usage('storage');
  const read = corners.as('readonly');
  const vertexAt = (i: number) => {
    'use gpu';
    const first = i - (i % 3);
    const a = read.$[first].xyz;
    const across = std.cross(read.$[first + 1].xyz - a, read.$[first + 2].xyz - a);
    return meshes.Vertex({ position: read.$[i].xyz, normal: std.normalize(across), uv: d.vec2f() });
  };
  const soup = (vertexCount: number): meshPool.Shape => ({
    schema: meshes.Vertex,
    topology: 'triangle-list',
    vertexCount,
    vertexAt,
  });
  const place = (points: readonly (readonly [number, number, number])[]) =>
    corners.write(points.map(([x, y, z]) => d.vec4f(x, y, z, 0)));

  const flat = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
  ] as const;
  place([...flat, ...flat]);
  const pool = meshPool.create(root, { vertices: 64, indices: 64, capacity: 2 });
  // Another mesh first, so the refills write past the start of every buffer
  const plane = pool.add(meshes.plane());
  const mesh = pool.add(soup(ROOM));

  const boxes = root.createBuffer(d.arrayOf(meshPool.Box, 3)).$usage('storage');
  const normals = root.createBuffer(d.arrayOf(d.vec3f, ROOM)).$usage('storage');
  const [bounds, out] = [boxes.as('mutable'), normals.as('mutable')];
  const before = root.pipe(pool.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      bounds.$[0] = meshPool.boundsOf(mesh.index);
    }),
  });
  const after = root.pipe(pool.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1], in: { gid: d.builtin.globalInvocationId } })(
      ({ gid }) => {
        'use gpu';
        if (gid.x === 0) {
          bounds.$[1] = meshPool.boundsOf(mesh.index);
          bounds.$[2] = meshPool.boundsOf(plane.index);
        }
        out.$[gid.x] = meshPool.vertexAt(mesh.baseVertex + gid.x).normal;
      },
    ),
  });
  before.initSync();
  after.initSync();
  const compiled = vi.spyOn(root.device, 'createComputePipeline');

  const neighbour = (await pool.indices.read()).slice(0, mesh.firstIndex);
  let nextCount = 0;
  const loop = frames.create(root, (frame) => {
    const firstPass = frame.encoder.beginComputePass();
    firstPass.setPipeline(before);
    firstPass.dispatchWorkgroups(1);
    firstPass.end();
    pool.refill(mesh, soup(nextCount), frame);
    const secondPass = frame.encoder.beginComputePass();
    secondPass.setPipeline(after);
    secondPass.dispatchWorkgroups(ROOM);
    secondPass.end();
  });
  const refilled = async (vertexCount: number) => {
    nextCount = vertexCount;
    loop.run(0);
    const [old, now, other] = (await boxes.read()).map(({ center, half }) => [
      [...center],
      [...half],
    ]);
    // The neighbour's box and indices stay
    expect(other).toEqual([
      [0, 0, 0],
      [0.5, 0, 0.5],
    ]);
    const indices = await pool.indices.read();
    expect(indices.slice(0, mesh.firstIndex)).toEqual(neighbour);
    return {
      old,
      now,
      normals: (await normals.read()).map((normal) => [...normal].map(Math.round)),
      indices: indices.slice(mesh.firstIndex, mesh.firstIndex + mesh.indexCount),
    };
  };

  const first = [
    [0.5, 0.5, 0],
    [0.5, 0.5, 0],
  ];
  // One triangle, turned to face +x. The far corners after it must not reach the box
  const side = [
    [5, 0, 0],
    [5, 2, 0],
    [5, 0, 4],
  ] as const;
  const sideBox = [
    [5, 1, 2],
    [0, 1, 2],
  ];
  place([...side, [0, 0, 0], [9, 9, 9], [0, 1, 0]]);
  const smaller = await refilled(3);
  expect(smaller).toMatchObject({ old: first, now: sideBox, indices: [0, 1, 2, 0, 0, 0] });
  expect(smaller.normals.slice(0, 3)).toEqual([
    [1, 0, 0],
    [1, 0, 0],
    [1, 0, 0],
  ]);

  const zero = [
    [0, 0, 0],
    [0, 0, 0],
  ];
  const emptied = await refilled(0);
  expect(emptied).toMatchObject({ old: sideBox, now: zero, indices: [0, 0, 0, 0, 0, 0] });

  place([...side, ...flat]);
  const full = await refilled(ROOM);
  expect(full).toMatchObject({
    old: zero,
    now: [
      [2.5, 1, 2],
      [2.5, 1, 2],
    ],
    indices: [0, 1, 2, 3, 4, 5],
  });
  expect(full.normals[ROOM - 1]).toEqual([0, 0, 1]);

  // Reusing `vertexAt` compiles no new bake pipeline across all refills
  expect(compiled).toHaveBeenCalledTimes(0);
  root.destroy();
});

it('refills an indexed shape through `indexAt`, shrinking, emptying and regrowing', async () => {
  const root = await gpuRoot();
  const VERTS = 6;
  const INDICES = 6;
  const corners = root.createReadonly(d.arrayOf(d.vec4f, VERTS), [
    d.vec4f(0, 0, 0, 0),
    d.vec4f(2, 0, 0, 0),
    d.vec4f(0, 2, 0, 0),
    d.vec4f(10, 0, 0, 0),
    d.vec4f(12, 0, 0, 0),
    d.vec4f(10, 4, 0, 0),
  ]);
  const order = root.createBuffer(d.arrayOf(d.u32, INDICES)).$usage('storage');
  const readOrder = order.as('readonly');
  const vertexAt = (i: number) => {
    'use gpu';
    return meshes.Vertex({ position: corners.$[i].xyz, normal: d.vec3f(0, 0, 1), uv: d.vec2f() });
  };
  const indexAt = (i: number) => {
    'use gpu';
    return readOrder.$[i];
  };
  const indexed = (
    vertexCount: number,
    indexCount: number,
  ): meshes.IndexedGeometry<typeof meshes.Vertex> => ({
    schema: meshes.Vertex,
    topology: 'triangle-list',
    vertexCount,
    indexCount,
    vertexAt,
    indexAt,
  });

  order.write([0, 1, 2, 3, 4, 5]);
  const pool = meshPool.create(root, { vertices: 64, indices: 64, capacity: 2 });
  pool.add(meshes.plane());
  const mesh = pool.add(indexed(VERTS, INDICES));
  const neighbour = (await pool.indices.read()).slice(0, mesh.firstIndex);

  const box = root.createMutable(meshPool.Box);
  const readBox = root.pipe(pool.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      box.$ = meshPool.boundsOf(mesh.index);
    }),
  });
  const step = async (vertexCount: number, indexCount: number) => {
    const encoder = root.createCommandEncoder();
    pool.refill(mesh, indexed(vertexCount, indexCount), encoder);
    const pass = encoder.beginComputePass();
    pass.setPipeline(readBox);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.submit();
    const indices = await pool.indices.read();
    expect(indices.slice(0, mesh.firstIndex)).toEqual(neighbour);
    const { center, half } = await box.read();
    return {
      indices: indices.slice(mesh.firstIndex, mesh.firstIndex + mesh.indexCount),
      box: [[...center], [...half]],
    };
  };

  // Fewer indices than vertices, referencing the upper triangle in reverse order
  order.write([5, 4, 3, 0, 1, 2]);
  expect(await step(VERTS, 3)).toEqual({
    indices: [5, 4, 3, 0, 0, 0],
    box: [
      [6, 2, 0],
      [6, 2, 0],
    ],
  });

  // Zero indices empties the mesh with a finite zero box even while vertexCount is positive
  expect(await step(VERTS, 0)).toEqual({
    indices: [0, 0, 0, 0, 0, 0],
    box: [
      [0, 0, 0],
      [0, 0, 0],
    ],
  });

  // Regrow back to all 6 indices
  order.write([2, 1, 0, 5, 4, 3]);
  expect(await step(VERTS, INDICES)).toEqual({
    indices: [2, 1, 0, 5, 4, 3],
    box: [
      [6, 2, 0],
      [6, 2, 0],
    ],
  });
  root.destroy();
});

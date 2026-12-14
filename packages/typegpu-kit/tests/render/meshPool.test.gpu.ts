import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { meshes } from '@typegpu/kit/geometry';
import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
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

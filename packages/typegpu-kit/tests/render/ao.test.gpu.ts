import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import { mat4 } from 'wgpu-matrix';
import * as bindings from '../../src/bindings.ts';
import * as cameras from '../../src/cameras.ts';
import * as ao from '../../src/render/ao.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';

const SIZE = 64;

const Vertex = d.struct({ position: d.vec4f, normal: d.vec3f });
type Vec3 = readonly [number, number, number];

/** A quad from `origin` along `u` and `v`, facing along `u × v`. */
const quad = (origin: Vec3, u: Vec3, v: Vec3): passes.Drawing<typeof Vertex, unknown> => {
  const o = d.vec3f(...origin);
  const a = d.vec3f(...u);
  const b = d.vec3f(...v);
  return {
    Vertex,
    at: (vertexIndex: number) => {
      'use gpu';
      const xs = [0, 1, 0, 0, 1, 1];
      const ys = [0, 0, 1, 1, 0, 1];
      const world = o + a * d.f32(xs[vertexIndex]) + b * d.f32(ys[vertexIndex]);
      return Vertex({
        position: cameras.current.$.viewProjection * d.vec4f(world, 1),
        normal: std.normalize(std.cross(a, b)),
      });
    },
    pixelOf: () => {
      'use gpu';
      return 0;
    },
    color: passes.output(d.vec4f, {
      write: () => {
        'use gpu';
        return d.vec4f(1);
      },
    }),
    primitive: { cullMode: 'none' },
    draw: (pass) => pass.draw(6),
  };
};

const floor = quad([-10, 0, 10], [20, 0, 0], [0, 0, -20]);
const wall = quad([0, 0, 10], [0, 0, -20], [0, 10, 0]);

/** Visibility at the middle of the occlusion of `shapes` seen from `eye`, looking at the origin. */
async function visibilityAt(
  root: TgpuRoot,
  eye: Vec3,
  shapes: readonly passes.Drawing<typeof Vertex, unknown>[],
  normals: boolean,
  projection = mat4.perspective(0.8, 1, 0.1, 100),
  reversed = false,
) {
  const view = cameras.custom(root, { reversed });
  const up: Vec3 = eye[0] === 0 && eye[2] === 0 ? [0, 0, -1] : [0, 1, 0];
  view.write(mat4.lookAt(eye, [0, 0, 0], up), projection);

  const early = targets.create(
    root,
    { width: SIZE, height: SIZE },
    {
      normal: { format: 'rg16float', sampled: true },
      depth: { format: 'depth32float', sampled: true },
    },
  );
  early.fit();
  const prepass = (
    normals
      ? passes.create(root, {
          outputs: { normal: { target: early.normal, write: ao.normal } },
          depth: early.depth,
          reversed,
        })
      : passes.create(root, { depth: early.depth, reversed })
  ).pipe(view.inject());
  const drawn = shapes.map((shape) => prepass.add(shape as never));
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    ...(normals && { normal: early.normal }),
  });
  await Promise.all([occlusion.initAsync(), prepass.initAsync()]);

  const encoder = root.createCommandEncoder();
  prepass.record(encoder, drawn);
  occlusion.record(encoder);
  encoder.submit();

  const halves = await pixels(root, occlusion.output);
  const middle = (SIZE / 2) * SIZE + SIZE / 2;
  return {
    visibility: halves[middle * 2],
    distance: halves[middle * 2 + 1],
    halves,
    view,
    occlusion,
  };
}

for (const normals of [false, true]) {
  const from = normals ? 'from the normal output' : 'from depth';

  it(`sees an open floor as unoccluded, and its distance, with normals ${from}`, async () => {
    const root = await gpuRoot();
    const above = await visibilityAt(root, [0, 4, 0], [floor], normals);
    expect(above.visibility).toBeGreaterThan(0.98);
    expect(above.distance).toBeCloseTo(4, 1);

    const slanted = await visibilityAt(root, [3, 2, 3], [floor], normals);
    expect(slanted.visibility).toBeGreaterThan(0.98);
    root.destroy();
  });

  it(`darkens a right-angled corner, with normals ${from}`, async () => {
    const root = await gpuRoot();
    const { visibility } = await visibilityAt(root, [2, 1.5, 2], [floor, wall], normals);
    expect(visibility).toBeLessThan(0.7);
    expect(visibility).toBeGreaterThan(0.03);
    root.destroy();
  });
}

it('sees the same floor and corner through an orthographic view', async () => {
  const root = await gpuRoot();
  const flat = mat4.ortho(-3, 3, -3, 3, 0.1, 100);
  const above = await visibilityAt(root, [0, 4, 0], [floor], false, flat);
  expect(above.visibility).toBeGreaterThan(0.98);
  expect(above.distance).toBeCloseTo(4, 1);

  const slanted = await visibilityAt(root, [3, 2, 3], [floor], false, flat);
  expect(slanted.visibility).toBeGreaterThan(0.98);

  const { visibility } = await visibilityAt(root, [2, 1.5, 2], [floor, wall], false, flat);
  expect(visibility).toBeLessThan(0.7);
  expect(visibility).toBeGreaterThan(0.03);
  root.destroy();
});

it('reads the occlusion at a world position through ao.at', async () => {
  const root = await gpuRoot();
  const { visibility, view, occlusion } = await visibilityAt(
    root,
    [2, 1.5, 2],
    [floor, wall],
    false,
  );

  const points = [d.vec3f(0.02, 0, 0), d.vec3f(1, 0, 0.5), d.vec3f(0, 3, 0), d.vec3f(0.6, 0.6, 0)];
  const out = root.createBuffer(d.arrayOf(d.f32, 4)).$usage('storage');
  const written = out.as('mutable');
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const at = [points[0], points[1], points[2], points[3]];
    for (let i = 0; i < 4; i++) written.$[i] = ao.at(at[i]);
  });
  const shared = bindings.share(root, [occlusion]);
  const pipeline = root
    .pipe(view.inject())
    .pipe(occlusion.inject())
    .pipe(shared.inject())
    .createComputePipeline({ compute: kernel });
  pipeline.with(shared.group()).dispatchWorkgroups(1);
  const [crease, open, onWall, inAir] = await out.read();

  // By the crease as the texture holds it, open floor, and two points no texel holds
  expect(crease).toBeCloseTo(visibility, 1);
  expect(open).toBeGreaterThan(0.98);
  expect(onWall).toBeGreaterThan(0.9);
  expect(inAir).toBe(1);
  root.destroy();
});

async function pixels(root: TgpuRoot, texture: ao.Occlusion) {
  const bytesPerRow = SIZE * 4;
  const buffer = root.device.createBuffer({
    size: bytesPerRow * SIZE,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const copy = root.device.createCommandEncoder();
  copy.copyTextureToBuffer({ texture: root.unwrap(texture) }, { buffer, bytesPerRow }, [
    SIZE,
    SIZE,
  ]);
  root.device.queue.submit([copy.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const halves = new Float16Array(buffer.getMappedRange().slice(0));
  buffer.destroy();

  return halves;
}

it('keeps the sky fully visible at an infinite reversed far plane', async () => {
  const root = await gpuRoot();
  const projection = mat4.perspectiveReverseZ(0.8, 1, 0.1, Infinity);
  const sky = await visibilityAt(root, [0, 4, 0], [], false, projection, true);
  expect(sky.visibility).toBe(1);
  expect(sky.distance).toBe(0);
  root.destroy();
});

it('keeps wide-FOV walls, grazing floors, depth steps and infinite reversed silhouettes clean', async () => {
  const root = await gpuRoot();

  // Wide ~109 deg horizontal FOV so x/z approaches 1.4 near screen edges
  const wide = mat4.perspective(1.33, 16 / 9, 0.1, 100);
  const front = quad([-40, -20, 0], [80, 0, 0], [0, 40, 0]);
  const reversed = mat4.perspectiveReverseZ(0.9, 1, 0.1, Infinity);
  const slab = quad([-1, 0, 1], [2, 0, 0], [0, 0, -2]);
  const row = Math.floor(SIZE / 2);

  for (const normals of [false, true]) {
    const edge = await visibilityAt(root, [0, 0, 3], [front], normals, wide);
    for (const col of [4, SIZE / 2, SIZE - 5]) {
      const vis = edge.halves[(row * SIZE + col) * 2];
      expect(vis).toBeGreaterThan(0.98);
      expect(vis).toBeLessThanOrEqual(1);
    }

    const sil = await visibilityAt(root, [0, 3, 2], [slab], normals, reversed, true);
    let sawSolid = false;
    let sawSky = false;
    for (let i = 0; i < SIZE * SIZE; i++) {
      const vis = sil.halves[i * 2];
      const dist = sil.halves[i * 2 + 1];
      expect(Number.isFinite(vis)).toBe(true);
      expect(Number.isFinite(dist)).toBe(true);
      expect(vis).toBeGreaterThanOrEqual(0.03);
      expect(vis).toBeLessThanOrEqual(1);
      if (dist > 0) sawSolid = true;
      else sawSky = true;
    }
    expect(sawSolid && sawSky).toBe(true);
  }

  // Grazing open floor stays unoccluded; 30 cm depth drop at 10 m does not bleed across the edge
  const ground = quad([-40, 0, 40], [80, 0, 0], [0, 0, -80]);
  const grazing = await visibilityAt(root, [0, 0.8, 12], [ground], true, wide);
  for (let i = 0; i < SIZE * SIZE; i++) {
    if (grazing.halves[i * 2 + 1] > 0) expect(grazing.halves[i * 2]).toBeGreaterThan(0.95);
  }

  const foreground = quad([-10, -10, 0], [10, 0, 0], [0, 20, 0]);
  const background = quad([0, -10, -0.3], [10, 0, 0], [0, 20, 0]);
  const step = await visibilityAt(root, [0, 0, 10], [foreground, background], true);
  expect(step.halves[(row * SIZE + (SIZE / 2 - 1)) * 2]).toBeGreaterThan(0.98);
  root.destroy();
});

it('projects ao.at through the occlusion camera, rejects off-frustum points and returns 1 while disabled', async () => {
  const root = await gpuRoot();
  const overscan = mat4.perspective(0.8, 1, 1.5, 10);
  overscan[0] /= 1.25;
  overscan[5] /= 1.25;
  const { visibility, occlusion } = await visibilityAt(
    root,
    [2, 1.5, 2],
    [floor, wall],
    true,
    overscan,
  );

  const mainView = cameras.custom(root);
  mainView.write(
    mat4.lookAt([2, 1.5, 2], [0, 0, 0], [0, 1, 0]),
    mat4.perspective(0.8, 1, 0.1, 100),
  );

  const points = [
    d.vec3f(0.02, 0, 0), // crease at origin
    d.vec3f(1, 0, 0.5), // open floor
    d.vec3f(12, 0, -12), // outside XY frustum
    d.vec3f(1.8, 1.35, 1.8), // before prepass near plane (1.5)
    d.vec3f(-6, -4.5, -6), // past prepass far plane (10)
  ];
  const out = root.createBuffer(d.arrayOf(d.f32, 5)).$usage('storage');
  const written = out.as('mutable');
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const at = [points[0], points[1], points[2], points[3], points[4]];
    for (let i = 0; i < 5; i++) written.$[i] = ao.at(at[i]);
  });
  const shared = bindings.share(root, [occlusion]);
  root
    .pipe(mainView.inject())
    .pipe(shared.inject())
    .createComputePipeline({ compute: kernel })
    .with(shared.group())
    .dispatchWorkgroups(1);
  const [crease, open, offXy, beforeNear, pastFar] = await out.read();

  expect(crease).toBeCloseTo(visibility, 1);
  expect(open).toBeGreaterThan(0.98);
  expect([offXy, beforeNear, pastFar]).toEqual([1, 1, 1]);

  // Disabled from frame 1 (unmeasured region) also returns 1 without invalid clamp bounds
  const early = targets.create(
    root,
    { width: SIZE, height: SIZE },
    { depth: { format: 'depth32float', sampled: true } },
  );
  early.fit();
  const off = ao.create(root, { camera: mainView, depth: early.depth, enabled: () => false });
  const encoder = root.createCommandEncoder();
  off.record(encoder);
  encoder.submit();
  const offShared = bindings.share(root, [off]);
  root
    .pipe(mainView.inject())
    .pipe(offShared.inject())
    .createComputePipeline({ compute: kernel })
    .with(offShared.group())
    .dispatchWorkgroups(1);
  expect((await out.read())[0]).toBe(1);
  root.destroy();
});

it('traces an open floor and a corner through ao.from custom callbacks', async () => {
  const root = await gpuRoot();
  const near = 0.1;
  const far = 100;
  const tanHalf = Math.tan(0.4);
  const projection = mat4.perspective(0.8, 1, near, far);
  const view = cameras.custom(root);
  const early = targets.create(
    root,
    { width: SIZE, height: SIZE },
    { depth: { format: 'depth32float', sampled: true } },
  );
  early.fit();
  const prepass = passes.create(root, { depth: early.depth, camera: view });
  const drawnFloor = prepass.add(floor as never);
  const drawnWall = prepass.add(wall as never);

  const occlusion = ao.from(root, {
    region: { width: SIZE, height: SIZE },
    shared: [early.depth],
    depthAt: (uv) => {
      'use gpu';
      const p = std.clamp(d.vec2i(uv * SIZE), d.vec2i(), d.vec2i(SIZE - 1));
      return std.textureLoad(early.depth.$, p, 0);
    },
    toEye: (z) => {
      'use gpu';
      if (z >= 1) return d.f32(0);
      return (near * far) / (far - z * (far - near));
    },
    viewPosition: (uv, z) => {
      'use gpu';
      const dist = (near * far) / (far - z * (far - near));
      const ndc = uv * d.vec2f(2, -2) + d.vec2f(-1, 1);
      return d.vec3f(ndc * (tanHalf * dist), dist);
    },
    radiusPixels: (dist, _uv, reach) => {
      'use gpu';
      return (reach * (SIZE / 2)) / (dist * tanHalf);
    },
  });
  await Promise.all([occlusion.initAsync(), prepass.initAsync()]);

  const measure = async (eye: Vec3, shapes: readonly passes.Drawn[]) => {
    const up: Vec3 = eye[0] === 0 && eye[2] === 0 ? [0, 0, -1] : [0, 1, 0];
    view.write(mat4.lookAt(eye, [0, 0, 0], up), projection);
    const encoder = root.createCommandEncoder();
    prepass.record(encoder, shapes);
    occlusion.record(encoder);
    encoder.submit();
    const halves = await pixels(root, occlusion.output);
    return halves[((SIZE / 2) * SIZE + SIZE / 2) * 2];
  };

  expect(await measure([0, 4, 0], [drawnFloor])).toBeGreaterThan(0.98);
  const corner = await measure([2, 1.5, 2], [drawnFloor, drawnWall]);
  expect(corner).toBeLessThan(0.7);
  expect(corner).toBeGreaterThan(0.03);
  root.destroy();
});

it('accumulates temporally across panning, clears trails, resets and handles off-center ortho', async () => {
  const root = await gpuRoot();
  const early = targets.create(
    root,
    { width: SIZE, height: SIZE },
    {
      normal: { format: 'rg16float', sampled: true },
      depth: { format: 'depth32float', sampled: true },
    },
  );
  early.fit();

  const projected: [number, number, number] = [0, 0, 0];
  const sampleAt = (view: cameras.CustomCamera, point: Vec3, halves: Float16Array) => {
    expect(view.projectAt(point, projected)).toBe(true);
    const px = Math.max(0, Math.min(SIZE - 1, Math.floor(projected[0] * SIZE)));
    const py = Math.max(0, Math.min(SIZE - 1, Math.floor(projected[1] * SIZE)));
    return { vis: halves[(py * SIZE + px) * 2], px };
  };

  const view = cameras.custom(root);
  const perspective = mat4.perspective(0.8, 1, 0.1, 100);
  const eye: Vec3 = [2, 1.5, 2];
  const prepass = passes.create(root, {
    outputs: { normal: { target: early.normal, write: ao.normal } },
    depth: early.depth,
    camera: view,
  });
  const drawnFloor = prepass.add(floor as never);
  const drawnWall = prepass.add(wall as never);
  const occlusion = ao.create(root, { camera: view, depth: early.depth, normal: early.normal });
  await Promise.all([occlusion.initAsync(), prepass.initAsync()]);

  const render = async (
    from: Vec3,
    target: Vec3,
    projection: Float32Array,
    shapes: readonly passes.Drawn[],
  ) => {
    view.write(mat4.lookAt(from, target, [0, 1, 0]), projection);
    const encoder = root.createCommandEncoder();
    prepass.record(encoder, shapes);
    occlusion.record(encoder);
    encoder.submit();
    return pixels(root, occlusion.output);
  };

  // Stationary convergence
  let prev = 0;
  let last = 0;
  for (let i = 0; i < 12; i++) {
    prev = last;
    last = sampleAt(
      view,
      [0.02, 0, 0],
      await render(eye, [0, 0, 0], perspective, [drawnFloor, drawnWall]),
    ).vis;
  }
  expect(last).toBeLessThan(0.7);
  expect(last).toBeGreaterThan(0.03);
  expect(Math.abs(last - prev)).toBeLessThan(0.02);

  // Off-center pan shifts the corner well away from screen centre while keeping it darkened
  let target: Vec3 = [0, 0, 0];
  let shiftedPx = SIZE / 2;
  for (let i = 1; i <= 4; i++) {
    target = [i * 0.15, 0, -i * 0.15];
    const hit = sampleAt(
      view,
      [0.02, 0, 0],
      await render(eye, target, perspective, [drawnFloor, drawnWall]),
    );
    expect(Number.isFinite(hit.vis)).toBe(true);
    expect(hit.vis).toBeLessThan(0.75);
    shiftedPx = hit.px;
  }
  expect(Math.abs(shiftedPx - SIZE / 2)).toBeGreaterThan(4);

  // Removing the wall clears trails; restoring it with reset() reflects the corner immediately
  await render(eye, target, perspective, [drawnFloor]);
  expect(
    sampleAt(view, [0.02, 0, 0], await render(eye, target, perspective, [drawnFloor])).vis,
  ).toBeGreaterThan(0.95);
  occlusion.reset();
  expect(
    sampleAt(view, [0.02, 0, 0], await render(eye, target, perspective, [drawnFloor, drawnWall]))
      .vis,
  ).toBeLessThan(0.7);

  // Off-center orthographic panning exercises cameras.rayOf world reconstruction
  const offOrtho = mat4.ortho(-1, 5, -1, 5, 0.1, 100);
  occlusion.reset();
  let orthoHalves!: Float16Array;
  for (let i = 0; i < 6; i++) {
    orthoHalves = await render(
      [2 + i * 0.08, 1.5, 2 - i * 0.08],
      [i * 0.08, 0, -i * 0.08],
      offOrtho,
      [drawnFloor, drawnWall],
    );
  }
  const orthoCrease = sampleAt(view, [0.02, 0, 0], orthoHalves).vis;
  expect(Number.isFinite(orthoCrease)).toBe(true);
  expect(orthoCrease).toBeLessThan(0.75);
  expect(orthoCrease).toBeGreaterThan(0.03);
  expect(sampleAt(view, [1.5, 0, 1], orthoHalves).vis).toBeGreaterThan(0.95);

  root.destroy();
});

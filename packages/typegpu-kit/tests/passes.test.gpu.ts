import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import { mat4 } from 'wgpu-matrix';
import * as cameras from '../src/cameras.ts';
import * as frames from '../src/frames.ts';
import * as history from '../src/history.ts';
import * as passes from '../src/passes.ts';
import * as pipelines from '../src/pipelines.ts';
import * as targets from '../src/targets.ts';

const SIZE = 32;
const size = { width: SIZE, height: SIZE };

async function read(root: TgpuRoot, texture: GPUTexture, bytes: number, layer = 0) {
  const row = 256;
  const buffer = root.device.createBuffer({
    size: row * SIZE,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = root.device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture, origin: { z: layer } }, { buffer, bytesPerRow: row }, [
    SIZE,
    SIZE,
  ]);
  root.device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const data = buffer.getMappedRange().slice(0);
  buffer.destroy();
  return (x: number, y: number) => new DataView(data, y * row + x * bytes);
}

const Corner = d.struct({ position: d.vec4f });

const flat = (depth: number) =>
  ({
    ...passes.fullScreen,
    at: (vertexIndex: number, _instanceIndex: number) => {
      'use gpu';
      const vertex = passes.fullScreen.at(vertexIndex, 0);
      vertex.position.z = depth;
      return vertex;
    },
  }) as const;

// Triangles at offsets kept in a history, under a camera that keeps last frame's view
const Vertex = d.struct({ position: d.vec4f, id: d.u32 });
const offsets = tgpu.accessor(d.arrayOf(d.vec3f, 2));

it('writes motion from last frame’s camera and instances, without the jitter', async () => {
  const root = await gpuRoot();
  const screen = targets.create(root, size, {
    hdr: { format: 'rgba8unorm' },
    motion: { format: 'rg32float' },
    id: { format: 'r32uint' },
    depth: { format: 'depth24plus' },
  });
  // Temporal antialiasing's part: an offset in clip space, new every frame
  const jitter = root.createUniform(d.vec2f);
  const view = cameras.custom(root);
  /** A view from x along the x axis, without perspective. */
  const lookFrom = (x: number) => view.write(mat4.translation([-x, 0, 0]), mat4.identity());
  lookFrom(0);
  const pass = passes.create(root, {
    color: screen.hdr,
    depth: screen.depth,
    motion: screen.motion,
    camera: view,
    outputs: {
      id: {
        target: screen.id,
        clearColor: [0xffffffff, 0, 0, 0],
        write: (_color: d.v4f, vertex: { id: number }) => {
          'use gpu';
          return d.vec4u(vertex.id);
        },
      },
    },
    jitter: (position) => {
      'use gpu';
      return position + d.vec4f(jitter.$ * position.w, 0, 0);
    },
  });
  const at0 = [d.vec3f(-0.3, 0, 0), d.vec3f(0.5, 0, 0)];
  const now = root.createReadonly(d.arrayOf(d.vec3f, 2), at0);
  const before = root.createReadonly(d.arrayOf(d.vec3f, 2), at0);
  const placed = {
    at: at0,
    shown: at0,
    /** Writes where the instances are, and where the last frame drew them. */
    write() {
      now.write(this.at);
      before.write(this.shown);
      this.shown = this.at;
    },
  };
  const meshes = passes
    .drawing({
      Vertex,
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        const corners = [
          d.vec3f(-0.25, -0.25, 0.5),
          d.vec3f(0.25, -0.25, 0.5),
          d.vec3f(0, 0.25, 0.5),
        ];
        const world = corners[vertexIndex] + offsets.$[instanceIndex];
        return Vertex({ position: cameras.toClip(world), id: instanceIndex + 1 });
      },
      pixelOf: () => {
        'use gpu';
        return d.vec4f(0.5, 0.5, 0.5, 1);
      },
      draw: (into) => into.draw(3, 2),
    })
    .pipe((cfg) => cfg.with(offsets, history.temporal(now, before)));
  const glow = passes.drawing({
    ...passes.fullScreen,
    pixelOf: () => {
      'use gpu';
      return d.vec4f(0.25, 0, 0, 0);
    },
    only: 'color',
    blend: pipelines.blend.add,
  });
  pass.add(meshes, glow);

  const loop = frames.create(root, (frame) => {
    placed.write();
    pass.record(frame);
  });
  const frame = async (pan: number, shake: d.v2f) => {
    jitter.write(shake);
    lookFrom(pan);
    loop.run(0);
    const motions = await read(root, root.unwrap(screen.motion.output), 8);
    const ids = await read(root, root.unwrap(screen.id.output), 4);
    return {
      motion: (x: number, y: number) => motions(x, y).getFloat32(0, true),
      id: (x: number, y: number) => ids(x, y).getUint32(0, true),
    };
  };

  // The first instance moves left by 0.2 while the camera holds still
  placed.at = [d.vec3f(-0.5, 0, 0), d.vec3f(0.5, 0, 0)];
  const first = await frame(0, d.vec2f(0.03, -0.02));
  // Then the camera pans right by 0.1 while the instances hold still, under another jitter
  const second = await frame(0.1, d.vec2f(-0.03, 0.02));
  const third = await frame(0.1, d.vec2f(0.01, 0.01));

  // The triangles' middles are at pixels 8 and 24, and at 6 and 22 after the pan. In UV:
  expect([first.motion(8, 17), first.motion(24, 17)]).toEqual([
    expect.closeTo(0.1, 5),
    expect.closeTo(0, 5),
  ]);
  for (const x of [6, 22]) {
    expect(second.motion(x, 17)).toBeCloseTo(0.05, 5);
    expect(third.motion(x, 17)).toBeCloseTo(0, 5);
  }
  // The glow, over everything, left motion and ids alone
  expect([first.motion(16, 4), first.id(16, 4)]).toEqual([16384, 0xffffffff]);
  expect([first.id(8, 17), first.id(24, 17)]).toEqual([1, 2]);
  const colors = await read(root, root.unwrap(screen.hdr.output), 4);
  expect(Math.abs(colors(6, 17).getUint8(0) - 191)).toBeLessThanOrEqual(1);
  expect(colors(16, 4).getUint8(0)).toBe(64);
  expect(await root.takeErrors()).toEqual([]);
  root.destroy();
});

it('leaves in an output what the drawing’s `pixelOf` returned beside its colour', async () => {
  const root = await gpuRoot();
  const screen = targets.create(root, size, {
    color: { format: 'rgba8unorm' },
    rough: { format: 'r32float' },
  });
  const pass = passes.create(root, {
    color: screen.color,
    outputs: {
      rough: {
        target: screen.rough,
        write: (_color: d.v4f, _vertex: unknown, pixel: { roughness: number }) => {
          'use gpu';
          return d.vec4f(pixel.roughness, 0, 0, 1);
        },
      },
    },
  });
  const Surface = d.struct({ color: d.vec4f, roughness: d.f32 });
  pass.add(
    passes.drawing({
      ...flat(0.5),
      pixelOf: (corner) => {
        'use gpu';
        return Surface({ color: d.vec4f(1), roughness: std.floor(corner.position.x) });
      },
    }),
  );
  await pass.initAsync();
  const encoder = root.createCommandEncoder();
  pass.record(encoder);
  encoder.submit();
  const rough = await read(root, root.unwrap(screen.rough.output), 4);
  expect(rough(13, 4).getFloat32(0, true)).toBe(13);
  expect(await root.takeErrors()).toEqual([]);
  root.destroy();
});

const left = (vertex: d.Infer<typeof passes.ScreenVertex>) => {
  'use gpu';
  return vertex.position.x < SIZE / 2;
};

it('writes depth alone with the bias, and casts a cut-out into it', async () => {
  const root = await gpuRoot();
  const { biased, map } = targets.create(root, size, {
    biased: { format: 'depth32float' },
    map: { format: 'depth32float' },
  });
  const shadow = passes.create(root, { depth: biased, bias: { constant: 64 } });
  shadow.add(
    passes.drawing(flat(0.75)),
    passes.drawing({
      ...flat(0.75),
      cutout: left,
      pixelOf: () => {
        'use gpu';
        return d.vec4f(0.5);
      },
      depthOf: (pixel) => {
        'use gpu';
        return pixel.x;
      },
    }),
  );
  const caster = passes.create(root, { depth: map });
  caster.add(passes.drawing({ ...flat(0.75), cutout: left }));
  const encoder = root.createCommandEncoder();
  shadow.record(encoder);
  caster.record(encoder);
  encoder.submit();

  const texel = async (target: passes.DepthTarget, x: number) =>
    (await read(root, root.unwrap(target.output), 4))(x, 4).getFloat32(0, true);
  // 64 steps of 2^-23 on the written depth; the rasterised one gets its own share of them
  expect(await texel(biased, 4)).toBeCloseTo(0.75, 5);
  expect(await texel(biased, 28)).toBeCloseTo(0.5 + 64 * 2 ** -23, 7);
  expect(await texel(map, 4)).toBe(1);
  expect(await texel(map, 28)).toBeCloseTo(0.75, 5);
  root.destroy();
});

// Sampled through a view of the depth alone, which a format with stencil needs
it.for(['depth32float', 'depth24plus-stencil8'] as const)(
  'samples %s through shared while testing against it',
  async (format) => {
    const root = await gpuRoot();
    const { color, depth } = targets.create(root, size, {
      color: { format: 'rgba8unorm' },
      depth: { format, sampled: true },
    });
    const seed = passes.create(root, { depth });
    seed.add(passes.drawing(flat(0.75)));
    const tested = passes.create(root, { color, depth, depthReadOnly: true, shared: [depth] });
    const reading = (at: number) =>
      passes.drawing({
        ...flat(at),
        pixelOf: (corner) => {
          'use gpu';
          return d.vec4f(std.textureLoad(depth.$, d.vec2i(corner.position.xy), 0), 0, 0, 1);
        },
      });
    const [near, far] = [reading(0.5), reading(0.9)];

    const encoder = root.createCommandEncoder();
    seed.record(encoder);
    tested.record(encoder, { drawings: [near] });
    encoder.submit();
    const shown = await read(root, root.unwrap(color.output), 4);
    expect(shown(4, 4).getUint8(0)).toBe(191);
    // The near one wrote no depth, and the far one is behind what the depth holds
    const again = root.createCommandEncoder();
    tested.record(again, { drawings: [far] });
    again.submit();
    expect((await read(root, root.unwrap(color.output), 4))(4, 4).getUint8(0)).toBe(0);
    expect(await root.takeErrors()).toEqual([]);
    root.destroy();
  },
);

// Covers the right half, nearer than what the tests draw beside it
const tint = tgpu.slot(d.vec3f());
const near = passes.drawing({
  ...flat(0.5),
  cutout: left,
  pixelOf: () => {
    'use gpu';
    return d.vec4f(tint.$, 1);
  },
});

it('draws a TypeGPU pipeline of your own beside kit drawings', async () => {
  const root = await gpuRoot();
  const screen = targets.create(root, size, {
    color: { format: 'rgba8unorm' },
    depth: { format: 'depth24plus' },
  });
  const scene = passes.create(root, screen).pipe((cfg) => cfg.with(tint, d.vec3f(1, 0, 0)));
  const own: passes.Drawing = (pass) => {
    const pipeline = root.pipe(pass.inject()).createRenderPipeline({
      ...pass.state,
      vertex: ({ $vertexIndex }) => {
        'use gpu';
        const corners = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];
        return { $position: d.vec4f(corners[$vertexIndex], 0.75, 1) };
      },
      fragment: () => {
        'use gpu';
        return { color: d.vec4f(tint.$, 1) };
      },
    });
    return {
      draw(into) {
        into.setPipeline(pipeline);
        into.draw(3);
      },
      initAsync: (compile = pipelines.compile) => compile([pipeline]),
    };
  };
  scene.add(
    near.pipe((cfg) => cfg.with(tint, d.vec3f(0, 1, 0))),
    own,
  );
  await scene.initAsync();

  const encoder = root.createCommandEncoder();
  scene.record(encoder);
  encoder.submit();
  const shown = await read(root, root.unwrap(screen.color.output), 4);
  // Both test the pass's depth, so the kit's nearer drawing covers yours, though drawn first
  expect(shown(4, 4).getUint32(0, true)).toBe(0xff0000ff);
  expect(shown(28, 4).getUint32(0, true)).toBe(0xff00ff00);
  expect(await root.takeErrors()).toEqual([]);
  root.destroy();
});

// Each quarter of the width has four vertices, so the indices alone say which one a draw covers
const quarterAt = (vertexIndex: number, _instanceIndex: number) => {
  'use gpu';
  const x = std.intdiv(vertexIndex, d.u32(4)) + (vertexIndex & 1);
  const corner = d.vec2f(d.f32(x) * 0.5 - 1, d.f32(vertexIndex & 2) - 1);
  return Corner({ position: d.vec4f(corner, 0, 1) });
};

it('reads the indices of each drawing in a pass, and of a pipeline of your own', async () => {
  const root = await gpuRoot();
  const screen = targets.create(root, size, { color: { format: 'rgba8unorm' } });
  const scene = passes.create(root, screen);
  const over = (quarter: number) =>
    root
      .createBuffer(
        d.arrayOf(d.u32, 6),
        [0, 1, 2, 2, 1, 3].map((k) => quarter * 4 + k),
      )
      .$usage('index');
  const drawing = (quarter: number) =>
    passes.drawing({
      Vertex: Corner,
      at: quarterAt,
      pixelOf: () => {
        'use gpu';
        return d.vec4f(1, 0, 0, 1);
      },
      indices: over(quarter),
      draw: (pass) => pass.drawIndexed(6),
    });
  const pipeline = root
    .createRenderPipeline({
      ...scene.state,
      vertex: ({ $vertexIndex }) => {
        'use gpu';
        return { $position: quarterAt($vertexIndex, 0).position };
      },
      fragment: () => {
        'use gpu';
        return { color: d.vec4f(0, 1, 0, 1) };
      },
    })
    .withIndexBuffer(over(3));
  const [first, second] = [drawing(0), drawing(1)];
  await pipelines.compile([first(scene), second(scene), pipeline]);

  const encoder = root.createCommandEncoder();
  const begun = scene.begin(encoder);
  scene.draw(begun, first);
  scene.draw(begun, second);
  begun.setPipeline(pipeline);
  begun.drawIndexed(6);
  begun.end();
  encoder.submit();
  const shown = await read(root, root.unwrap(screen.color.output), 4);
  expect([4, 12, 20, 28].map((x) => shown(x, 4).getUint32(0, true))).toEqual([
    0xff0000ff, 0xff0000ff, 0, 0xff00ff00,
  ]);
  expect(await root.takeErrors()).toEqual([]);
  root.destroy();
});

it('draws kit drawings in a render pass of your own', async () => {
  const root = await gpuRoot();
  const { color, depth, picture } = targets.create(root, size, {
    color: { format: 'rgba8unorm' },
    depth: { format: 'depth24plus' },
    picture: { format: 'rgba8unorm', sampled: true },
  });
  const scene = passes
    .create(root, { color, depth, shared: [picture] })
    .pipe((cfg) => cfg.with(tint, d.vec3f(0, 1, 0)));
  const behind = passes.drawing({
    ...flat(0.75),
    pixelOf: (corner) => {
      'use gpu';
      return std.textureLoad(picture.$, d.vec2i(corner.position.xy), 0);
    },
  });
  await pipelines.compile([near(scene), behind(scene)]);

  const encoder = root.createCommandEncoder();
  const clear = { loadOp: 'clear', storeOp: 'store' } as const;
  encoder
    .beginRenderPass({
      colorAttachments: [{ view: picture.view, clearValue: [1, 0, 0, 1], ...clear }],
    })
    .end();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{ view: color.view, ...clear }],
    depthStencilAttachment: {
      view: depth.view,
      depthClearValue: 1,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
    },
  });
  scene.draw(pass, near);
  scene.draw(pass, behind);
  pass.end();
  encoder.submit();
  const shown = await read(root, root.unwrap(color.output), 4);
  expect(shown(4, 4).getUint32(0, true)).toBe(0xff0000ff);
  expect(shown(28, 4).getUint32(0, true)).toBe(0xff00ff00);
  expect(await root.takeErrors()).toEqual([]);
  root.destroy();
});

it('draws into the layer each pass is for, through the view of that layer', async () => {
  const root = await gpuRoot();
  const { depth } = targets.create(root, size, {
    depth: { format: 'depth16unorm', layers: 3 },
  });
  const views = cameras.layered(root, 3);
  const projection = mat4.ortho(-2, 2, -2, 2, 0, 10);
  for (const k of [0, 1, 2]) {
    const x = k === 1 ? 0 : 20;
    views.write(k, mat4.lookAt([x, 0, 5], [x, 0, 0], [0, 1, 0]), projection);
  }
  const casters = passes.create(root, { depth, camera: views });
  casters.add(
    passes.drawing({
      Vertex: Corner,
      at: (vertexIndex) => {
        'use gpu';
        const corners = [d.vec3f(-1, -1, 0), d.vec3f(1, -1, 0), d.vec3f(0, 1, 0)];
        return Corner({ position: cameras.toClip(corners[vertexIndex]) });
      },
      draw: (pass) => pass.draw(3),
    }),
  );
  const encoder = root.createCommandEncoder();
  casters.record(encoder);
  encoder.submit();

  const depthAt = async (layer: number, x: number, y: number) =>
    (await read(root, root.unwrap(depth.output), 2, layer))(x, y).getUint16(0, true) / 0xffff;
  // The eye is 5 from the triangle, half way through the depth range
  expect(await depthAt(1, SIZE / 2, SIZE / 2)).toBeCloseTo(0.5, 3);
  expect(await depthAt(1, 1, 1)).toBe(1);
  expect(await depthAt(0, SIZE / 2, SIZE / 2)).toBe(1);
  expect(await depthAt(2, SIZE / 2, SIZE / 2)).toBe(1);
  expect(await root.takeErrors()).toEqual([]);
  root.destroy();
});

it('takes a pipeline of your own through `state`, into targets of every type', async () => {
  const root = await gpuRoot();
  const t = targets.create(root, size, {
    hdr: { format: 'rgba8unorm' },
    id: { format: 'r32uint' },
    delta: { format: 'r32sint' },
    depth: { format: 'depth32float' },
  });
  const pass = passes.create(root, {
    color: t.hdr,
    depth: t.depth,
    outputs: { id: { target: t.id }, delta: { target: t.delta } },
  });
  const pipeline = root.pipe(pass.inject()).createRenderPipeline({
    ...pass.state,
    vertex: tgpu.vertexFn({
      in: { i: d.builtin.vertexIndex },
      out: { position: d.builtin.position },
    })(({ i }) => {
      'use gpu';
      return { position: passes.fullScreen.at(i, 0).position };
    }),
    fragment: tgpu.fragmentFn({
      out: { color: d.vec4f, id: d.vec4u, delta: d.vec4i, far: d.builtin.fragDepth },
    })((_, Result) => {
      'use gpu';
      return Result({ color: d.vec4f(0, 1, 0, 1), id: d.vec4u(7), delta: d.vec4i(-9), far: 0.375 });
    }),
  });
  await pipeline.initAsync();
  const encoder = root.createCommandEncoder();
  const begun = pass.begin(encoder);
  begun.setPipeline(pipeline);
  begun.draw(3);
  begun.end();
  encoder.submit();
  const sample = async (texture: GPUTexture) => (await read(root, texture, 4))(4, 4);
  expect((await sample(root.unwrap(t.hdr.output))).getUint8(1)).toBe(255);
  expect((await sample(root.unwrap(t.id.output))).getUint32(0, true)).toBe(7);
  expect((await sample(root.unwrap(t.delta.output))).getInt32(0, true)).toBe(-9);
  expect((await sample(root.unwrap(t.depth.output))).getFloat32(0, true)).toBe(0.375);
  expect(await root.takeErrors()).toEqual([]);
  root.destroy();
});

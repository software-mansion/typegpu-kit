import * as table from '../../src/table.ts';
import * as lists from '../../src/lists.ts';
import { Camera } from '../../src/cameras.ts';
import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { type Frame } from '../../src/frames.ts';
import { type Shared as SharedBindings } from '../../src/bindings.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { meshes } from '@typegpu/kit/geometry';
import {
  d,
  std,
  tgpu,
  type IndirectFlag,
  type TgpuBuffer,
  type TgpuRenderPass,
  type TgpuRoot,
} from 'typegpu';
import { expect, it } from 'vitest';
import * as ao from '../../src/render/ao.ts';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as materials from '../../src/render/materials.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as shading from '../../src/render/shading.ts';

// 64 RGBA8 pixels make a 256-byte row, the alignment texture copies need.
const SIZE = 64;
const FIRST_INSTANCE: GPUFeatureName[] = ['indirect-first-instance'];
const FEATURES = [
  ['with indirect-first-instance', FIRST_INSTANCE],
  ['without it', []],
] as const;

const dark = { sunIntensity: 0, skyTop: [0, 0, 0], skyBottom: [0, 0, 0] } as const;
const SUN = { skyTop: [0, 0, 0], skyBottom: [0, 0, 0], sunDirection: [1, 0, 1] } as const;
/** A surface leaning 45° from the sun, lit by Lambert. */
const LIT = Math.round(Math.SQRT1_2 * 255);
const RED = [255, 0, 0, 255];
const BLACK = [0, 0, 0, 255];
const NONE = [0, 0, 0, 0];

/** The sun from the right alone, reflected by Lambert. */
const SUN_LIT = { shading: { reflect: shading.lambert }, settings: SUN } as const;

/** Whether a channel is within a step of what was expected. */
const about = (value: number | undefined, expected: number) =>
  expect(Math.abs(value! - expected)).toBeLessThanOrEqual(1);

/** Looks down -z from z = 10 with no perspective; a world unit is 16 pixels, the origin centred. */
function orthographic(
  root: TgpuRoot,
): cameras.View & { uniform: import('typegpu').TgpuUniform<typeof Camera> } {
  const uniform = root.createUniform(Camera, {
    viewProjection: d.mat4x4f(0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, -0.1, 0, 0, 0, 0.5, 1),
    position: d.vec3f(0, 0, 10),
    right: d.vec3f(1, 0, 0),
    up: d.vec3f(0, 1, 0),
  });
  return { uniform, inject: () => (cfg) => cfg.with(cameras.current, uniform) };
}

/** A colour target and depth per device, and passes that draw into them. */
const described = new WeakMap<TgpuRoot, ReturnType<typeof screenFor>>();
const screenFor = (root: TgpuRoot) => {
  const screen = targets.create(
    root,
    { width: SIZE, height: SIZE },
    { color: { format: 'rgba8unorm' }, depth: { format: 'depth24plus' } },
  );
  screen.fit();
  return { screen, into: passes.create(root, { color: screen.color, depth: screen.depth }) };
};
const screenOf = (root: TgpuRoot) => {
  const made = described.get(root) ?? screenFor(root);
  described.set(root, made);
  return made;
};
/** Each renderer added to passes into the root's targets, seen through `view`. */
const addedTo = (root: TgpuRoot, view: cameras.View, ...renderers: instances.Renderer[]) => {
  const { screen } = screenOf(root);
  const into = passes
    .create(root, { color: screen.color, depth: screen.depth })
    .pipe(view.inject());
  return renderers.map((renderer) => into.add(renderer));
};

type Pixels = (x: number, y: number) => number[];

/**
 * Updates the sets, runs `before` and draws the renderers into the cleared targets, then reads
 * their pixels.
 */
function drawer(
  root: TgpuRoot,
  sets: { flush(): void }[],
  renderers: { draw(pass: TgpuRenderPass): void }[],
  before?: (frame: Frame) => void,
  shared?: SharedBindings,
) {
  const { device } = root;
  const { screen, into } = screenOf(root);
  const color = root.unwrap(screen.color.output);
  const loop = frames.create(root, (frame) => {
    for (const set of sets) set.flush();
    before?.(frame);
    const pass = into.begin(frame);
    if (shared) pass.setBindGroup(shared.layout, shared.group());
    for (const renderer of renderers) renderer.draw(pass);
    pass.end();
  });

  let time = 0;
  return async (): Promise<Pixels> => {
    loop.run(time++);
    const buffer = device.createBuffer({
      size: SIZE * SIZE * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: color }, { buffer, bytesPerRow: SIZE * 4 }, [
      SIZE,
      SIZE,
    ]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(buffer.getMappedRange().slice(0));
    buffer.destroy();
    return (x, y) => {
      const at = (Math.floor(32 - 16 * y) * SIZE + Math.floor(16 * x + 32)) * 4;
      return [...pixels.subarray(at, at + 4)];
    };
  };
}

/** A drawer of one set through one renderer, unlit but for emission unless a lighting is given. */
const drawOne = (
  root: TgpuRoot,
  things: instances.Instances,
  renderer?: instances.Renderer,
  before?: (frame: Frame) => void,
) =>
  drawer(
    root,
    [things],
    addedTo(
      root,
      orthographic(root),
      renderer ?? things.renderer().pipe(lighting.create(root, { settings: dark }).inject()),
    ),
    before,
  );

/** Culls each renderer in a compute pass of the frame. */
const culling =
  (...renderers: instances.Renderer[]) =>
  (frame: Frame) => {
    const pass = frame.encoder.beginComputePass();
    for (const renderer of renderers) renderer.cull(pass);
    pass.end();
  };

/** Every pixel of the target, row by row. */
const everyPixel = (at: Pixels) =>
  Array.from({ length: SIZE * SIZE }, (_, i) =>
    at(((i % SIZE) + 0.5 - 32) / 16, (32 - Math.floor(i / SIZE) - 0.5) / 16),
  );

/** A white wall facing the camera, and a white box before it. */
const wallAndBox = (things: instances.Instances, box: meshPool.Mesh) => {
  things.add(box, { position: [0, 0, -1], scale: [4, 4, 0.2], ...materials.matte(d.vec3f(1)) });
  things.add(box, { position: [0, 0, 1], ...materials.matte(d.vec3f(1)) });
};

/** A quarter turn about z, and an eighth about y. */
const QUARTER_Z = [0, 0, Math.SQRT1_2, Math.SQRT1_2] as const;
const EIGHTH_Y = [0, Math.sin(Math.PI / 8), 0, Math.cos(Math.PI / 8)] as const;

const pool64 = (root: TgpuRoot, options: Partial<meshPool.Options> = {}) =>
  meshPool.create(root, { capacity: 64, vertices: 64, indices: 64, ...options });

/** A property of `target`, with methods bound to it. */
const bound = (target: object, key: string | symbol) => {
  const value: unknown = Reflect.get(target, key);
  return typeof value === 'function' ? value.bind(target) : value;
};

/** Four boxes along x, two of each mesh, in listing order, and how many of them `filled` says. */
function filledRow(root: TgpuRoot) {
  const pool = meshPool.create(root, { vertices: 64, indices: 128, capacity: 2 });
  const box = pool.add(meshes.box());
  const small = pool.add(meshes.box({ width: 0.8, height: 0.8, depth: 0.8 }));
  const filled = root.createBuffer(d.u32, 4).$usage('storage');
  const count = filled.as('readonly');
  const things = instances.create(root, pool, {
    capacity: 4,
    filled: () => {
      'use gpu';
      return count.$;
    },
  });
  const xs = [-1.5, -0.5, 0.5, 1.5];
  xs.forEach((x, i) =>
    things.add(i < 2 ? box : small, { position: [x, 0, 0], scale: 0.6, emission: [1, 0, 0] }),
  );
  const lit = (pixels: Pixels) => xs.map((x) => pixels(x, 0)[0] === 255);
  return { things, filled, lit, light: lighting.create(root, { settings: dark }) };
}

it.each([false, true])(
  'culls only the rows before filled, resetting the draws of meshes past it (firstInstance %s)',
  async (firstInstance) => {
    const root = await gpuRoot({ features: firstInstance ? FIRST_INSTANCE : [] });
    const { things, filled, lit, light } = filledRow(root);
    const renderer = things.renderer({ cull: true }).pipe(light.inject());
    const [drawn] = addedTo(root, orthographic(root), renderer);
    // The draw records each indirect draw reads, by buffer and byte offset
    const records: [TgpuBuffer<d.AnyWgslData>, number][] = [];
    const recording = {
      draw: (pass: TgpuRenderPass) =>
        drawn!.draw(
          new Proxy(pass, {
            get: (target, key) =>
              key === 'drawIndexedIndirect'
                ? (buffer: TgpuBuffer<d.AnyWgslData> & IndirectFlag, offset: number) => {
                    records.push([buffer, offset]);
                    target.drawIndexedIndirect(buffer, offset);
                  }
                : bound(target, key),
          }),
        ),
    };
    const shown = drawer(root, [things], [recording], culling(renderer));

    filled.write(9);
    expect(lit(await shown())).toEqual([true, true, true, true]);
    // Each mesh draws its two listed rows, not the rows past them up to 9
    const counts = await Promise.all(
      records.map(async ([buffer, offset]) => ((await buffer.read()) as number[])[offset / 4 + 1]),
    );
    expect(counts).toEqual([2, 2]);
    for (const [count, shows] of [
      [1, [true, false, false, false]],
      [3, [true, true, true, false]],
      [0, [false, false, false, false]],
    ] as const) {
      filled.write(count);
      expect(lit(await shown())).toEqual(shows);
    }
    root.destroy();
  },
);

it('lists a caster inside the fade band exactly once, handing over at the callback distance', async () => {
  const root = await gpuRoot({ features: FIRST_INSTANCE });
  const pool = meshPool.create(root, { vertices: 32, indices: 36, capacity: 1 });
  const box = pool.add(meshes.box());
  const counted = root.createMutable(d.arrayOf(d.atomic(d.u32), 2));
  const Kind = instances.define('CountedCaster', {
    host: { counter: d.u32 },
    bounds: (row, base) => {
      'use gpu';
      std.atomicAdd(counted.$[row.counter], d.u32(1));
      return instances.Sphere(base);
    },
  });
  const near = instances.create(root, pool, { kind: Kind, capacity: 1 });
  const far = instances.create(root, pool, { kind: Kind, capacity: 1 });
  near.add(box, { counter: 0 });
  far.add(box, { counter: 1 });
  const view = orthographic(root);
  const distance = root.createUniform(d.f32, 10.5);
  const handoff = () => {
    'use gpu';
    return distance.$;
  };
  const light = lighting.create(root, { shadow: { size: 64, extent: 8 } });
  const renderers = [
    near.renderer({ cull: true, to: handoff, fade: 2, eye: view }).pipe(light.inject()),
    far.renderer({ cull: true, from: handoff, fade: 2, eye: view }).pipe(light.inject()),
  ];
  renderers.forEach((renderer) => light.shadow.add(renderer));
  const cull = async () => {
    near.flush();
    far.flush();
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const renderer of renderers) renderer.cull(pass);
    pass.end();
    encoder.submit();
    const count = await counted.buffer.read();
    counted.buffer.clear();
    return count;
  };
  expect(await cull()).toEqual([1, 0]);
  distance.write(9.5);
  expect(await cull()).toEqual([0, 1]);
  root.destroy();
});

/** A square from -1 to 1 facing +z, uv (0, 0) at its top left, made of `material`. */
function square(material: Partial<meshPool.MaterialData>): meshPool.MeshData {
  return {
    positions: new Float32Array([-1, 1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 0, 0, 1, 1, 1, 1, 0]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    material: {
      color: [1, 1, 1, 1],
      roughness: 1,
      metallic: 0,
      emission: [0, 0, 0],
      textures: {},
      ...material,
    },
  };
}

/** One RGBA pixel per row, top to bottom, left to right. */
const image = (width: number, ...pixels: number[][]) => ({
  width,
  height: pixels.length / width,
  pixels: new Uint8Array(pixels.flat()),
});

const NEAREST = { magFilter: 'nearest', minFilter: 'nearest' } as const;
const CHECKER = image(2, RED, BLACK, BLACK, RED);

/** A square that glows white through an emission texture read by `transform`. */
const emissive = (transform?: meshPool.TextureTransformData) =>
  square({
    emission: [1, 1, 1],
    textures: { emission: { image: 0, sampler: NEAREST, ...(transform && { transform }) } },
  });

it('decodes the vertices and indices it baked, as the shapes and a model give them', async () => {
  const root = await gpuRoot();
  const pool = meshPool.create(root, { capacity: 64, vertices: 1024, indices: 4096 });
  const shapes = [meshes.sphere({ segments: 8, rings: 6 }), meshes.unindexed(meshes.box())];
  const added = shapes.map((shape) => pool.add(shape));
  const given = square({});
  given.normals.set([0.6, 0, -0.8, 0, -1, 0], 0);
  given.uvs.set([0.25, 0.75], 4);
  const [mesh] = pool.add({ meshes: [given], images: [] }).meshes;

  const count = mesh!.baseVertex + mesh!.vertexCount;
  const output = root.createBuffer(d.arrayOf(meshes.Vertex, count)).$usage('storage');
  const decoded = output.as('mutable');
  const kernel = tgpu.computeFn({ workgroupSize: [64], in: { gid: d.builtin.globalInvocationId } })(
    ({ gid }) => {
      'use gpu';
      if (gid.x < count) decoded.$[gid.x] = meshPool.vertexAt(gid.x);
    },
  );
  root
    .pipe(pool.inject())
    .createComputePipeline({ compute: kernel })
    .dispatchWorkgroups(Math.ceil(count / 64));
  const [vertices, indices] = await Promise.all([output.read(), pool.indices.read()]);

  const expectVertex = (
    got: (typeof vertices)[number],
    want: { position: ArrayLike<number>; normal: ArrayLike<number>; uv: ArrayLike<number> },
    uvDigits: number,
  ) => {
    for (let c = 0; c < 3; c++) {
      expect(got.position[c]).toBeCloseTo(want.position[c]!, 5);
      expect(got.normal[c]).toBeCloseTo(want.normal[c]!, 3);
    }
    expect(got.uv.x).toBeCloseTo(want.uv[0]!, uvDigits);
    expect(got.uv.y).toBeCloseTo(want.uv[1]!, uvDigits);
  };
  shapes.forEach((shape, s) => {
    const { baseVertex, vertexCount, firstIndex, indexCount } = added[s]!;
    for (let i = 0; i < vertexCount; i++) {
      const want = shape.vertexAt(i);
      expectVertex(vertices[baseVertex + i]!, { ...want, uv: [want.uv.x, want.uv.y] }, 2);
    }
    for (let i = 0; i < indexCount; i++) {
      expect(indices[firstIndex + i]).toBe(meshes.isIndexed(shape) ? shape.indexAt(i) : i);
    }
  });
  for (let i = 0; i < 4; i++) {
    expectVertex(
      vertices[mesh!.baseVertex + i]!,
      {
        position: given.positions.subarray(i * 3),
        normal: given.normals.subarray(i * 3),
        uv: given.uvs.subarray(i * 2),
      },
      3,
    );
  }
  expect(indices.slice(mesh!.firstIndex, mesh!.firstIndex + 6)).toEqual([0, 1, 2, 0, 2, 3]);
  root.destroy();
});

it("multiplies an instance's factors by its mesh's textures, where the uv and its transform say", async () => {
  const root = await gpuRoot({ features: FIRST_INSTANCE });
  const pool = pool64(root);
  const model = pool.add({ meshes: [emissive()], images: [CHECKER] });
  const corner = [image(2, RED, BLACK, BLACK, BLACK)];
  const quarter = pool.add({ meshes: [emissive({ rotation: Math.PI / 2 })], images: corner });
  const shifted = pool.add({
    meshes: [emissive({ rotation: Math.PI / 2, offset: [0.5, 0] })],
    images: corner,
  });
  await Promise.all([model.ready, quarter.ready, shifted.ready]);

  const things = instances.create(root, pool, { capacity: 1024 });
  const draw = drawOne(root, things);
  const id = things.add(model, { position: [-1.5, 1, 0], scale: 0.5 });
  things.add(model, { position: [1.5, 1, 0], scale: 0.5, emission: [0, 0.5, 0] });
  things.add(quarter, { position: [-1.5, -1, 0], scale: 0.5 });
  things.add(shifted, { position: [1.5, -1, 0], scale: 0.5 });

  let at = await draw();
  expect([at(-1.75, 1.25), at(-1.25, 1.25), at(-1.25, 0.75)]).toEqual([RED, BLACK, RED]);
  // The second instance's emission replaces the factor, and the texture still multiplies it.
  expect([at(1.25, 1.25), at(1.75, 1.25)]).toEqual([BLACK, BLACK]);
  // A quarter turn reads (u, v) at (v, -u), so the image's red corner shows top right; the
  // offset moves the turned uvs, not the ones before turning.
  expect([at(-1.25, -0.75), at(-1.75, -0.75)]).toEqual([RED, BLACK]);
  expect([at(1.75, -1.25), at(1.25, -0.75)]).toEqual([RED, BLACK]);

  things.write(id, { emission: [1, 1, 0] });
  at = await draw();
  expect(at(-1.75, 1.25)).toEqual(RED);
  root.destroy();
});

it('reads occlusion, roughness and metalness from the red, green and blue of one packed image', async () => {
  const root = await gpuRoot({ features: FIRST_INSTANCE });
  const pool = pool64(root);
  const packed = { image: 0 };
  const model = pool.add({
    meshes: [square({ metallic: 1, textures: { metallicRoughness: packed, occlusion: packed } })],
    images: [image(1, [51, 102, 204, 255])],
  });
  await model.ready;

  const Shown = instances.define('Shown', {
    material: (_pixel, base) => {
      'use gpu';
      return materials.glow(d.vec3f(base.occlusion, base.roughness, base.metallic), 1);
    },
  });
  const things = instances.create(root, pool, { kind: Shown, capacity: 4 });
  things.add(model);
  const at = await drawOne(root, things)();

  expect(at(0, 0)).toEqual([51, 102, 204, 255]);
  root.destroy();
});

it('bends normals by a normal texture, +x along u and +y up the image, as far as normalScale says', async () => {
  const root = await gpuRoot({ features: FIRST_INSTANCE });
  const pool = pool64(root);
  // Normals leaning 45° towards +x, and towards +y, in tangent space; scaled to nothing, the flat
  // normal, which the sun only grazes.
  for (const [texel, towards, normalScale, sign, expected] of [
    [[218, 128, 218, 255], [1, 0, 0], 1, 1, LIT],
    [[218, 128, 218, 255], [1, 0, 0], 1, -1, 0],
    [[218, 128, 218, 255], [1, 0, 0], 0, 1, 0],
    [[128, 218, 218, 255], [0, 1, 0], 1, 1, LIT],
    [[128, 218, 218, 255], [0, 1, 0], 1, -1, 0],
  ] as const) {
    const model = pool.add({
      meshes: [square({ normalScale, textures: { normal: { image: 0 } } })],
      images: [image(1, [...texel])],
    });
    await model.ready;
    const sunDirection = towards.map((axis) => axis * sign) as [number, number, number];
    const light = lighting.create(root, {
      settings: { skyTop: [0, 0, 0], skyBottom: [0, 0, 0], sunDirection },
      shading: { reflect: shading.lambert },
    });
    const things = instances.create(root, pool, { capacity: 1024 });
    things.add(model);
    const [r] = (await drawOne(root, things, things.renderer().pipe(light.inject()))())(0, 0);
    expect(Math.abs(r! - expected), `${towards} × ${sign}, ${normalScale}`).toBeLessThanOrEqual(2);
  }
  root.destroy();
});

it.each(FEATURES)(
  "cuts away what a material's mask leaves, and shows a two-sided mesh's back (%s)",
  async (_mode, features) => {
    const root = await gpuRoot({ features: [...features] });
    const pool = pool64(root);
    const clear = [255, 0, 0, 0];
    const texel = { image: 0, sampler: NEAREST };
    const glowing = { emission: [1, 1, 1] as const, textures: { color: texel, emission: texel } };
    const model = pool.add({
      meshes: [
        square({ ...glowing, alpha: 'mask' }),
        square(glowing),
        square({ emission: [0, 1, 0], doubleSided: true }),
        square({ emission: [0, 1, 0] }),
      ],
      images: [image(2, RED, clear, clear, RED)],
    });
    await model.ready;
    const [cut, whole, twoSided, oneSided] = model.meshes;
    const things = instances.create(root, pool, { capacity: 1024 });
    const draw = drawOne(root, things);
    things.add(cut!, { position: [-1.5, 0.75, 0], scale: 0.5 });
    things.add(whole!, { position: [1.5, 0.75, 0], scale: 0.5 });
    // Turned to face away from the eye.
    const away = [0, 1, 0, 0] as const;
    things.add(twoSided!, { position: [-1.5, -0.75, 0], scale: 0.5, rotation: away });
    things.add(oneSided!, { position: [1.5, -0.75, 0], scale: 0.5, rotation: away });

    const at = await draw();
    expect([at(-1.75, 1), at(-1.25, 1), at(-1.25, 0.5), at(1.25, 1)]).toEqual([
      RED,
      NONE,
      RED,
      RED,
    ]);
    expect([at(-1.5, -0.75), at(1.5, -0.75)]).toEqual([[0, 255, 0, 255], NONE]);
    root.destroy();
  },
);

it.each(FEATURES)(
  'puts each instance where its transform says, until it is removed (%s)',
  async (_mode, features) => {
    const root = await gpuRoot({ features: [...features] });
    expect(root.device.features.has('indirect-first-instance')).toBe(features.length > 0);
    const pool = meshPool.create(root, { capacity: 64, vertices: 1024, indices: 4096 });
    const box = pool.add(meshes.box());
    const ball = pool.add(meshes.sphere({ segments: 16, rings: 8 }));
    const things = instances.create(root, pool, { capacity: 8 });
    const draw = drawOne(root, things);
    things.add(box, { position: [-1.2, 0, 0], scale: 0.8, ...materials.glow(d.vec3f(1, 0, 0), 1) });
    const green = things.add(ball, {
      position: [1.2, 0, 0],
      scale: 0.8,
      ...materials.glow(d.vec3f(0, 1, 0), 1),
    });
    // A long thin box, stood upright.
    things.add(box, {
      rotation: QUARTER_Z,
      scale: [1.2, 0.2, 0.2],
      ...materials.glow(d.vec3f(0, 0, 1), 1),
    });

    let at = await draw();
    expect([at(-1.2, 0), at(1.2, 0), at(0, 0.45), at(0.3, 0)]).toEqual([
      RED,
      [0, 255, 0, 255],
      [0, 0, 255, 255],
      NONE,
    ]);
    things.remove(green);
    at = await draw();
    expect([at(1.2, 0), at(-1.2, 0)]).toEqual([NONE, RED]);
    root.destroy();
  },
);

it.each(FEATURES)(
  'replays a render bundle recorded once, with the instances live in each frame (%s)',
  async (_mode, features) => {
    const root = await gpuRoot({ features: [...features] });
    const pool = meshPool.create(root, { capacity: 64, vertices: 1024, indices: 4096 });
    const ball = pool.add(meshes.sphere({ segments: 16, rings: 8 }));
    const box = pool.add(meshes.box());
    const light = lighting.create(root, { settings: dark });
    const things = instances.create(root, pool, { capacity: 8 });
    const [drawn] = addedTo(root, orthographic(root), things.renderer().pipe(light.inject()));

    // A bundle records the meshes in use, so the ball and the box are added before it; the box's
    // rows start after the ball's.
    const blue = [0, 0, 255, 255];
    things.add(ball, { position: [0, 1.2, 0], scale: 0.6, ...materials.glow(d.vec3f(0, 0, 1), 1) });
    const red = things.add(box, {
      position: [-1.2, 0, 0],
      scale: 0.8,
      ...materials.glow(d.vec3f(1, 0, 0), 1),
    });
    const bundler = root['~unstable'].createRenderBundleEncoder({
      colorFormats: ['rgba8unorm'],
      depthStencilFormat: 'depth24plus',
    });
    drawn!.draw(bundler);
    const bundle = bundler.finish();
    const draw = drawer(root, [things], [{ draw: (pass) => pass.executeBundles([bundle]) }]);

    let at = await draw();
    expect([at(-1.2, 0), at(0, 1.2)]).toEqual([RED, blue]);
    things.add(box, { position: [1.2, 0, 0], scale: 0.8, ...materials.glow(d.vec3f(0, 1, 0), 1) });
    things.remove(red);
    at = await draw();
    expect([at(1.2, 0), at(-1.2, 0), at(0, 1.2)]).toEqual([[0, 255, 0, 255], NONE, blue]);
    root.destroy();
  },
);

it.each([1, 4])('writes normals with no colour and no lighting, at %i samples', async (samples) => {
  const root = await gpuRoot({ features: FIRST_INSTANCE });
  const pool = pool64(root);
  const things = instances.create(root, pool, { capacity: 4 });
  things.add(pool.add(meshes.box()), { rotation: EIGHTH_Y });
  const early = targets.create(
    root,
    { width: SIZE, height: SIZE },
    {
      drawn: { format: 'rg16float', samples },
      normal: { format: 'rg16float' },
      depth: { format: 'depth24plus', samples },
    },
  );
  early.fit();
  const prepass = passes
    .create(root, {
      depth: early.depth,
      outputs: {
        drawn: {
          target: early.drawn,
          write: ao.normal,
          ...(samples > 1 && { resolve: early.normal }),
        },
      },
    })
    .pipe(orthographic(root).inject());
  const drawn = prepass.add(things.renderer());
  await prepass.initAsync();
  frames
    .create(root, (frame) => {
      things.flush();
      prepass.record(frame, drawn);
    })
    .run(0);

  const buffer = root.device.createBuffer({
    size: SIZE * SIZE * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = root.device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture: root.unwrap(early[samples > 1 ? 'normal' : 'drawn'].output) },
    { buffer, bytesPerRow: SIZE * 4 },
    [SIZE, SIZE],
  );
  root.device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const halves = new Float16Array(buffer.getMappedRange().slice(0));
  buffer.destroy();
  const at = (x: number, y: number) => {
    const pixel = Math.floor(32 - 16 * y) * SIZE + Math.floor(16 * x + 32);
    return [halves[pixel * 2], halves[pixel * 2 + 1]];
  };
  // Each face in view leans 45° to its side, folded onto the octahedron at ±0.5
  for (const [x, folded] of [
    [-0.3, -0.5],
    [0.3, 0.5],
  ] as const) {
    const [u, v] = at(x, 0);
    expect(u).toBeCloseTo(folded, 2);
    expect(v).toBeCloseTo(0, 2);
  }
  expect(at(1.5, 0)).toEqual([4, 4]);
  root.destroy();
});

it.each([
  {
    blend: { blend: 'translucent' },
    behind: d.vec3f(1, 0, 0),
    // Half the red behind shows through half the blue.
    middle: [128, 0, 128, 255],
  },
  {
    blend: { blend: 'clear', transmit: [0.25, 1, 0] },
    behind: d.vec3f(1),
    // White behind passes as the tint, not by half; the film's own light is still halved.
    middle: [64, 255, 128, 255],
  },
] as const)(
  'blends a $blend.blend renderer by opacity, premultiplied, over the opaque ones',
  async ({ blend, behind, middle }) => {
    const root = await gpuRoot({ features: FIRST_INSTANCE });
    const pool = pool64(root);
    const box = pool.add(meshes.box());
    const light = lighting.create(root, { settings: dark });
    const solid = instances.create(root, pool, { capacity: 1 });
    const film = instances.create(root, pool, { capacity: 1 });
    solid.add(box, { position: [0, 0, -1], scale: [1, 2, 1], ...materials.glow(behind, 1) });
    film.add(box, { scale: [2, 1, 1], ...materials.glow(d.vec3f(0, 0, 1), 1), opacity: 0.5 });
    const at = await drawer(
      root,
      [solid, film],
      addedTo(
        root,
        orthographic(root),
        solid.renderer().pipe(light.inject()),
        film.renderer(blend).pipe(light.inject()),
      ),
    )();
    expect(at(0, 0.8)).toEqual([...[...behind].map((c) => c * 255), 255]);
    for (const [channel, value] of at(0, 0).entries()) {
      expect(Math.abs(value - middle[channel]!)).toBeLessThanOrEqual(1);
    }
    for (const [channel, value] of at(0.8, 0).entries()) {
      expect(Math.abs(value - [0, 0, 128, 128][channel]!)).toBeLessThanOrEqual(1);
    }
    root.destroy();
  },
);

it('shadows what is behind a caster from the sun, inside the square it follows', async () => {
  const root = await gpuRoot({ features: FIRST_INSTANCE });
  const pool = pool64(root);
  let on = true;
  const light = lighting.create(root, {
    ...SUN_LIT,
    shadow: { size: 256, extent: 8, filter: 1, enabled: () => on },
  });
  // The sun, from the right, casts the box's shadow on the wall over x from -2.9 to -0.9, and y
  // from -0.5 to 0.5.
  const things = instances.create(root, pool, { capacity: 1024 });
  wallAndBox(things, pool.add(meshes.box()));
  const renderer = things.renderer().pipe(light.inject());
  const cast = light.shadow.add(renderer);
  const draw = drawOne(root, things, renderer, (frame) =>
    light.shadow.record(frame.encoder, [cast]),
  );
  const shadowed = async () => (await draw())(-1.5, 0)[0] === 0;

  let at = await draw();
  expect(at(-1.5, 0)[0]).toBe(0);
  about(at(1.5, 0)[0], LIT);
  about(at(-1.5, 1.2)[0], LIT);
  light.shadow.follow([20, 0, 0]);
  expect(await shadowed()).toBe(false);
  // Off, the box casts nothing even with the square moved back over it; on again, it does.
  on = false;
  light.shadow.follow([0, 0, 0]);
  at = await draw();
  about(at(-1.5, 0)[0], LIT);
  on = true;
  expect(await shadowed()).toBe(true);
  root.destroy();
});

it.each(FEATURES)(
  'culls nothing it would draw, and casts the shadows of what only the sun sees (%s)',
  async (_mode, features) => {
    const root = await gpuRoot({ features: [...features] });
    const pool = pool64(root);
    const box = pool.add(meshes.box());
    const light = lighting.create(root, {
      ...SUN_LIT,
      shadow: { size: 256, extent: 8, filter: 1 },
    });
    // A wall facing the camera; a box before it, one across the view's right edge, and one past
    // that edge whose shadow falls on the wall from x 0.4 to 2.4. A row of boxes far off.
    const things = instances.create(root, pool, { capacity: 64 });
    const white = materials.matte(d.vec3f(1));
    things.add(box, { position: [0, 0, -1], scale: [4, 4, 0.2], ...white });
    for (const x of [0, 2.3, 3.4]) things.add(box, { position: [x, 0, 1], ...white });
    for (let i = 0; i < 40; i++) things.add(box, { position: [20 + i, 0, 1], ...white });

    const view = orthographic(root);
    const [plain, culled] = await Promise.all(
      [false, true].map(async (cull) => {
        const renderer = things.renderer({ cull }).pipe(light.inject());
        const cast = light.shadow.add(renderer);
        const draw = drawer(root, [things], addedTo(root, view, renderer), (frame) => {
          if (cull) culling(renderer)(frame);
          light.shadow.record(frame.encoder, [cast]);
        });
        return everyPixel(await draw());
      }),
    );
    expect(culled).toEqual(plain);
    // The wall lit above the boxes, in the shadow of the box past the edge alone between the edge
    // box's shadow and the edge box, and the edge box itself lit.
    const pixel = (x: number, y: number) =>
      culled![Math.floor(32 - 16 * y) * SIZE + Math.floor(16 * x + 32)]![0];
    expect(pixel(1.55, 1)).toBeGreaterThan(0);
    expect(pixel(1.55, 0)).toBe(0);
    expect(pixel(1.95, 0)).toBeGreaterThan(0);
    root.destroy();
  },
);

it('draws a kind that its kernels move, through its own deform and material', async () => {
  const root = await gpuRoot({ features: FIRST_INSTANCE });
  const pool = pool64(root);
  const box = pool.add(meshes.box());
  // Under the dark lighting, only the kind's material can make it red.
  const Mover = instances.define('Mover', {
    host: { tint: d.vec3f },
    device: { velocity: d.vec3f },
    transform: 'device',
    deform: (vertex) => {
      'use gpu';
      return vertex.position * d.vec3f(3, 1, 1);
    },
    material: (pixel) => {
      'use gpu';
      return materials.glow(pixel.instance.tint, 1);
    },
  });
  const movers = instances.create(root, pool, { kind: Mover, capacity: 4 });
  movers.add(box, { position: [-1.5, 0, 0], scale: 0.5, tint: [1, 0, 0], velocity: [1, 0, 0] });
  const kernel = tgpu.computeFn({ workgroupSize: [64], in: { gid: d.builtin.globalInvocationId } })(
    ({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (!Mover.alive(i)) return;
      const mover = Mover.device.$[i];
      mover.position = Mover.position(i) + Mover.velocity(i);
    },
  );
  const moving = root.pipe(movers.inject()).createComputePipeline({ compute: kernel });
  const draw = drawOne(root, movers, undefined, (frame) => {
    const pass = frame.encoder.beginComputePass();
    pass.setPipeline(moving);
    pass.dispatchWorkgroups(1);
    pass.end();
  });

  // Stretched three times along x, the box spans 1.5 by 0.5, around -0.5 and then 0.5.
  let at = await draw();
  expect([at(-1.1, 0), at(0.1, 0), at(0.5, 0), at(-0.5, 0.4)]).toEqual([RED, RED, NONE, NONE]);
  at = await draw();
  expect([at(1.1, 0), at(-0.5, 0)]).toEqual([RED, NONE]);
  root.destroy();
});

const spots = tgpu.accessor(d.arrayOf(d.vec3f, 2));

/** A material's colour, as it is. */
const unlit = (material: shading.Material) => {
  'use gpu';
  return d.vec3f(material.color);
};

/** A kind placed from a buffer of its own, hidden by a field. */
const Marker = instances.define('Marker', {
  host: { spot: d.u32, hidden: d.u32 },
  place: (marker) => {
    'use gpu';
    return instances.Placement({
      rotation: d.vec4f(0, 0, 0, 1),
      position: spots.$[marker.spot],
      scale: d.vec3f(0.8),
    });
  },
  visible: (marker) => {
    'use gpu';
    return marker.hidden === 0;
  },
});

it.each([
  ['culled', true],
  ['drawn directly', false],
])(
  'places a kind from data of its own and hides what it says, shaded as the renderer says (%s)',
  async (_mode, cull) => {
    const root = await gpuRoot({ features: FIRST_INSTANCE });
    const pool = pool64(root);
    const box = pool.add(meshes.box());
    const where = root
      .createBuffer(d.arrayOf(d.vec3f, 2), [d.vec3f(-1.2, 0, 0), d.vec3f(1.2, 0, 0)])
      .$usage('storage');
    const markers = instances.create(root, pool, { kind: Marker, capacity: 4 });
    const renderer = markers
      .renderer({ shade: unlit, cull })
      .pipe(lighting.create(root, { settings: dark }).inject())
      .pipe((cfg) => cfg.with(spots, where.as('readonly')));
    const draw = drawOne(root, markers, renderer, cull ? culling(renderer) : undefined);

    // Their own position fields say the origin; the buffer says where they are.
    markers.add(box, { spot: 0, color: [1, 0, 0] });
    const right = markers.add(box, { spot: 1, color: [0, 1, 0] });
    let at = await draw();
    expect([at(-1.2, 0), at(1.2, 0), at(0, 0)]).toEqual([RED, [0, 255, 0, 255], NONE]);
    markers.write(right, { hidden: 1 });
    at = await draw();
    expect([at(1.2, 0), at(-1.2, 0)]).toEqual([NONE, RED]);
    root.destroy();
  },
);

it.each(['list', 'draws', 'culled'])(
  'draws a high source slot through a borrowed %s and clears an empty order',
  async (mode) => {
    const root = await gpuRoot({ features: FIRST_INSTANCE });
    const pool = meshPool.create(root, { capacity: 4, vertices: 128, indices: 256 });
    pool.add(meshes.plane());
    const geometry = meshPool.source(pool, pool.add(meshes.box()));
    const Tree = table.define('Tree', { host: { x: d.f32, tint: d.vec3f } });
    const trees = table.create(root, Tree, { capacity: 64 });
    for (let i = 0; i < 48; i++) trees.add({ x: -1, tint: [1, 0, 0] });
    trees.add({ x: 1, tint: [0, 1, 0] });
    const bins = lists.create(root, {
      mode: 'append',
      capacity: 64,
      capacities: [2, 3],
      draws: [geometry, geometry],
      firstInstance: true,
    });
    const emit = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      bins.append(1, 48);
    });
    const producer = root.createComputePipeline({ compute: emit });
    const order = bins.group(1);
    const renderer = instances.from(root, trees, {
      geometry,
      pool,
      cull: mode === 'culled',
      ...(mode === 'draws' ? { draws: order } : { list: order }),
      place: (tree) => {
        'use gpu';
        return instances.Placement({
          rotation: d.vec4f(0, 0, 0, 1),
          position: d.vec3f(tree.x, 0, 0),
          scale: d.vec3f(1),
        });
      },
      surface: (pixel, base) => {
        'use gpu';
        const material = shading.Material(base);
        material.color = d.vec3f(pixel.instance.tint);
        return instances.Shaded({ point: pixel.point, material });
      },
      shade: unlit,
    });
    let publish = true;
    const draw = drawer(root, [trees], addedTo(root, orthographic(root), renderer), (frame) => {
      const pass = frame.encoder.beginComputePass();
      if (publish) {
        pass.setPipeline(producer);
        pass.dispatchWorkgroups(1);
      }
      bins.finish(pass);
      if (mode === 'culled') renderer.cull(pass);
      pass.end();
    });
    const first = await draw();
    expect(first(1, 0)).toEqual([0, 255, 0, 255]);
    expect(first(-1, 0)[0]).toBe(0);
    publish = false;
    expect((await draw())(1, 0)[1]).toBe(0);
    renderer.destroy();
    root.destroy();
  },
);

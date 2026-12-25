import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { type Frame } from '../../src/frames.ts';
import { recordingRoot, type RecordingLog } from '@typegpu/kit/testing';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { describe, expect, expectTypeOf, it, vi } from 'vitest';
import { recorded } from '../recorded.ts';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as materials from '../../src/render/materials.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as shading from '../../src/render/shading.ts';
import * as taa from '../../src/post/taa.ts';

const FIRST_INSTANCE = ['indirect-first-instance'];

/** Passes into an HDR target and depth, of `samples`, seen through `view`. */
const hdr = (root: TgpuRoot, view: cameras.View, samples = 1) => {
  const screen = targets.create(
    root,
    { width: 1, height: 1 },
    { hdr: { format: 'rgba16float', samples }, depth: { format: 'depth24plus', samples } },
  );
  screen.fit();
  return passes.create(root, { color: screen.hdr, depth: screen.depth, camera: view });
};

/** A layered depth description of `layers`, active while `active` says. */
const layeredCasters = (root: TgpuRoot, layers: number, active?: (k: number) => boolean) => {
  const target = targets.create(
    root,
    { width: 4, height: 4 },
    { depth: { format: 'depth16unorm', layers } },
  );
  target.fit();
  return passes
    .create(root, { depth: target.depth, ...(active && { active }) })
    .pipe(cameras.layered(root, layers).inject());
};

type Range = Pick<instances.RendererOptions, 'from' | 'to' | 'fade'>;

/** A pool with a box and a plane, a camera and a lighting. */
function scene(root: TgpuRoot) {
  const pool = meshPool.create(root, { vertices: 100, indices: 200, capacity: 4 });
  const box = pool.add(meshes.box());
  const plane = pool.add(meshes.plane());
  const view = cameras.orbit(root, {
    size: { width: 1, height: 1 },
    target: [0, 0, 0],
    distance: 5,
  });
  return { pool, box, plane, view, light: lighting.create(root) };
}

const casting = (shaders: string[]) =>
  shaders.find((code) => code.includes('@vertex') && !code.includes('@fragment'));

/** A deform that reads the uv, so the shadow's pass needs the whole vertex. */
const wave = (vertex: instances.Vertex) => {
  'use gpu';
  return vertex.position + d.vec3f(vertex.uv.x, 0, 0);
};

/** `v` turned by the unit quaternion `q`, on the CPU. */
function turn(q: d.v4f, [x, y, z]: readonly number[]) {
  const [cx, cy, cz] = [q.y * z! - q.z * y!, q.z * x! - q.x * z!, q.x * y! - q.y * x!];
  const t = [cx * 2, cy * 2, cz * 2] as const;
  return [
    x! + t[0] * q.w + (q.y * t[2] - q.z * t[1]),
    y! + t[1] * q.w + (q.z * t[0] - q.x * t[2]),
    z! + t[2] * q.w + (q.x * t[1] - q.y * t[0]),
  ];
}

/** A triangle of a model, of `color`, with `material` over its defaults. */
const part = (
  color: [number, number, number, number],
  material: Partial<meshPool.MaterialData> = {},
) => ({
  positions: new Float32Array(9),
  normals: new Float32Array(9),
  uvs: new Float32Array(6),
  indices: new Uint32Array([0, 1, 2]),
  material: {
    color,
    roughness: 0.5,
    metallic: 0,
    emission: [0, 0, 0] as const,
    textures: {},
    ...material,
  },
});
const TEXTURED = { textures: { color: { image: 0 } } };
const WHITE = [{ width: 1, height: 1, pixels: new Uint8Array([255, 255, 255, 255]) }];

const WATCHED = {
  render: ['setPipeline', 'setBindGroup', 'setIndexBuffer', 'drawIndexed', 'drawIndexedIndirect'],
  compute: ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect'],
} as const;

/**
 * Records what each pass begun from now on sets, draws and dispatches, as WebGPU sees it: each
 * call's name and arguments, in order. Counts the bind groups and texture views made, too.
 */
function watch(root: TgpuRoot) {
  const device = root.device;
  const calls: unknown[][] = [];
  const made = { bindGroups: 0, views: 0 };
  const wrap = <T extends object>(pass: T, names: readonly string[]) => {
    for (const name of names) {
      const method = (pass[name as keyof T] as (...args: unknown[]) => void).bind(pass);
      (pass as Record<string, unknown>)[name] = (...args: unknown[]) => {
        calls.push([name, ...args]);
        method(...args);
      };
    }
    return pass;
  };
  const createEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (descriptor) => {
    const encoder = createEncoder(descriptor);
    const render = encoder.beginRenderPass.bind(encoder);
    const compute = encoder.beginComputePass.bind(encoder);
    encoder.beginRenderPass = (each) => wrap(render(each), WATCHED.render);
    encoder.beginComputePass = (each) => wrap(compute(each), WATCHED.compute);
    return encoder;
  };
  const createBindGroup = device.createBindGroup.bind(device);
  device.createBindGroup = (descriptor) => {
    made.bindGroups += 1;
    return createBindGroup(descriptor);
  };
  const createTexture = device.createTexture.bind(device);
  device.createTexture = (descriptor) => {
    const texture = createTexture(descriptor);
    const createView = texture.createView.bind(texture);
    texture.createView = (view) => {
      made.views += 1;
      return createView(view);
    };
    return texture;
  };
  const named = (name: string) => calls.filter(([each]) => each === name);
  return { calls, made, named };
}

const groupsIn = (calls: unknown[][]) =>
  calls.filter(([name]) => name === 'setBindGroup').map(([, , group]) => group);

/** The byte offset of a mesh's draw record in layer `k`, in a pool of 4 meshes. */
const recordOf = (k: number, mesh: { index: number }) => (k * 4 + mesh.index) * 5 * 4;

const nothing = () => {};

/** Runs a frame of whatever it is given, and returns the events that frame recorded. */
function framesOf(root: TgpuRoot, log: RecordingLog) {
  let record: (frame: Frame) => void = nothing;
  const loop = frames.create(root, (frame) => record(frame));
  let time = 0;
  return (next: (frame: Frame) => void) => {
    record = next;
    return recorded(log, () => loop.run(time++));
  };
}

/** Records `things`' flush and `renderer`'s culling into a frame. */
const culling =
  (things: { flush(): void }, renderer: instances.Renderer, after?: (frame: Frame) => void) =>
  (frame: Frame) => {
    things.flush();
    const pass = frame.encoder.beginComputePass();
    renderer.cull(pass);
    pass.end();
    after?.(frame);
  };

/** Draws `drawn` into a render pass of the frame, after flushing `things`. */
type Pass = ReturnType<Frame['encoder']['beginRenderPass']>;
const drawing =
  (things: { flush(): void }, drawn: { draw(pass: Pass): void }) => (frame: Frame) => {
    things.flush();
    const pass = frame.encoder.beginRenderPass({
      colorAttachments: { view: {} as GPUTextureView },
    });
    drawn.draw(pass);
    return pass;
  };

/** The floats of the first `rows` 80-byte rows of `buffer`. */
const rowsOf = (bytes: (buffer: never) => Uint8Array, buffer: unknown, rows: number) =>
  new Float32Array(bytes(buffer as never).buffer, 0, rows * 20);

const CULL = ['begin-compute', 'dispatch', 'dispatch', 'end-compute', 'submit'];

describe('instances', () => {
  it('writes rows from the identity and white chalk, and lists only when rows come or go', () => {
    const { root, log, bytes } = recordingRoot();
    const { pool, box } = scene(root);
    const things = instances.create(root, pool, { capacity: 4 });
    const frame = framesOf(root, log);
    const listed = () => {
      const before = log.writes.length;
      expect(frame(() => things.flush())).toEqual([]);
      return log.writes.slice(before).some((write) => write.buffer.label.endsWith('_listing'));
    };
    expect(listed()).toBe(false);

    const first = things.add(box);
    things.add(box, {
      position: [1, 2, 3],
      rotation: Float32Array.of(0, 0, 0, 1),
      scale: 2,
      ...materials.metal(d.vec3f(1, 0.5, 0), 0.25),
    });
    expect(listed()).toBe(true);
    const floats = rowsOf(bytes, log.writes.find((write) => write.size === 2 * 80)!.buffer, 2);
    const words = new Uint32Array(floats.buffer, 0, 40);
    // position, mesh, rotation, scale, roughness, color, metallic, emission, opacity
    expect([...floats.subarray(0, 3), words[3], ...floats.subarray(4, 20)]).toEqual([
      0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,
    ]);
    expect([...floats.subarray(20, 23), ...floats.subarray(28, 40)]).toEqual([
      1, 2, 3, 2, 2, 2, 0.25, 1, 0.5, 0, 1, 0, 0, 0, 1,
    ]);

    things.write(first, { position: [0, 1, 0] });
    expect(listed()).toBe(false);

    // A dispatch over the live rows lists what the next draw reads, as a flush does
    const written = log.writes.length;
    things.add(box);
    things.live().span!();
    expect(log.writes.slice(written).some(({ buffer }) => buffer.label.endsWith('_listing'))).toBe(
      true,
    );
    expect(listed()).toBe(false);
    things.remove(first);
    expect(listed()).toBe(true);
    expect(things.has(first)).toBe(false);
    expect(() => things.write(first, { scale: 1 })).toThrow('stale');
  });

  it('draws each mesh directly through one pipeline with no device feature', () => {
    const { root, log } = recordingRoot();
    const { pool, box, plane, view, light } = scene(root);
    const things = instances.create(root, pool, { capacity: 16 });
    const drawn = hdr(root, view).add(things.renderer().pipe(light.inject()));
    const before = log.pipelines;
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    for (let i = 0; i < 3; i++) things.add(box, { position: [i, 0, 0] });
    const flat = things.add(plane);

    const { calls } = watch(root);
    const frame = framesOf(root, log);
    const record = () => {
      const from = calls.length;
      frame((each) => drawing(things, drawn)(each).end());
      return calls.slice(from);
    };
    // Each mesh's rows follow the pool's 4 starts, the box's first.
    const both = record();
    expect(both.slice(0, 3).map(([name]) => name)).toEqual([
      'setPipeline',
      'setBindGroup',
      'setIndexBuffer',
    ]);
    expect(both.slice(3)).toEqual([
      ['drawIndexed', box.indexCount, 3, box.firstIndex, box.baseVertex, 4],
      ['drawIndexed', plane.indexCount, 1, plane.firstIndex, plane.baseVertex, 7],
    ]);
    expect(log.pipelines - before).toBe(1);
    things.remove(flat);
    expect(record().slice(3)).toEqual([
      ['drawIndexed', box.indexCount, 3, box.firstIndex, box.baseVertex, 4],
    ]);
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });

  it("binds the same objects every frame, making none, until a mesh's textures arrive", async () => {
    const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
    const { pool, box, view } = scene(root);
    const light = lighting.create(root, { shadow: {} });
    const things = instances.create(root, pool, { capacity: 1024 });
    const renderer = things.renderer().pipe(light.inject());
    const drawn = hdr(root, view).add(renderer);
    const cast = light.shadow.add(renderer);
    const model = pool.add({
      meshes: [part([1, 1, 1, 1], TEXTURED)],
      images: [{ width: 1, height: 1, pixels: new Uint8Array([255, 0, 0, 255]) }],
    });
    things.add(box);
    things.add(model);

    const { calls, made } = watch(root);
    const frame = framesOf(root, log);
    const record = () => {
      const before = calls.length;
      frame((each) => {
        things.flush();
        light.shadow.record(each.encoder, [cast]);
        drawing({ flush() {} }, drawn)(each).end();
      });
      return calls.slice(before);
    };
    const first = record();
    const counts = { ...made, pipelines: log.pipelines };
    const second = record();
    expect({ ...made, pipelines: log.pipelines }).toEqual(counts);
    expect(second).toHaveLength(first.length);
    second.forEach((call, i) => call.forEach((argument, j) => expect(argument).toBe(first[i][j])));

    const index = model.meshes[0].index;
    const fallback = root.unwrap(pool.texturesOf(index));
    await model.ready;
    const textures = root.unwrap(pool.texturesOf(index));
    expect(textures).not.toBe(fallback);
    expect(groupsIn(first)).not.toContain(textures);
    expect(groupsIn(record())).toContain(textures);
  });

  // One group leaves none for the mesh's, as layers and a shared group do for a textured mesh.
  it.each([
    { maxBindGroups: 4, colored: 1, meshGroups: 3 },
    { maxBindGroups: 1, colored: 2, meshGroups: 0 },
  ])('culls without indirect-first-instance, $maxBindGroups bind groups', async (each) => {
    const { root, log } = recordingRoot({ limits: { maxBindGroups: each.maxBindGroups } });
    const { pool, box, plane, view, light } = scene(root);
    const things = instances.create(root, pool, { capacity: 1024 });
    const renderer = things.renderer({ blend: 'translucent', cull: true }).pipe(light.inject());
    const ghosts = hdr(root, view).add(renderer);
    const grouped = vi.spyOn(root, 'createBindGroup');
    const before = log.pipelines;
    await ghosts.initAsync();
    // The colour pipelines and the culling's two kernels; the pool's meshes bind ahead.
    expect(log.pipelines - before).toBe(each.colored + 2);
    expect(grouped).toHaveBeenCalledTimes(each.meshGroups && 2);
    const late = pool.add({ meshes: [part([1, 1, 1, 1])], images: [] });
    for (const mesh of [box, plane, late]) things.add(mesh);

    const { calls, named } = watch(root);
    framesOf(
      root,
      log,
    )(culling(things, renderer, (frame) => drawing({ flush() {} }, ghosts)(frame).end()));
    expect(named('drawIndexedIndirect')).toHaveLength(3);
    expect(log.pipelines - before).toBe(each.meshGroups ? 3 : 5);
    expect(grouped).toHaveBeenCalledTimes(each.meshGroups);
    const meshGroups = calls.filter(([name, index]) => name === 'setBindGroup' && index === 1);
    expect(new Set(meshGroups.map((call) => call[2])).size).toBe(each.meshGroups);
  });

  it('casts with a depth pipeline that reads positions only, and refuses what leaves depth alone', async () => {
    const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
    const { pool, box, view } = scene(root);
    const light = lighting.create(root, { shadow: {} });
    const things = instances.create(root, pool, { capacity: 1024 });
    const renderer = things.renderer().pipe(light.inject());
    const lit = hdr(root, view);
    lit.add(renderer);
    things.add(box);

    const before = log.pipelines;
    await Promise.all([lit.initAsync(), light.shadow.initAsync()]);
    expect(log.pipelines - before).toBe(1);
    const cast = light.shadow.add(renderer);
    await light.shadow.initAsync();
    expect(log.pipelines - before).toBe(2);
    const events = framesOf(
      root,
      log,
    )((frame) => {
      things.flush();
      light.shadow.record(frame.encoder, [cast]);
    });
    expect(events.slice(events.indexOf('begin-render'))).toEqual([
      'begin-render',
      'draw-indexed',
      'end-render',
      'submit',
    ]);
    expect(casting(log.shaders)).not.toContain('unpack2x16snorm');

    for (const blend of ['translucent', 'clear'] as const) {
      const see = things.renderer({ blend }).pipe(light.inject());
      expect(() => light.shadow.add(see)).toThrow(`blend: '${blend}' leaves depth alone`);
    }
  });

  it('draws each look of mesh through a pipeline of its own: two-sided, masked, textured or none', async () => {
    const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
    const { view } = scene(root);
    const pool = meshPool.create(root, { vertices: 100, indices: 200, capacity: 4 });
    const box = pool.add(meshes.box());
    const model = pool.add({
      meshes: [
        part([1, 1, 1, 1], { doubleSided: true }),
        part([1, 1, 1, 1], { alpha: 'mask' }),
        part([1, 1, 1, 1], TEXTURED),
      ],
      images: WHITE,
    });
    expect(
      [box, ...model.meshes].map((mesh) => [mesh.doubleSided, mesh.masked, mesh.textured]),
    ).toEqual([
      [false, false, false],
      [true, false, false],
      [false, true, true],
      [false, false, true],
    ]);

    const culls: (GPUCullMode | undefined)[] = [];
    const create = root.device.createRenderPipelineAsync.bind(root.device);
    root.device.createRenderPipelineAsync = (descriptor) => {
      culls.push(descriptor.primitive?.cullMode);
      return create(descriptor);
    };
    const light = lighting.create(root, { shadow: {} });
    const things = instances.create(root, pool, { capacity: 1024 });
    const renderer = things.renderer().pipe(light.inject());
    const lit = hdr(root, view);
    lit.add(renderer);
    light.shadow.add(renderer);
    things.add(box);
    things.add(model);

    const before = log.pipelines;
    const shaders = log.shaders.length;
    await Promise.all([lit.initAsync(), light.shadow.initAsync()]);
    // Colour for each look; shadow for the box, the two-sided mesh and the masked one, since
    // textures alone don't change how a mesh casts.
    expect(log.pipelines - before).toBe(7);
    expect(culls.toSorted()).toEqual(['back', 'back', 'back', 'back', 'back', 'none', 'none']);
    const made = log.shaders.slice(shaders);
    expect(made.filter((code) => code.includes('discard'))).toHaveLength(2);
    // The masked mesh casts through a fragment that reads its colour's alpha, at its own depth.
    const masking = made.filter((code) => /alphaCutoff/.test(code));
    expect(masking.filter((code) => /@fragment fn [^\n]*\) \{\n/.test(code))).toHaveLength(1);
    expect(made.filter((code) => code.includes('frag_depth'))).toHaveLength(0);
    // Its colour pass samples the colour once, for both the mask and the material.
    const maskedColor = masking.find((code) => code.includes('textureSample(metallicRoughness'))!;
    expect(maskedColor.match(/textureSample\(\s*color\b/g)).toHaveLength(1);

    // With textures ignored, nothing reads a mask and the textured mesh shares the box's pipeline.
    const plain = hdr(root, view);
    plain.add(things.renderer({ textured: false }).pipe(light.inject()));
    const untextured = log.shaders.length;
    await plain.initAsync();
    const ignoring = log.shaders.slice(untextured);
    expect(ignoring.some((code) => code.includes('discard') || /textureSample\(/.test(code))).toBe(
      false,
    );
  });

  it('culls in the pass it is given, for each description it was added to while it is enabled', async () => {
    const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
    const { pool, box, plane, view } = scene(root);
    let on = true;
    const light = lighting.create(root, { shadow: { enabled: () => on } });
    const things = instances.create(root, pool, { capacity: 600 });
    const renderer = things.renderer({ cull: true }).pipe(light.inject());
    const lit = hdr(root, view);
    lit.add(renderer);
    const inShadow = light.shadow.add(renderer);
    for (let i = 0; i < 300; i++) things.add(box, { position: [i, 0, 0] });

    const before = log.pipelines;
    await Promise.all([lit.initAsync(), light.shadow.initAsync()]);
    // The colour pipeline and the shadow's, and two kernels for each view.
    expect(log.pipelines - before).toBe(2 + 2 * 2);

    const run = framesOf(root, log);
    const record = culling(things, renderer, (frame) =>
      light.shadow.record(frame.encoder, [inShadow]),
    );
    expect(run(record)).toEqual([
      'begin-compute',
      ...Array<string>(4).fill('dispatch'),
      'end-compute',
      'begin-render',
      'draw-indexed-indirect',
      'end-render',
      'submit',
    ]);
    const steady = log.counts();
    run(record);
    expect(log.counts()).toEqual(steady);

    // A mesh draws only while it has instances
    const flat = things.add(plane);
    expect(run(record).filter((event) => event.startsWith('draw'))).toHaveLength(2);
    things.remove(flat);
    expect(run(record).filter((event) => event.startsWith('draw'))).toHaveLength(1);
    on = false;
    expect(run(record)).toEqual(CULL);
  });

  it('culls only the rows filled reports, sized on the GPU through one more buffer and kernel', async () => {
    const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
    const { pool, box, view, light } = scene(root);
    const gathered = root.createMutable(d.u32);
    root.unwrap(gathered.buffer); // the caller's, not the set's
    const count = gathered.buffer.as('readonly');
    const run = framesOf(root, log);
    const culledBy = async (options: { filled?: () => number }) => {
      const things = instances.create(root, pool, { capacity: 1, ...options });
      const renderer = things.renderer({ cull: true }).pipe(light.inject());
      things.add(box);
      const from = log.counts();
      await hdr(root, view).add(renderer).initAsync();
      const record = culling(things, renderer);
      const events = run(record);
      const { buffers, pipelines } = log.counts();
      return {
        record,
        events,
        made: { buffers: buffers - from.buffers, pipelines: pipelines - from.pipelines },
      };
    };
    const plain = await culledBy({});
    const bounded = await culledBy({
      filled: () => {
        'use gpu';
        return count.$;
      },
    });
    expect(bounded.made).toEqual({
      buffers: plain.made.buffers + 1,
      pipelines: plain.made.pipelines + 1,
    });
    expect(plain.events).toEqual(CULL);
    expect(bounded.events).toEqual([
      'begin-compute',
      'dispatch',
      'dispatch-indirect',
      'dispatch-indirect',
      'end-compute',
      'submit',
    ]);
    const steady = log.counts();
    run(bounded.record);
    expect(log.counts()).toEqual(steady);
  });

  it('culls every layer of a layered description in one pair of dispatches, drawing each its own list', async () => {
    const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
    const { pool, box, plane, light } = scene(root);
    const things = instances.create(root, pool, { capacity: 600 });
    const renderer = things.renderer({ cull: true }).pipe(light.inject());
    const casters = layeredCasters(root, 3);
    const drawn = casters.add(renderer);
    for (let i = 0; i < 300; i++) things.add(i % 2 ? box : plane, { position: [i, 0, 0] });

    const before = log.pipelines;
    await casters.initAsync();
    // One cast pipeline and the culling's two kernels, whatever the number of layers.
    expect(log.pipelines - before).toBe(1 + 2);

    const { named } = watch(root);
    const run = framesOf(root, log);
    const record = culling(things, renderer, (frame) => casters.record(frame, drawn));
    const cast = ['begin-render', 'draw-indexed-indirect', 'draw-indexed-indirect', 'end-render'];
    expect(run(record)).toEqual([
      'begin-compute',
      'dispatch',
      'dispatch',
      'end-compute',
      ...cast,
      ...cast,
      ...cast,
      'submit',
    ]);
    expect(named('dispatchWorkgroups').map((call) => call.slice(1, 3))).toEqual([
      [2, 3],
      [2, 3],
    ]);
    // Each layer's records, one per mesh the pool holds, follow those of the layers before it.
    expect(named('drawIndexedIndirect').map(([, , offset]) => offset)).toEqual(
      [0, 1, 2].flatMap((k) => [recordOf(k, plane), recordOf(k, box)]),
    );
    const steady = log.counts();
    run(record);
    expect(log.counts()).toEqual(steady);
  });

  it('refuses culling without cull or bounds, a range without culling, and invalid ranges', () => {
    const { root } = recordingRoot({ features: FIRST_INSTANCE });
    const { pool, view, light } = scene(root);
    const things = instances.create(root, pool, { capacity: 1024 });
    const plain = things.renderer().pipe(light.inject());
    expect(() => plain.cull({} as Parameters<instances.Renderer['cull']>[0])).toThrow(
      'without `cull: true`',
    );
    const culled = (kind: instances.AnyKind) => () =>
      instances
        .create(root, pool, { kind, capacity: 1024 })
        .renderer({ cull: true })
        .pipe(light.inject());
    expect(culled(instances.define('Waving', { deform: wave }))).toThrow("'Waving' uses deform");
    const bounded = instances.define('Bounded', {
      deform: wave,
      bounds: (_, base) => {
        'use gpu';
        return instances.Sphere({ center: base.center, radius: base.radius + 1 });
      },
    });
    expect(culled(bounded)).not.toThrow();

    const make =
      (range: Range, cull = true) =>
      () =>
        things.renderer({ cull, ...range, eye: view }).pipe(light.inject());
    expect(make({ to: 10 }, false)).toThrow('requires cull: true');
    expect(make({ from: -1 })).toThrow(RangeError);
    expect(make({ from: 10, to: 10 })).toThrow(RangeError);
    expect(make({ to: 10, fade: -1 })).toThrow(RangeError);
    expect(make({ from: 5, to: 10, fade: 2 })).not.toThrow();
    expect(() => things.renderer({ cull: true, to: 10 }).pipe(light.inject())).toThrow(
      'requires eye',
    );
  });

  it("adds a model as a row per mesh under one id, from each mesh's factors and the set's defaults", () => {
    const { root, bytes } = recordingRoot();
    const { pool, box, plane } = scene(root);
    const model = pool.add({ meshes: [part([1, 0, 0, 1]), part([0, 0, 1, 1])], images: [] });
    const things = instances.create(root, pool, {
      capacity: 4,
      defaults: { roughness: 0.25, scale: 2 },
    });
    const crate = things.add(box, { roughness: 0.75 });
    const figure = things.add(model, (mesh, index) => ({
      emission: [index, 0, 0],
      color: mesh.material.color,
    }));
    expect([things.count, things.span]).toEqual([2, 3]);
    things.fields.position.set(figure, 4, 5, 6);
    things.flush();

    const floats = rowsOf(bytes, things.buffers.host!, 3);
    // Each row: position, scale.x, roughness, color, emission.x
    expect(
      [0, 20, 40].map((at) => [
        ...floats.subarray(at, at + 3),
        floats[at + 8],
        floats[at + 11],
        ...floats.subarray(at + 12, at + 15),
        floats[at + 16],
      ]),
    ).toEqual([
      [0, 0, 0, 2, 0.75, 1, 1, 1, 0],
      [4, 5, 6, 2, 0.25, 1, 0, 0, 0],
      [4, 5, 6, 2, 0.25, 0, 0, 1, 1],
    ]);
    expect(things.fields.position.get(figure, d.vec3f())).toEqual(d.vec3f(4, 5, 6));
    expect('mesh' in things.fields).toBe(false);
    expect([0, 1, 2].map((slot) => things.idAt(slot))).toEqual([crate, figure, figure]);
    expect(things.slotOf(figure)).toBe(1);
    expect(things.live().capacity).toBe(4);
    expect(() => things.idAt(3)).toThrow('Slot 3 holds no row.');
    expect(() => things.add(model)).toThrow('4-row capacity. A model takes one row per mesh.');
    things.clear();
    expect([things.count, things.span, things.has(figure)]).toEqual([0, 0, false]);

    // A model is added whole or not at all, so one whose values throw can be added again
    const pair = { meshes: [box, plane] };
    expect(() =>
      things.add(pair, (_mesh, index) => {
        if (index === 1) throw new Error('no values');
        return { color: [1, 0, 0] };
      }),
    ).toThrow('no values');
    expect([things.count, things.span]).toEqual([0, 0]);
    const id = things.add(pair, () => ({ color: [0, 0, 1] }));
    expect([...things.fields.color.get(id, d.vec3f())]).toEqual([0, 0, 1]);

    const other = meshPool.create(root, { capacity: 64, vertices: 100, indices: 200 });
    expect(() => things.add(other.add(meshes.box()))).toThrow('another pool');
    expect(() => things.add({ meshes: [] })).toThrow('no meshes');
  });

  it.each([false, true])(
    'keeps history for motion when the CPU moves a row (borrowed %s)',
    async (borrowed) => {
      const { root, log } = recordingRoot();
      const { pool, box, view, light } = scene(root);
      const things = instances.create(root, pool, { capacity: 4, history: true });
      const screen = targets.create(
        root,
        { width: 1, height: 1 },
        {
          hdr: { format: 'rgba16float' },
          motion: { format: 'rg16float' },
          depth: { format: 'depth24plus' },
        },
      );
      screen.fit();
      const moving = passes
        .create(root, {
          color: screen.hdr,
          outputs: { motion: { target: screen.motion, write: taa.motion } },
          depth: screen.depth,
        })
        .pipe(view.inject());
      const renderer = borrowed
        ? instances.from(root, things, {
            geometry: meshPool.source(pool, box),
            list: {
              capacity: 4,
              count: () => {
                'use gpu';
                return d.u32(1);
              },
              slot: (i) => {
                'use gpu';
                return i;
              },
            },
            place: (row) => {
              'use gpu';
              return instances.Placement({
                rotation: row.rotation,
                position: row.position,
                scale: row.scale,
              });
            },
          })
        : things.renderer();
      moving.add(renderer.pipe(light.inject()));
      await moving.initAsync();
      things.add(box);

      // Last frame's rows follow the current ones in the same buffer, so motion binds nothing more
      const vertex = log.shaders.find((code) => code.includes('@vertex'))!;
      expect(vertex).toContain('Instance_host[(i + 4u)]');
      expect(vertex).not.toContain('Instance_host_previous');
      // @ts-expect-error a set with history copies last frame's rows in the frame
      expect(() => things.flush()).toThrow('flush(frame)');
      frames.create(root, (frame) => things.flush(frame)).run(0);
    },
  );
});

/** Lit or dark, nothing between: a cel-shaded `reflect`. */
const toon = (
  material: shading.Material,
  point: shading.Point,
  direction: d.v3f,
  radiance: d.v3f,
) => {
  'use gpu';
  return material.color * radiance * std.step(0.5, std.dot(point.normal, direction));
};

const wholly = (pixel: instances.Pixel<unknown>, base: shading.Material) => {
  'use gpu';
  return instances.Shaded({ point: pixel.point, material: base });
};

const lace = (pixel: instances.Pixel<unknown>) => {
  'use gpu';
  return std.step(0.5, std.fract(pixel.point.uv.x * 8));
};

describe('kinds', () => {
  it("lay their own fields after every instance's, and move the transform to the device part", () => {
    const Fish = instances.define('Fish', {
      host: { belly: d.vec3f, speed: d.f32 },
      device: { velocity: d.vec3f },
      transform: 'device',
    });
    expect(d.sizeOf(Fish['~parts'].host!)).toBe(64);
    expect(d.sizeOf(Fish['~parts'].device!)).toBe(64);
    expectTypeOf(Fish['~kind'].moved).toEqualTypeOf<'device'>();

    const { root, log, bytes } = recordingRoot();
    const { pool, box } = scene(root);
    const school = instances.create(root, pool, { kind: Fish, capacity: 4 });
    school.add(box, {
      position: [1, 2, 3],
      color: [1, 0, 0],
      belly: [0, 0, 1],
      speed: 2,
      velocity: [4, 5, 6],
    });
    frames.create(root, () => school.flush()).run(0);
    const [host, device] = log.writes
      .filter((write) => write.size === 64)
      .map((write) => [...new Float32Array(bytes(write.buffer).buffer, 0, 16)]);
    // color, roughness, emission, metallic, mesh, opacity, belly, speed
    expect(host).toEqual([1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 2]);
    // rotation, position, scale, velocity
    expect(device).toEqual([0, 0, 0, 1, 1, 2, 3, 0, 1, 1, 1, 0, 4, 5, 6, 0]);
  });

  it('draw a surface once, cutting out only by its coverage, and twice when asked for a prepass', async () => {
    const Whole = instances.define('Whole', { surface: wholly });
    const Lace = instances.define('Lace', { surface: wholly, coverage: lace });
    const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
    const { pool, box, view, light } = scene(root);
    const frame = framesOf(root, log);
    const drawn = async (kind: typeof Whole | typeof Lace, options = {}, samples = 1) => {
      const set = instances.create(root, pool, { kind: kind as typeof Whole, capacity: 4 });
      set.add(box);
      const lit = hdr(root, view, samples);
      const built = lit.add(set.renderer(options).pipe(light.inject()));
      const shaders = log.shaders.length;
      await lit.initAsync();
      const events = frame((each) => {
        set.flush();
        const pass = lit.begin(each.encoder);
        built.draw(pass);
        pass.end();
      });
      const fragments = log.shaders.slice(shaders).filter((code) => code.includes('@fragment'));
      return {
        draws: events.filter((event) => event.startsWith('draw')).length,
        discards: fragments.map((code) => code.includes('discard')),
      };
    };

    expect(await drawn(Whole)).toEqual({ draws: 1, discards: [false] });
    expect(await drawn(Lace)).toEqual({ draws: 1, discards: [true] });
    expect(await drawn(Lace, { prepass: true })).toEqual({ draws: 2, discards: [false, true] });
    // Multisampled, coverage selects samples, sharpened to a pixel
    const sampled = log.shaders.length;
    await drawn(Lace, {}, 4);
    expect(log.shaders.slice(sampled).some((code) => code.includes('fwidth'))).toBe(true);

    // A mesh's mask cuts a surface too, in the prepass alone where there is one
    pool.add({ meshes: [part([1, 1, 1, 1], { alpha: 'mask' })], images: [] });
    expect((await drawn(Whole)).discards).toEqual([false, true]);
    expect((await drawn(Whole, { prepass: true })).discards).toEqual([false, false, false, true]);
  });

  it('pipe fills into their pipelines, after the lighting so one can fill its hooks', async () => {
    const tint = tgpu.accessor(d.vec3f);
    const Tinted = instances.define('Tinted', {
      material: () => {
        'use gpu';
        return materials.matte(tint.$);
      },
    });
    const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
    const { pool, view } = scene(root);
    const light = lighting.create(root, { shading: { reflect: shading.lambert } });
    const set = instances.create(root, pool, { kind: Tinted, capacity: 1024 });

    const tinted = hdr(root, view);
    tinted.add(
      set
        .renderer()
        .pipe(light.inject())
        .pipe((cfg) => cfg.with(tint, d.vec3f(1, 0, 0)).with(shading.reflect, toon)),
    );
    await tinted.initAsync();
    const fragment = log.shaders.find((code) => code.includes('@fragment'))!;
    expect(fragment).toContain('fn toon');
    expect(fragment).not.toContain('fn lambert');
    const untinted = hdr(root, view);
    untinted.add(set.renderer().pipe(light.inject()));
    await expect(untinted.initAsync()).rejects.toThrow('Missing value');
  });

  it('turn +z towards a direction, keeping +x level and +y up', () => {
    for (const direction of [
      [1, 0, 0],
      [0, 0, -1],
      [1, 1, 0],
      [0.3, -0.5, 0.8],
      [0, 1, 0],
    ]) {
      const q = instances.toward(d.vec3f(...(direction as [number, number, number])));
      const length = Math.hypot(...direction);
      turn(q, [0, 0, 1]).forEach((value, axis) =>
        expect(value).toBeCloseTo(direction[axis] / length, 5),
      );
      expect(turn(q, [1, 0, 0])[1]).toBeCloseTo(0, 5);
      expect(turn(q, [0, 1, 0])[1]).toBeGreaterThanOrEqual(-1e-6);
    }
  });
});

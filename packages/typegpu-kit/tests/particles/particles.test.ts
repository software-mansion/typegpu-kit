import * as machines from '../../src/machines.ts';
import * as picker from '../../src/picker.ts';
import * as lists from '../../src/lists.ts';
import * as frames from '../../src/frames.ts';
import * as cameras from '../../src/cameras.ts';
import * as clock from '../../src/clock.ts';
import * as passes from '../../src/passes.ts';
import * as pipelines from '../../src/pipelines.ts';
import * as shading from '../../src/render/shading.ts';
import * as table from '../../src/table.ts';
import * as targets from '../../src/targets.ts';
import { census } from '@typegpu/kit/debug';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { describe, expect, expectTypeOf, it, vi } from 'vitest';
import { Particle, type Particles } from '../../src/particles/particles.ts';
import * as particles from '../../src/particles/particles.ts';
import * as trails from '../../src/particles/trails.ts';
import { stagesOf } from '../stages.ts';

const step = 1 / 60;

/** A canvas's passes, which draw into it alone. */
const canvasOf = (root: TgpuRoot, format: GPUTextureFormat = 'rgba16float') =>
  passes.create(root, { color: offscreenSurface(root, { width: 4, height: 3, format }) });

function setup(capacity = 256, options: Partial<particles.Options> = {}) {
  const recording = recordingRoot();
  const { root } = recording;
  const view = cameras.orbit(root, {
    size: { width: 4, height: 3 },
    target: [0, 0, 0],
    distance: 5,
  });
  const sparks = particles.create(root, { camera: view, capacity, step, ...options });

  return { recording, root, view, sparks };
}

const spark = () => {
  'use gpu';
  return Particle({
    position: d.vec3f(),
    age: 0,
    velocity: d.vec3f(0, 1, 0),
    life: 1,
    color: d.vec4f(1),
    size: 0.1,
    seed: 0.5,
  });
};

/** Lights a particle at its centre, facing the eye, with the lighting piped into it. */
const lit = (chip: Particle, local: d.v2f) => {
  'use gpu';
  const facing = cameras.towards(cameras.current.$, chip.position);
  const color = shading.shade(
    shading.Material({
      color: chip.color.xyz,
      roughness: 1,
      emission: d.vec3f(),
      metallic: 0,
      occlusion: 1,
    }),
    shading.pointAt(chip.position, facing),
  );
  const alpha = chip.color.w * std.saturate(1 - std.dot(local, local));
  return d.vec4f(color * alpha, alpha);
};

const Clips = d.struct({ current: d.vec4f, previous: d.vec4f });
const motion = passes.output(d.vec2f, {
  varyings: Clips,
  previous: true,
  vary: (current: { position: d.v4f }, previous: { position: d.v4f }) => {
    'use gpu';
    return Clips({ current: current.position, previous: previous.position });
  },
  write: (_seen: unknown, clips) => {
    'use gpu';
    return clips.current.xy / clips.current.w - clips.previous.xy / clips.previous.w;
  },
});
const id = passes.output(d.u32, {
  write: (pixel: { id: number }) => {
    'use gpu';
    return pixel.id;
  },
});

/** A description with colour, motion, ids and depth, as a scene's passes might write. */
function described(root: TgpuRoot) {
  const screen = targets.create(
    root,
    { width: 4, height: 3 },
    {
      hdr: { format: 'rgba16float' },
      motion: { format: 'rg16float' },
      id: { format: 'r32uint' },
      depth: { format: 'depth24plus' },
    },
  );
  screen.fit();
  return passes.create(root, {
    color: screen.hdr,
    depth: screen.depth,
    outputs: {
      motion: { target: screen.motion, write: motion },
      id: { target: screen.id, write: id },
    },
  });
}

/** The colour blend of a pipeline's one target. */
const blendOf = (descriptor: GPURenderPipelineDescriptor) =>
  [...descriptor.fragment!.targets][0]!.blend!.color;

describe('particles', () => {
  it('compiles a spawn, a step and live lists, and the draw each description adds', async () => {
    const { recording, sparks } = setup();
    await sparks.initAsync();
    expect(recording.log.pipelines).toBe(4);

    // A description's warm-up compiles its drawings' kernels too.
    const { log, root: second } = recordingRoot();
    const view = cameras.orbit(second, {
      size: { width: 4, height: 3 },
      target: [0, 0, 0],
      distance: 5,
    });
    const embers = particles.create(second, { camera: view, capacity: 4, step });
    const canvas = canvasOf(second);
    canvas.add(embers.drawing);
    await canvas.initAsync();
    expect(log.pipelines).toBe(5);
    expect(log.shaders.filter((code) => code.includes('@vertex'))).toHaveLength(1);
  });

  it('starts its label, gravity and drag at the defaults, under its options', () => {
    const { recording, root, view, sparks } = setup();
    const bubbles = particles.create(root, {
      camera: view,
      capacity: 4,
      step,
      label: 'bubbles',
      settings: { gravity: [0, 1.2, 0] },
    });
    expect([sparks.drawing.label, bubbles.drawing.label]).toEqual(['particles', 'bubbles']);

    const floats = (buffer: GPUBuffer) => [
      ...new Float32Array(recording.bytes(buffer).slice().buffer),
    ];
    expect(floats(root.unwrap(sparks.settings.buffer))).toEqual([
      ...Float32Array.of(0, -9.8, 0, 1),
    ]);
    expect(floats(root.unwrap(bubbles.settings.buffer))).toEqual([
      ...Float32Array.of(0, 1.2, 0, 1),
    ]);
  });

  it('spawns queued bursts in one dispatch, each seeded by one `random` draw, then forgets them', () => {
    const random = vi.fn<() => number>().mockReturnValueOnce(0.375).mockReturnValueOnce(0.625);
    const { recording, root, sparks } = setup(256, { random });
    expect(sparks.burst({ count: 50, position: [1, 2, 3] })).toBe(true);
    expect(sparks.burst({ count: 30, position: [0, 0, 0], color: [1, 0.5, 0, 1] })).toBe(true);

    const frame = () => {
      const encoder = root.createCommandEncoder();
      const host = frames.manual();
      const batch = host.begin(encoder, 0);
      const pass = encoder.beginComputePass();
      sparks.spawn(pass, batch);
      pass.end();
      encoder.submit();
      host.settle(batch, 'submitted');
    };

    frame();
    expect(recording.log.events.filter((event) => event === 'dispatch')).toHaveLength(1);

    // Two records of 80 bytes, each starting with its position and then its count, with its seed
    // in word 18.
    const written = recording.log.writes.find((write) => write.size === 2 * 80)!;
    const bytes = recording.bytes(written.buffer);
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    const floats = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    expect([...floats.subarray(0, 3)]).toEqual([1, 2, 3]);
    expect(words[3]).toBe(50);
    expect(words[20 + 3]).toBe(30);
    expect([floats[18], floats[20 + 18]]).toEqual([0.375, 0.625]);
    expect(random).toHaveBeenCalledTimes(2);

    frame();
    expect(recording.log.events.filter((event) => event === 'dispatch')).toHaveLength(1);
  });

  it('streams the particles its steps owe at a rate, carrying the fraction to the next spawn', () => {
    const { recording, root, sparks } = setup();
    const at: [number, number, number] = [0, 0, 0];
    const smoke = sparks.stream(45, { position: at });
    const queued: number[][] = [];

    for (const steps of [4, 3, 1, 0]) {
      const before = recording.log.writes.length;
      const encoder = root.createCommandEncoder();
      const host = frames.manual();
      const batch = host.begin(encoder, 0);
      const pass = encoder.beginComputePass();
      sparks.spawn(pass, batch);
      for (let i = 0; i < steps; i++) sparks.step(pass);
      pass.end();
      encoder.submit();
      host.settle(batch, 'submitted');
      // One record of 80 bytes: its position, then its count
      const write = recording.log.writes.slice(before).find((written) => written.size === 80);
      if (write) {
        const bytes = recording.bytes(write.buffer);
        const words = new Uint32Array(bytes.buffer, bytes.byteOffset, 4);
        queued.push([new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0], words[3]]);
      }
      at[0] += 1;
      smoke.rate = 90;
    }

    // 3 owed by four steps at 45 a second, then 4.5 by three at 90, then 0.5 + 1.5 by one, each
    // from where the burst stood at its spawn
    expect(queued).toEqual([
      [1, 3],
      [2, 4],
      [3, 2],
    ]);
    expect(() => (smoke.rate = -1)).toThrow('a stream takes 0 or more particles a second');
  });

  it('spawns in separately submitted simulation ticks without compaction', () => {
    const {
      root,
      recording: { log },
      sparks,
    } = setup();
    for (let tick = 0; tick < 2; tick++) {
      sparks.burst({ count: 10, position: [tick, 0, 0] });
      const encoder = root.createCommandEncoder();
      const host = frames.manual();
      const batch = host.begin(encoder, 0);
      const pass = encoder.beginComputePass();
      sparks.spawn(pass, batch);
      sparks.step(pass);
      pass.end();
      encoder.submit();
      host.settle(batch, 'submitted');
    }
    expect(log.events.filter((event) => event === 'dispatch')).toHaveLength(4);
  });

  it('refuses a second spawn of bursts in one pass, whose upload would replace the first', () => {
    const { root, recording, sparks } = setup();
    const encoder = root.createCommandEncoder();
    const host = frames.manual();
    const batch = host.begin(encoder, 0);
    const pass = encoder.beginComputePass();
    sparks.burst({ count: 10, position: [0, 0, 0] });
    sparks.spawn(pass, batch);
    sparks.spawn(pass, batch);
    sparks.burst({ count: 10, position: [1, 0, 0] });
    expect(() => sparks.spawn(pass, batch)).toThrow('a second `spawn` in one submission');
    pass.end();
    encoder.submit();
    host.settle(batch, 'submitted');

    // The refused burst waits for the next pass
    const next = host.begin(root.createCommandEncoder(), 1);
    const retry = next.encoder.beginComputePass();
    sparks.spawn(retry, next);
    retry.end();
    next.encoder.submit();
    host.settle(next, 'submitted');
    expect(recording.log.events.filter((event) => event === 'dispatch')).toHaveLength(2);
  });

  it('trims bursts to its capacity, and refuses them past its capacity or its queue', () => {
    const { recording, root, view } = setup();
    const small = particles.create(root, { camera: view, capacity: 100, step, bursts: 3 });
    const at = [0, 0, 0] as const;

    expect(small.burst({ count: 80, position: at })).toBe(true);
    expect(small.burst({ count: 80, position: at })).toBe(true);
    expect(small.burst({ count: 1, position: at })).toBe(false);
    expect(small.burst({ count: 0, position: at })).toBe(false);
    expect(() => small.burst({ count: NaN, position: at })).toThrow(RangeError);

    const encoder = root.createCommandEncoder();
    const host = frames.manual();
    const batch = host.begin(encoder, 0);
    const pass = encoder.beginComputePass();
    small.spawn(pass, batch);
    pass.end();
    encoder.submit();
    host.settle(batch, 'submitted');

    // Two records of 80 bytes; the count is the fourth word of each.
    const written = recording.log.writes.find((write) => write.size === 2 * 80)!;
    const bytes = recording.bytes(written.buffer);
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    expect([words[3], words[20 + 3]]).toEqual([80, 20]);

    for (let i = 0; i < 3; i++) expect(small.burst({ count: 1, position: at })).toBe(true);
    expect(small.burst({ count: 1, position: at })).toBe(false);
  });

  it('lets another module’s kernel emit through its inject', async () => {
    const { recording, root, sparks } = setup();

    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      sparks.emit(spark());
    });

    await root.pipe(sparks.inject()).createComputePipeline({ compute: kernel }).initAsync();
    expect(recording.log.shaders.at(-1)).toContain('atomicAdd');
  });

  it('gives its capacity and a filled live test to modules that run over its pool', async () => {
    const { recording, root, sparks } = setup(64);
    const live = sparks.live();
    expect(live.capacity).toBe(64);

    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      if (live.alive(3)) return;
    });

    await root.createComputePipeline({ compute: kernel }).initAsync();
    expect(recording.log.shaders.at(-1)).toMatch(/array<Particle, 64>/);
  });

  it('lets one kernel emit into two systems, each through its own pool, unpiped', async () => {
    const { recording, root, view, sparks } = setup();
    const smoke = particles.create(root, { camera: view, capacity: 64, step });

    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      sparks.emit(spark());
      smoke.emit(spark());
    });

    await root.createComputePipeline({ compute: kernel }).initAsync();

    const wgsl = recording.log.shaders.at(-1)!;
    const pools = wgsl.matchAll(/var<storage, read_write> \w+: array<Particle, (\d+)>/g);
    expect([...pools].map(([, length]) => Number(length))).toEqual([256, 64]);
    expect(wgsl.match(/var<storage, read_write> \w+: atomic<u32>/g)).toHaveLength(2);
  });

  it('fills the camera in the step, and update carries the fill of what else it reads', async () => {
    const { recording, root, view } = setup();
    const wind = tgpu.accessor(d.vec3f);
    const breeze = root.createUniform(d.vec3f);

    const leaves = particles.create(root, {
      camera: view,
      capacity: 64,
      step,
      update: tgpu
        .fn((leaf: Particle) => {
          'use gpu';
          let next = Particle(leaf);
          const away = std.normalize(leaf.position - cameras.current.$.position);
          next.velocity = leaf.velocity + wind.$ + away;
          return next;
        })
        .pipe((cfg) => cfg.with(wind, breeze)),
    });
    await leaves.initAsync();

    const [stepping] = recording.log.shaders.filter((code) => code.includes('fn update'));
    expect(stepping).toBeDefined();
    expect(stepping).toMatch(/update\(next, [\d.]+f, i\)/); // the slot too, for those that read it
    expect(stepping!.match(/var<uniform>/g)!.length).toBeGreaterThanOrEqual(2);
  });

  it('blends over and tests the depth of its passes without writing it, when its options say so', () => {
    const { recording, root, view, sparks } = setup();
    const screen = targets.create(
      root,
      { width: 4, height: 3 },
      { color: { format: 'rgba16float' }, depth: { format: 'depth24plus' } },
    );
    screen.fit();
    const scene = passes.create(root, { color: screen.color, depth: screen.depth });
    const dust = particles.create(root, { camera: view, capacity: 64, step, blend: 'over' });
    const created = vi.spyOn(root.device, 'createRenderPipeline');
    const canvas = passes.create(root, { color: screen.color });
    const glowing = canvas.add(sparks.drawing);
    const dusty = scene.add(dust.drawing);

    const encoder = root.createCommandEncoder();
    const compute = encoder.beginComputePass();
    sparks.compact(compute, 0);
    dust.compact(compute, 0);
    compute.end();
    const light = encoder.beginRenderPass({ colorAttachments: { view: screen.color.view } });
    glowing.draw(light);
    light.end();
    const matter = scene.begin(encoder, { clear: false });
    dusty.draw(matter);
    matter.end();
    encoder.submit();

    expect(recording.log.events.filter((event) => event === 'draw-indirect')).toHaveLength(2);

    const [add, over] = created.mock.calls.map(([descriptor]) => descriptor);

    expect(add!.depthStencil).toBeUndefined();
    expect(blendOf(add!)).toEqual({ srcFactor: 'one', dstFactor: 'one', operation: 'add' });
    expect(over!.depthStencil).toEqual({
      format: 'depth24plus',
      depthWriteEnabled: false,
      depthCompare: 'less',
    });
    expect(blendOf(over!)).toEqual({
      srcFactor: 'one',
      dstFactor: 'one-minus-src-alpha',
      operation: 'add',
    });
  });

  it('draws as a translucent layer when its options say so, and so do trails', () => {
    const { root, view } = setup();
    const screen = targets.create(
      root,
      { width: 4, height: 3 },
      {
        hdr: { format: 'rgba16float', sampled: true },
        depth: { format: 'depth24plus' },
      },
    );
    screen.fit();
    const layered = passes.create(root, { color: screen.hdr, depth: screen.depth });
    const bubbles = particles.create(root, {
      camera: view,
      capacity: 4,
      step,
      blend: 'over',
    });
    expect(bubbles.listed.capacity).toBe(4);
    expect(typeof bubbles.listed.draw).toBe('function');
    const wakes = trails.create(root, { capacity: 1, length: 2, blend: 'over' });

    const layer = { color: { blend: pipelines.blend.over } };
    expect(stagesOf(layered, bubbles.drawing).targets).toMatchObject(layer);
    expect(stagesOf(layered, wakes.drawing).targets).toMatchObject(layer);
  });

  it('draws into a description’s passes, its colour added, motion since last frame and the depth tested, not written', () => {
    const { recording, root, view } = setup();
    const into = described(root);
    const created = vi.spyOn(root.device, 'createRenderPipeline');
    const embers = particles.create(root, { camera: view, capacity: 64, step });
    const drawn = into.without(into.outputs.id).add(embers.drawing);

    const encoder = root.createCommandEncoder();
    const compute = encoder.beginComputePass();
    embers.compact(compute, 0);
    compute.end();
    const pass = into.begin(encoder);
    drawn.draw(pass);
    pass.end();
    encoder.submit();

    const [descriptor] = created.mock.calls.map(([call]) => call);
    expect(descriptor!.fragment!.targets).toEqual([
      { format: 'rgba16float', blend: pipelines.blend.add },
      { format: 'rg16float' },
      { format: 'r32uint', writeMask: 0 },
    ]);
    expect(descriptor!.depthStencil).toEqual({
      format: 'depth24plus',
      depthWriteEnabled: false,
      depthCompare: 'less',
    });
    // How far ahead it draws them now, and how far it drew them last frame, in one uniform.
    const drawing = recording.log.shaders.find((code) => code.includes('@vertex'))!;
    expect(drawing.match(/var<uniform> \w+: vec2f/g)).toHaveLength(1);
    expect(drawing).toMatch(/return \w+\.x;/);
    expect(drawing).toMatch(/return \w+\.y;/);
  });

  it('reads the scene depth only when soft, and binds a new group only for a new depth texture', () => {
    const { recording, root, view, sparks } = setup();
    const screen = targets.create(
      root,
      { width: 4, height: 3 },
      {
        hdr: { format: 'rgba16float' },
        depth: { format: 'depth32float', sampled: true },
        other: { format: 'depth32float', sampled: true },
      },
    );
    screen.fit();
    let behind = screen.depth.output;
    const depth = {
      get output() {
        return behind;
      },
    };
    const smoke = particles.create(root, {
      camera: view,
      capacity: 64,
      step,
      blend: 'over',
      soft: { depth },
    });
    const scene = passes.create(root, { color: screen.hdr, depthTest: screen.depth });
    const drawn = [scene.add(sparks.drawing), scene.add(smoke.drawing)];
    const frame = () => {
      smoke.burst({ count: 4, position: [0, 0, 0] });
      const encoder = root.createCommandEncoder();
      const host = frames.manual();
      const batch = host.begin(encoder, 0);
      const compute = encoder.beginComputePass();
      smoke.spawn(compute, batch);
      smoke.step(compute);
      sparks.compact(compute, 0);
      smoke.compact(compute, 0);
      compute.end();
      scene.record(encoder, drawn);
      encoder.submit();
      host.settle(batch, 'submitted');
    };

    frame();
    expect(recording.log.shaders.filter((code) => code.includes('texture_depth_2d'))).toEqual([
      expect.stringContaining('discard;'),
    ]);
    const steady = recording.log.counts();
    frame();
    expect(recording.log.counts()).toEqual(steady);

    behind = screen.other.output;
    frame();
    expect(recording.log.counts()).toEqual({
      ...steady,
      views: steady.views + 1,
      bindGroups: steady.bindGroups + 1,
    });
  });

  it('refuses a soft reach of 0 or less, and a soft depth of several layers', () => {
    const { root, view } = setup();
    const screen = targets.create(
      root,
      { width: 4, height: 3 },
      {
        hdr: { format: 'rgba16float' },
        layered: { format: 'depth32float', sampled: true, layers: 2 },
      },
    );
    screen.fit();
    const depth = screen.layered;
    expect(() =>
      particles.create(root, { camera: view, capacity: 4, step, soft: { depth, reach: -0.5 } }),
    ).toThrow(RangeError);
    const smoke = particles.create(root, { camera: view, capacity: 4, step, soft: { depth } });
    const drawn = passes.create(root, { color: screen.hdr }).add(smoke.drawing);
    const encoder = root.createCommandEncoder();
    const compute = encoder.beginComputePass();
    smoke.compact(compute, 0);
    compute.end();
    expect(() =>
      drawn.draw(encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } })),
    ).toThrow('`soft` reads a depth of one layer, got 2 layers');
  });

  it('orders the live list by `order` in `compact`, allocating nothing once warm', () => {
    const { recording, root, view } = setup();
    const smoke = particles.create(root, {
      camera: view,
      capacity: 256,
      step,
      order: (particle) => {
        'use gpu';
        const eye = cameras.current.$;
        return -std.dot(particle.position - eye.position, cameras.forwardOf(eye));
      },
    });
    const frame = () => {
      const encoder = root.createCommandEncoder();
      const compute = encoder.beginComputePass();
      smoke.compact(compute, 0);
      compute.end();
      encoder.submit();
    };

    frame();
    const steady = recording.log.counts();
    frame();
    expect(recording.log.counts()).toEqual(steady);
  });

  it('draws last frame’s corners a step back along the velocity for each step since that draw', () => {
    const { recording, root, view } = setup();
    const into = described(root);
    // A step and frames whose sums are exact in binary, so a steady frame repeats its numbers.
    const steady = clock.fixedStep({ step: 1 / 4 });
    const embers = particles.create(root, { camera: view, capacity: 64, step: steady.step });
    // Drawn into two descriptions, which draw them alike.
    const drawn = [
      into.without(into.outputs.id).add(embers.drawing),
      canvasOf(root).add(embers.drawing),
    ];
    const made = recording.log.writes.length;
    /** How far ahead it draws them, then how far it drew them last frame, as last written. */
    const aheadAndBefore = () => {
      const buffers = new Set(recording.log.writes.slice(made).map(({ buffer }) => buffer));
      return [...buffers].flatMap((buffer) => [
        ...new Float32Array(recording.bytes(buffer).slice().buffer),
      ]);
    };

    const frame = (dt: number) => {
      const steps = steady.update(dt);
      const encoder = root.createCommandEncoder();
      const compute = encoder.beginComputePass();
      for (let i = 0; i < steps; i++) embers.step(compute);
      embers.compact(compute, steady.ahead);
      compute.end();
      const pass = into.begin(encoder);
      for (const each of drawn) each.draw(pass);
      pass.end();
      encoder.submit();
    };

    frame(1 / 8);
    frame(1 / 4);
    // Drawn half a step ahead, then one step on, half a step ahead again.
    expect(aheadAndBefore()).toEqual([1 / 8, 1 / 8 - 1 / 4]);

    const writes = recording.log.writes.length;
    frame(1 / 4);
    expect(recording.log.writes.length).toBe(writes);
  });

  it('refuses, in its types, an output it can’t feed and a camera that is none', () => {
    const { root, view } = setup();
    const into = described(root);

    const embers = particles.create(root, { camera: view, capacity: 4, step });
    // @ts-expect-error -- particles have no id.
    into.add(embers.drawing);
    into.without(into.outputs.id).add(embers.drawing);
    expectTypeOf(embers.pool).not.toMatchTypeOf<cameras.View>();
  });

  it('runs died on each particle whose life ends in a step, only when given', async () => {
    const { recording, root, view, sparks } = setup();
    const embers = particles.create(root, {
      camera: view,
      capacity: 64,
      step,
      died: tgpu
        .fn((ember: Particle) => {
          'use gpu';
          sparks.emit(ember);
        })
        .pipe(sparks.inject()),
    });
    await embers.initAsync();
    await sparks.initAsync();

    const steps = recording.log.shaders.filter((code) => code.includes('fn stepKernel'));
    const emitting = steps.filter((code) => code.includes('atomicAdd'));
    expect([steps.length, emitting.length]).toEqual([2, 1]);
  });

  it('defines a particle with fields of its own after a particle’s, and refuses one it has', () => {
    const Ember = particles.schema('Ember', { kind: d.u32, heat: d.f32 });
    expect(Object.keys(Ember.propTypes)).toEqual([
      ...Object.keys(Particle.propTypes),
      'kind',
      'heat',
    ]);
    expect(d.sizeOf(Ember)).toBe(64);

    // @ts-expect-error -- every particle has an age.
    expect(() => particles.schema('Old', { age: d.u32 })).toThrow(
      "'age' is a built-in particle field. Choose another name.",
    );
  });

  it('queues the own fields a burst gives after its record, and zero for the rest', () => {
    const { recording, root, view } = setup();
    const Ember = particles.schema('Ember', { kind: d.u32, heat: d.f32 });
    const embers = particles.create(root, { camera: view, capacity: 64, step, particle: Ember });

    embers.burst({ count: 1, position: [0, 0, 0], fields: { kind: 3, heat: 0.5 } });
    embers.burst({ count: 1, position: [0, 0, 0], fields: { heat: 2 } });
    const encoder = root.createCommandEncoder();
    const host = frames.manual();
    const batch = host.begin(encoder, 0);
    const pass = encoder.beginComputePass();
    embers.spawn(pass, batch);
    pass.end();
    encoder.submit();
    host.settle(batch, 'submitted');

    // Two records of 80 bytes and an ember of 64, whose own fields start at its byte 56.
    const written = recording.log.writes.find((write) => write.size === 2 * 144)!;
    const bytes = recording.bytes(written.buffer);
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    const floats = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    expect([words[34], floats[35]]).toEqual([3, 0.5]);
    expect([words[36 + 34], floats[36 + 35]]).toEqual([0, 2]);
  });

  it('types a system by the schema it was given, and every system as a `particles.System`', () => {
    const { root, view, sparks } = setup();
    const Ember = particles.schema('Ember', { heat: d.f32 });
    const embers = particles.create(root, { camera: view, capacity: 4, step, particle: Ember });

    expectTypeOf<ReturnType<typeof embers.particle>['heat']>().toEqualTypeOf<number>();
    expectTypeOf(sparks).toEqualTypeOf<Particles>();
    const systems: particles.System[] = [sparks, embers];
    expect(systems).toHaveLength(2);
    void (() => {
      // @ts-expect-error -- a system of embers needs `particle: Ember` to store embers
      particles.create<typeof Ember>(root, view, { capacity: 4, step });
    });
  });

  it('blends with a state of its own', () => {
    const { root, view } = setup();
    const created = vi.spyOn(root.device, 'createRenderPipeline');
    const lighten: GPUBlendState = {
      color: { srcFactor: 'one-minus-dst', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    };
    const glare = particles.create(root, { camera: view, capacity: 4, step, blend: lighten });
    const screen = targets.create(
      root,
      { width: 4, height: 3 },
      { color: { format: 'rgba16float' } },
    );
    screen.fit();
    const canvas = passes.create(root, { color: screen.color });
    const drawn = canvas.add(glare.drawing);
    const encoder = root.createCommandEncoder();
    const compute = encoder.beginComputePass();
    glare.compact(compute, 0);
    compute.end();
    const pass = canvas.begin(encoder);
    drawn.draw(pass);
    pass.end();
    encoder.submit();

    expect(blendOf(created.mock.calls[0][0])).toEqual(lighten.color);
  });

  it('feeds outputs that read where it is', () => {
    const { root, view, sparks } = setup();
    const depth = passes.output(d.f32, {
      write: (pixel: { world: d.v3f }) => {
        'use gpu';
        return std.length(pixel.world - cameras.current.$.position);
      },
    });
    const screen = targets.create(
      root,
      { width: 4, height: 3 },
      { hdr: { format: 'rgba16float' }, distance: { format: 'r32float' } },
    );
    screen.fit();
    const into = passes
      .create(root, {
        color: screen.hdr,
        outputs: { distance: { target: screen.distance, write: depth } },
      })
      .pipe(view.inject());
    into.add(sparks.drawing);
  });

  it('shades through a lighting piped into shade, within the binding budget', async () => {
    const { log, root } = recordingRoot();
    using counted = census.create(root);
    const view = cameras.orbit(root, {
      size: { width: 4, height: 3 },
      target: [0, 0, 0],
      distance: 5,
    });
    const lighting = await import('../../src/render/lighting.ts');
    const lamps = table.create(root, lighting.PointLight, { capacity: 8 });
    const light = lighting.create(root, { points: { table: lamps }, shadow: { size: 64 } });

    const debris = particles.create(root, {
      camera: view,
      capacity: 64,
      step,
      blend: 'over',
      shade: tgpu.fn(lit).pipe(light.inject()),
    });
    const canvas = canvasOf(root);
    canvas.add(debris.drawing);
    await canvas.initAsync();

    const [drawing] = log.shaders.filter((code) => code.includes('fn lit'));
    expect(drawing).toMatch(/fn reaching\(/); // the point light loop runs per pixel
    expect(counted.overBudget).toEqual([]);
  });
});

it('keeps discarded bursts and retires only the submitted prefix across passes and views', () => {
  const { root, log, bytes } = recordingRoot();
  const host = frames.manual();
  using pool = particles.pool(root, { capacity: 16, step, bursts: 3 });
  const burst = (x: number) => pool.burst({ position: [x, 0, 0], count: 1 });
  const record = (time: number, expected: number[]) => {
    const frame = host.begin(root.createCommandEncoder(), time);
    const pass = frame.encoder.beginComputePass();
    const before = log.writes.length;
    pool.spawn(pass, frame);
    pass.end();
    const write = log.writes[before];
    expect(write.size).toBe(80 * expected.length);
    const floats = new Float32Array(bytes(write.buffer).slice().buffer);
    expect(expected.map((_, i) => floats[i * 20])).toEqual(expected);
    return frame;
  };
  burst(1);
  const a = record(0, [1]);
  burst(2);
  const second = a.encoder.beginComputePass();
  const before = log.writes.length;
  expect(() => pool.spawn(second, a.with({ dt: step }))).toThrow('second');
  expect(log.writes).toHaveLength(before);
  second.end();
  host.settle(a, 'discarded');
  const b = record(1, [1, 2]);
  burst(3);
  b.encoder.submit();
  host.settle(b, 'submitted');
  burst(4);
  const c = record(2, [3, 4]);
  c.encoder.submit();
  host.settle(c, 'submitted');
});

it('borrows a sprite list or draw group and forwards the compiler', async () => {
  const { root, log } = recordingRoot();
  using pool = particles.pool(root, { capacity: 8, step });
  const compile = vi.fn(pipelines.compile);
  await pool.initAsync(compile);
  expect(compile).toHaveBeenCalledOnce();
  expect(log.pipelines).toBe(2);
  using live = lists.create(root, { ...pool.live(), draws: [{ vertexCount: 4 }] });
  const list = live.group(0);
  const camera = cameras.flat(root, { size: { width: 4, height: 3 }, height: 2 });
  const into = canvasOf(root);
  into.add(particles.sprites(pool, { list, camera }));
  into.add(particles.sprites(pool, { draws: list, camera }));
  await into.initAsync();
  // @ts-expect-error -- select just one order.
  expect(() => particles.sprites(pool, { list, draws: list })).toThrow('exactly one');
  // @ts-expect-error -- dense rows do not describe the live order.
  expect(() => particles.sprites(pool, { rows: pool })).toThrow('exactly one');
});

it('keeps the custom particle schema in the pool and its sprite callbacks', () => {
  const { root } = recordingRoot();
  const Ember = particles.schema('Ember', { heat: d.f32 });
  using pool = particles.pool(root, { capacity: 4, step, particle: Ember });
  expectTypeOf(pool.particle).returns.toEqualTypeOf<d.InferGPU<typeof Ember>>();
  using live = lists.create(root, pool.live());
  particles.sprites(pool, {
    list: live.group(0),
    shade: (particle) => {
      'use gpu';
      return particle.color * particle.heat;
    },
  });
});

it('passes particle live slots and numeric spans into both picker and machines', async () => {
  const { root, view, sparks } = setup(64);
  const size = { width: 4, height: 3 };
  const Mode = machines.define('Mode', { states: { idle: {} } });
  const position = (i: number) => {
    'use gpu';
    return d.vec3f(sparks.particle(i).position);
  };
  expectTypeOf(sparks.live()).toEqualTypeOf<table.Live<() => number>>();
  using hits = picker.create(root, { ...sparks.live(), camera: view, size, position });
  using modes = machines.create(root, Mode, { ...sparks.live(), step });
  await pipelines.compile([hits, modes]);
  const slots: table.Live = { ...sparks.live(), span: 0 };
  using empty = machines.create(root, Mode, { ...slots, step });
  using picks = picker.create(root, { ...slots, camera: view, size, position });
  frames
    .create(root, (frame) => {
      const pass = frame.encoder.beginComputePass();
      const dispatch = vi.spyOn(pass, 'dispatchWorkgroups');
      picks.pick(pass, 0, 0);
      empty.step(pass, frame);
      expect(dispatch.mock.calls).toEqual([[0]]);
      pass.end();
    })
    .run(0);
});

it('carries a stream over a full burst queue', () => {
  const { root, recording, sparks } = setup(16, { bursts: 1 });
  const position = [0, 0, 0] as const;
  sparks.stream(120, { position });
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    sparks.spawn(pass, frame);
    sparks.step(pass);
    pass.end();
  });
  loop.run(0);
  expect(sparks.burst({ position, count: 1 })).toBe(true);
  loop.run(1);
  const before = recording.log.writes.length;
  loop.run(2);
  const written = recording.log.writes.slice(before).find((write) => write.size === 80)!;
  const bytes = recording.bytes(written.buffer);
  expect(new Uint32Array(bytes.buffer, bytes.byteOffset, 4)[3]).toBe(4);
});

it('refuses oversized particle dispatches, rings and queues before allocation', () => {
  const { root, log } = recordingRoot({
    limits: { maxComputeWorkgroupsPerDimension: 1, maxStorageBufferBindingSize: 128 },
  });
  expect(() => particles.pool(root, { capacity: 65, step })).toThrow(
    'particles.pool needs 2 workgroups',
  );
  expect(() => particles.pool(root, { capacity: 3, step })).toThrow('particle ring');
  expect(() => particles.pool(root, { capacity: 1, step, bursts: 2 })).toThrow('burst queue');
  expect(log.counts().buffers).toBe(0);
});

import {
  type TgpuRenderCommands,
  common,
  d,
  std,
  tgpu,
  type TgpuRoot,
  type TgpuCommandEncoder,
} from 'typegpu';
import { describe, expect, it, vi } from 'vitest';
import * as bindings from '../src/bindings.ts';
import * as cameras from '../src/cameras.ts';
import * as frames from '../src/frames.ts';
import * as passes from '../src/passes.ts';
import * as pipelines from '../src/pipelines.ts';
import { split } from '../src/profiler.ts';
import * as targets from '../src/targets.ts';
import { offscreenSurface, recordingRoot } from '../src/testing.ts';
import { stagesOf, type Stages } from './stages.ts';

const size = { width: 64, height: 32 };
const Clips = d.struct({ current: d.vec4f, previous: d.vec4f });
const uvOf = (clip: d.v4f) => {
  'use gpu';
  return (clip.xy / clip.w) * d.vec2f(0.5, -0.5);
};
const motion = passes.output(d.vec2f, {
  varyings: Clips,
  previous: true,
  vary: (current: { position: d.v4f }, previous: { position: d.v4f }) => {
    'use gpu';
    return Clips({ current: current.position, previous: previous.position });
  },
  write: (_pixel: unknown, clips) => {
    'use gpu';
    return uvOf(clips.previous) - uvOf(clips.current);
  },
});
const id = passes.output(d.u32, {
  clear: 0xffffffff,
  write: (pixel: { id: number }) => {
    'use gpu';
    return pixel.id;
  },
});
const shaded = passes.output(d.vec4f, {
  write: (pixel: { color: d.v4f }) => {
    'use gpu';
    return d.vec4f(pixel.color);
  },
});

const Vertex = d.struct({ position: d.vec4f, world: d.vec3f, id: d.u32 });
const Surface = d.struct({ world: d.vec3f, id: d.u32, color: d.vec4f });
const at = (vertexIndex: number, instanceIndex: number) => {
  'use gpu';
  const corners = [d.vec3f(-1, -1, 0), d.vec3f(1, -1, 0), d.vec3f(0, 1, 0)];
  const world = corners[vertexIndex] + d.vec3f(d.f32(instanceIndex), 0, 0);
  return Vertex({
    position: cameras.current.$.viewProjection * d.vec4f(world, 1),
    world,
    id: instanceIndex,
  });
};
const pixelOf = (vertex: d.Infer<typeof Vertex>) => {
  'use gpu';
  return Surface({ world: vertex.world, id: vertex.id, color: d.vec4f(1) });
};
const triangle = { Vertex, at, pixelOf, color: shaded };

const Flat = d.struct({ position: d.vec4f });
const flatAt = (vertexIndex: number, _instanceIndex: number) => {
  'use gpu';
  const corners = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];
  return Flat({ position: d.vec4f(corners[vertexIndex], 0.5, 1) });
};
const flatSurface = (_vertex: d.Infer<typeof Flat>) => {
  'use gpu';
  return Surface({ world: d.vec3f(), id: 0, color: d.vec4f(0.5) });
};
const flat = { Vertex: Flat, at: flatAt, pixelOf: flatSurface, color: shaded, draw: () => {} };

/** Writes zero motion, blended as given. */
const quiet = (blend?: GPUBlendState) =>
  passes.output(d.vec4f, {
    ...(blend && { blend }),
    write: () => {
      'use gpu';
      return d.vec4f();
    },
  });
const motionOf = (pass: passes.Description) => stagesOf(pass, flat).targets.motion;

const quarter = () => {
  'use gpu';
  return d.f32(0.25);
};

function scene(root: TgpuRoot) {
  const screen = targets.create(root, size, {
    hdr: targets.HDR,
    depth: targets.DEPTH,
    id: { format: 'r32uint' },
    motion: { format: 'rg16float' },
  });
  screen.fit();
  const pass = passes.create(root, {
    color: screen.hdr,
    depth: screen.depth,
    outputs: {
      motion: { target: screen.motion, write: motion },
      id: { target: screen.id, write: id },
    },
  });
  return { pass, screen };
}

const orbit = (root: TgpuRoot) => cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });

function compiled(root: TgpuRoot, stages: Stages) {
  return tgpu.resolve([root.pipe(orbit(root).inject()).createRenderPipeline(stages)]);
}

/** An encoder that records the render passes begun on it and what they set. */
function watch() {
  const descriptors: GPURenderPassDescriptor[] = [];
  const viewport: number[][] = [];
  const scissor: number[][] = [];
  const groups: unknown[] = [];
  const encoder = {
    beginRenderPass(desc: GPURenderPassDescriptor) {
      descriptors.push(desc);
      return {
        setViewport: (...values: number[]) => viewport.push(values),
        setScissorRect: (...values: number[]) => scissor.push(values),
        setBindGroup: (_: unknown, group: unknown) => groups.push(group),
        end() {},
      };
    },
  } as unknown as TgpuCommandEncoder;
  return { encoder, descriptors, viewport, scissor, groups };
}

describe('pass stages', () => {
  it('builds a drawing’s stages around its vertex and surface, running every output', () => {
    const { root } = recordingRoot();
    const { pass } = scene(root);
    const stages = stagesOf(pass, triangle);
    const wgsl = compiled(root, stages);

    expect(Object.keys(stages.targets)).toEqual(['color', 'motion', 'id']);
    // Integers go between the stages flat: the vertex's id, written out by `id`
    expect(wgsl).toMatch(/@location\(\d+\) @interpolate\(flat\) id: u32/);
    expect(wgsl).toMatch(
      /@location\(0\) color: vec4f,\s*@location\(1\) motion: vec2f,\s*@location\(2\) id: u32/,
    );
    // Motion's `vary` takes last frame's vertex, so `at` compiles twice, once per frame's camera
    expect(wgsl.match(/var<uniform>/g)).toHaveLength(2);
    expect(wgsl.match(/fn at(_\d+)?\(/g)).toHaveLength(2);
  });

  it('clears outputs an opaque drawing leaves out and masks them for blended or masked ones', () => {
    const { root } = recordingRoot();
    const { pass } = scene(root);
    const without = pass.without(pass.outputs.motion, pass.outputs.id);
    const opaque = stagesOf(without, flat);
    expect(opaque.targets).toEqual({
      color: { format: 'rgba16float' },
      motion: { format: 'rg16float' },
      id: { format: 'r32uint' },
    });
    const wgsl = compiled(root, opaque);
    expect(wgsl).not.toContain('motion_0');
    expect(wgsl).toContain('4294967295u');

    const blend = { color: { dstFactor: 'one' }, alpha: { dstFactor: 'one' } } as const;
    const blended = stagesOf(without, { ...flat, blend });
    expect(blended.targets).toEqual({
      color: { format: 'rgba16float', blend },
      motion: { format: 'rg16float', writeMask: 0 },
      id: { format: 'r32uint', writeMask: 0 },
    });
    expect(compiled(root, blended).match(/var<uniform>/g)).toBeNull();

    const masked = stagesOf(pass, { ...flat, writeMask: 0 });
    expect(masked.targets.color).toEqual({ format: 'rgba16float', writeMask: 0 });
    expect(masked.depthStencil).toMatchObject({ depthWriteEnabled: true });

    const still = passes.output(d.vec2f, {
      write: () => {
        'use gpu';
        return d.vec2f(0.125, 0);
      },
    });
    const instead = compiled(root, stagesOf(pass.instead(pass.outputs.motion, still), flat));
    expect(instead).toContain('0.125');
    expect(instead).not.toContain('motion_0');
  });

  it("blends a target as its plan says, or else as the drawing's writer does", () => {
    const { root } = recordingRoot();
    const { screen } = scene(root);
    const { add, over } = pipelines.blend;
    const plan = (blend?: GPUBlendState) =>
      passes.create(root, {
        color: screen.hdr,
        outputs: { motion: { target: screen.motion, write: quiet(over), ...(blend && { blend }) } },
      });
    const format = 'rg16float';

    const own = plan();
    const { motion: ref } = own.outputs;
    expect(own.state.targets.motion).toEqual({ format, blend: over });
    expect(motionOf(own)).toEqual({ format, blend: over });
    expect(motionOf(own.instead(ref, quiet(add)))).toEqual({ format, blend: add });
    expect(motionOf(own.instead(ref, quiet()))).toEqual({ format });
    expect(motionOf(own.without(ref))).toEqual({ format, blend: over, writeMask: 0 });

    const set = plan(add);
    expect(set.state.targets.motion).toEqual({ format, blend: add });
    expect(motionOf(set.instead(set.outputs.motion, quiet()))).toEqual({ format, blend: add });
  });

  it('builds depth alone without a fragment stage, unless a drawing writes its own depth', () => {
    const { root } = recordingRoot();
    const map = targets.create(root, size, { depth: { format: 'depth16unorm', sampled: true } });
    const shadow = passes.create(root, {
      depth: map.depth,
      bias: { constant: 2, slope: 2 },
      enabled: () => false,
    });
    expect([shadow.depthOnly, shadow.enabled]).toEqual([true, false]);
    expect(tgpu.resolve([shadow.pipeline({ Vertex: Flat, at: flatAt })])).not.toContain(
      '@fragment',
    );

    const written = stagesOf(shadow, {
      Vertex: Flat,
      at: flatAt,
      pixelOf: flatSurface,
      depthOf: quarter,
    });
    expect(written.targets).toEqual({});
    expect(written.depthStencil).toEqual({
      format: 'depth16unorm',
      depthWriteEnabled: true,
      depthCompare: 'less',
      depthBias: 2,
      depthBiasSlopeScale: 2,
    });
    const writing = tgpu.resolve([root.createRenderPipeline(written)]);
    expect(writing).toContain('@builtin(frag_depth)');
    // Two steps of a 16-bit depth and twice the slope, as the rasteriser adds them
    expect(writing).toContain('(slope * 2f)) + 3.0517578125e-5f');

    const plain = targets.create(root, size, { hdr: { format: 'rgba16float' } });
    const colorOnly = stagesOf(passes.create(root, { color: plain.hdr }), {
      ...flat,
      depthOf: quarter,
    });
    expect(colorOnly.depthStencil).toBeUndefined();
    expect(compiled(root, colorOnly)).not.toContain('frag_depth');
  });

  it('cuts a shape out before its surface, and into depth alone without the surface', () => {
    const { root } = recordingRoot();
    const lit = tgpu.accessor(d.f32);
    const Sprite = d.struct({ position: d.vec4f, uv: d.vec2f });
    const sprite = {
      Vertex: Sprite,
      at: (vertexIndex: number, _instanceIndex: number) => {
        'use gpu';
        const corner = flatAt(vertexIndex, 0).position;
        return Sprite({ position: corner, uv: corner.xy });
      },
      cutout: (vertex: d.Infer<typeof Sprite>) => {
        'use gpu';
        return std.length(vertex.uv) > 1;
      },
      // Shading reads a fill that only colour descriptions give
      pixelOf: (_vertex: d.Infer<typeof Sprite>) => {
        'use gpu';
        return Surface({ world: d.vec3f(), id: 0, color: d.vec4f(lit.$) });
      },
      color: shaded,
    };

    const map = targets.create(root, size, { depth: { format: 'depth16unorm' } });
    const casting = compiled(root, stagesOf(passes.create(root, { depth: map.depth }), sprite));
    expect(casting).toContain('discard;');
    expect(casting).not.toContain('frag_depth');

    const { pass } = scene(root);
    const stages = stagesOf(pass.without(pass.outputs.motion, pass.outputs.id), sprite);
    const shading = tgpu.resolve([
      root.pipe(orbit(root).inject()).with(lit, 2).createRenderPipeline(stages),
    ]);
    const fragment = shading.slice(shading.indexOf('@fragment'));
    expect(fragment.indexOf('discard;')).toBeGreaterThan(0);
    expect(fragment.indexOf('discard;')).toBeLessThan(fragment.indexOf('pixelOf('));
  });
});

describe('pass drawings', () => {
  it('builds a drawing through what is piped in, sets its pipeline once, and frees it', async () => {
    const { root, log } = recordingRoot();
    const screen = targets.create(root, size, {
      color: { format: 'rgba16float' },
      depth: { format: 'depth24plus' },
    });
    screen.fit();
    // The drawing reads the camera, which only the description fills
    const pass = passes
      .create(root, { color: screen.color, depth: screen.depth })
      .pipe(orbit(root).inject());
    let built = 0;
    let freed = 0;
    const initAsync = async () => {
      built += 1;
    };
    const drawn = pass.add({ ...triangle, draw: (begun) => begun.draw(3, 4), initAsync });
    const compound = pass.add({
      build: () => ({ draw: () => {}, initAsync, destroy: () => void (freed += 1) }),
    });
    const plain = passes.create(root, { color: screen.color, depth: screen.depth });
    plain.add({ ...triangle, draw: () => {} });

    await pass.initAsync();
    expect([built, log.pipelines]).toEqual([2, 1]);
    await expect(plain.initAsync()).rejects.toThrow('camera');

    const begun = pass.begin(root.createCommandEncoder());
    drawn.draw(begun);
    const once = [...log.state];
    drawn.draw(begun);
    drawn.draw(begun);
    begun.end();
    expect(log.events.filter((name) => name === 'draw')).toHaveLength(3);
    expect(once.filter((name) => name === 'set-pipeline')).toHaveLength(1);
    expect(log.state).toEqual(once);

    drawn.destroy();
    compound[Symbol.dispose]();
    await pass.initAsync();
    expect([built, freed]).toEqual([2, 1]);
  });

  it('destroys every drawing added to it and to what it made, also after one throws', () => {
    const { root } = recordingRoot();
    const { pass } = scene(root);
    let freed = 0;
    const compound = (stuck = false): passes.Compound => ({
      build: () => ({
        draw: () => {},
        initAsync: async () => {},
        destroy: () => {
          freed += 1;
          if (stuck) throw new Error('stuck');
        },
      }),
    });
    pass.add(compound(true));
    pass.without(pass.outputs.motion).add(compound());
    pass.add(compound()).destroy();
    expect(freed).toBe(1);
    expect(() => pass.destroy()).toThrow('stuck');
    expect(freed).toBe(3);
    pass.destroy();
    expect(freed).toBe(3);
  });

  it('keeps a scoped compile limit through async drawing setup and late additions', async () => {
    const { root } = recordingRoot();
    const { pass } = scene(root);
    const make = root.device.createRenderPipelineAsync.bind(root.device);
    let [pending, peak, total] = [0, 0, 0];
    root.device.createRenderPipelineAsync = async (desc) => {
      total++;
      peak = Math.max(peak, ++pending);
      await new Promise((resolve) => setTimeout(resolve, 1));
      try {
        return await make(desc);
      } finally {
        pending--;
      }
    };
    const drawing = flat;
    pass.add({
      ...drawing,
      async initAsync(compile = pipelines.compile) {
        await Promise.resolve();
        await compile([pass.pipeline(drawing), pass.pipeline(drawing)]);
        pass.add(drawing);
        pass.add(drawing);
      },
    });
    await pipelines.compile([pass], { maxInFlight: 1 });
    expect([total, peak]).toEqual([5, 1]);
  });
});

/** Records which layer index each render pass binds, from the 4-byte uniform that holds it. */
function layeredScene(count: number) {
  const recording = recordingRoot();
  const { root, bytes } = recording;
  const device = root.device;
  const indexOf = new Map<object, number>();
  const begun: { descriptor: GPURenderPassDescriptor; layers: number[] }[] = [];
  const createBindGroup = device.createBindGroup.bind(device);
  device.createBindGroup = (descriptor) => {
    const group = createBindGroup(descriptor);
    const [entry, ...rest] = [...descriptor.entries];
    const resource = entry?.resource as { buffer?: GPUBuffer } | undefined;
    if (rest.length === 0 && resource?.buffer?.size === 4) {
      indexOf.set(group, new Uint32Array(bytes(resource.buffer).slice().buffer)[0]!);
    }
    return group;
  };
  const createEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (descriptor) => {
    const encoder = createEncoder(descriptor);
    const begin = encoder.beginRenderPass.bind(encoder);
    encoder.beginRenderPass = (passDescriptor) => {
      const pass = begin(passDescriptor);
      const seen = { descriptor: passDescriptor, layers: [] as number[] };
      begun.push(seen);
      const set = pass.setBindGroup.bind(pass) as (...args: unknown[]) => void;
      pass.setBindGroup = ((index: number, group: GPUBindGroup, ...more: unknown[]) => {
        const layer = indexOf.get(group);
        if (layer !== undefined) seen.layers.push(layer);
        set(index, group, ...more);
      }) as never;
      return pass;
    };
    return encoder;
  };

  const screen = targets.create(root, size, {
    depth: { format: 'depth16unorm', layers: count, sampled: true },
  });
  screen.fit();
  const casters = passes
    .create(root, { depth: screen.depth, label: 'casters' })
    .pipe(cameras.layered(root, count).inject());
  return { ...recording, begun, screen, casters };
}

describe('layers', () => {
  const caster = {
    label: 'caster',
    Vertex: Flat,
    at: (vertexIndex: number, _instanceIndex: number) => {
      'use gpu';
      const corners = [d.vec3f(-1, -1, 0), d.vec3f(1, -1, 0), d.vec3f(0, 1, 0)];
      const world = d.vec4f(corners[vertexIndex], 1);
      return Flat({ position: cameras.current.$.viewProjection * world });
    },
    pixelOf: flatSurface,
    draw: (pass: { draw(count: number): void }) => pass.draw(3),
  };

  it('builds pipelines once and records a pass into each layer, binding its index', () => {
    const one = layeredScene(1);
    one.casters.record(one.root.createCommandEncoder(), one.casters.add(caster));
    const three = layeredScene(3);
    const drawn = three.casters.add(caster);
    const encoder = three.root.createCommandEncoder();
    three.casters.record(encoder, drawn);
    expect(three.log.pipelines).toBe(one.log.pipelines);
    const steady = three.log.counts();
    three.casters.record(encoder, drawn);
    expect(three.log.counts()).toEqual(steady);

    expect(three.begun.map((each) => each.layers)).toEqual([[0], [1], [2], [0], [1], [2]]);
    expect(three.begun.map(({ descriptor }) => descriptor.label).slice(0, 3)).toEqual([
      'casters 0',
      'casters 1',
      'casters 2',
    ]);
    expect(three.begun.map(({ descriptor }) => descriptor.depthStencilAttachment?.view)).toEqual([
      ...three.screen.depth.layers,
      ...three.screen.depth.layers,
    ]);
  });

  it('records or begins one layer when given, timing a full record from first to last pass', () => {
    const { root, begun, casters } = layeredScene(3);
    const drawn = casters.add(caster);
    const encoder = root.createCommandEncoder();
    casters.record(encoder, drawn, { layer: 1 });
    const pass = casters.begin(encoder, { layer: 2 });
    drawn.draw(pass);
    pass.end();
    expect(begun.map((each) => each.layers)).toEqual([[1], [2]]);
    expect(() => casters.begin(encoder)).toThrow('begins one layer at a time');
    expect(() => casters.begin(encoder, { layer: 3 })).toThrow(RangeError);

    begun.length = 0;
    const querySet = root.device.createQuerySet({ type: 'timestamp', count: 2 });
    const timestampWrites = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    casters.record(encoder, drawn, { timestampWrites });
    casters.record(encoder, drawn, { timestampWrites, layer: 1 });
    expect(begun.map(({ descriptor }) => descriptor.timestampWrites)).toEqual([
      { querySet, beginningOfPassWriteIndex: 0 },
      undefined,
      { querySet, endOfPassWriteIndex: 1 },
      timestampWrites,
    ]);
  });

  it('prepares every drawing in one compute pass before its passes, and times them together', () => {
    const { root, log, begun, casters } = layeredScene(2);
    const calls: string[] = [];
    const counting = (name: string): passes.Compound => ({
      build: () => ({
        prepare: (pass) => void calls.push(`${name} in ${pass.resourceType}`),
        draw: () => {},
        initAsync: async () => {},
      }),
    });
    const plain = casters.add(caster);
    const [first, second] = [casters.add(counting('first')), casters.add(counting('second'))];
    expect(plain.prepare).toBeUndefined();

    const events = (record: () => void) => {
      const before = log.events.length;
      record();
      return log.events.slice(before).filter((event) => /^(begin|end)-/.test(event));
    };
    const encoder = root.createCommandEncoder();
    const render = ['begin-render', 'end-render', 'begin-render', 'end-render'];
    expect(events(() => casters.record(encoder, plain))).toEqual(render);

    begun.length = 0;
    const querySet = root.device.createQuerySet({ type: 'timestamp', count: 2 });
    const timestampWrites = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    expect(
      events(() => casters.record(encoder, [plain, first, second], { timestampWrites })),
    ).toEqual(['begin-compute', 'end-compute', ...render]);
    expect(calls).toEqual(['first in compute-pass', 'second in compute-pass']);
    expect(begun.map(({ descriptor }) => descriptor.timestampWrites)).toEqual([
      undefined,
      { querySet, endOfPassWriteIndex: 1 },
    ]);
    // A scene that times earlier passes too gives the end alone
    begun.length = 0;
    const { closing } = split(timestampWrites);
    casters.record(encoder, first, { timestampWrites: closing as typeof timestampWrites });
    expect(begun.map(({ descriptor }) => descriptor.timestampWrites)).toEqual([undefined, closing]);
  });

  it('throws as a pipeline builds when its layered camera holds another number of views', () => {
    const { root } = recordingRoot();
    const screen = targets.create(root, size, { depth: { format: 'depth16unorm', layers: 3 } });
    screen.fit();
    const casters = passes
      .create(root, { depth: screen.depth })
      .pipe(cameras.layered(root, 2).inject());
    expect(() => casters.record(root.createCommandEncoder(), casters.add(caster))).toThrow(
      'has 2 views. The pass description draws 3 layers.',
    );
  });
});

describe('pass attachments', () => {
  it('keeps native outputs in attachment order, including on derived views', async () => {
    const { root, log } = recordingRoot();
    const t = targets.create(root, size, {
      hdr: targets.HDR,
      id: { format: 'r32uint' },
      delta: { format: 'rg32sint' },
      depth: targets.DEPTH,
    });
    const pass = passes.create(root, {
      outputs: { id: { target: t.id }, delta: { target: t.delta } },
      color: t.hdr,
      depth: t.depth,
    });
    expect(pass.out).toEqual({ color: d.vec4f, id: d.vec4u, delta: d.vec4i });
    const derived = pass.without(pass.outputs.delta).instead(pass.outputs.id, id);
    expect(derived.out).toBe(pass.out);
    expect(derived.state).toBe(pass.state);
    const fragment = tgpu.fragmentFn({
      in: { uv: d.vec2f },
      out: { ...derived.out, far: d.builtin.fragDepth },
    })(({ uv }, Result) => {
      'use gpu';
      return Result({ color: d.vec4f(uv, 0, 1), id: d.vec4u(7), delta: d.vec4i(-1), far: 0.5 });
    });
    await root
      .pipe(derived.inject())
      .createRenderPipeline({ ...derived.state, vertex: common.fullScreenTriangle, fragment })
      .initAsync();
    expect(log.shaders.join('\n')).toContain('@builtin(frag_depth)');
    t.fit();
    const { encoder, descriptors } = watch();
    pass.begin(encoder).end();
    const views = [...descriptors[0]!.colorAttachments].map((each) => each?.view);
    expect(views).toEqual([t.hdr.view, t.id.view, t.delta.view]);
    const depth = passes.create(root, { depth: t.depth });
    expect(depth).not.toHaveProperty('out');
    expect(depth.state).not.toHaveProperty('targets');
  });

  it('draws onto a surface only inside a frame, reading depth from another set', () => {
    const { root } = recordingRoot();
    const surface = offscreenSurface(root, { ...size, format: 'rgba8unorm' });
    const t = targets.create(root, size, { depth: targets.DEPTH });
    const pass = passes.create(root, { color: surface, depthTest: t.depth, shared: [t.depth] });
    t.fit();
    const { encoder, descriptors } = watch();
    expect(() => pass.begin(encoder)).toThrow('frame');
    const manual = frames.manual();
    const frame = manual.begin(encoder, 0);
    pass.begin(frame).end();
    expect(descriptors[0]!.depthStencilAttachment).toEqual({
      view: t.depth.view,
      depthReadOnly: true,
    });
    // @ts-expect-error -- depthTest targets cannot be cleared
    expect(() => pass.begin(frame, { clear: [t.depth] })).toThrow('depthTest');
    expect(() =>
      pass.pipeline({
        ...passes.fullScreen,
        pixelOf: () => d.vec4f(),
        depthStencil: { depthWriteEnabled: true },
      }),
    ).toThrow('depthTest');
    manual.settle(frame, 'discarded');
    surface.destroy();
  });

  it('matches clear handles by identity and uses reversed camera defaults across sets', () => {
    const { root } = recordingRoot();
    const { screen } = scene(root);
    const other = scene(root).screen;
    const plan = {
      color: screen.hdr,
      depth: other.depth,
      camera: cameras.custom(root, { reversed: true }),
      clearColor: [1, 0, 0, 1],
      outputs: {
        motion: { target: other.motion, clearColor: [0, 1, 0, 1], blend: pipelines.blend.over },
      },
    };
    const pass = passes.create(root, plan);
    expect(pass.state.targets.motion.blend).toBe(pipelines.blend.over);
    expect(pass.depthCompare).toBe('greater');
    expect(() => passes.create(root, { ...plan, reversed: false })).toThrow('camera.reversed');
    const { encoder, descriptors } = watch();
    pass.begin(encoder, { clear: [screen.hdr] }).end();
    expect([...descriptors[0]!.colorAttachments]).toMatchObject([
      { loadOp: 'clear', clearValue: [1, 0, 0, 1] },
      { loadOp: 'load', clearValue: [0, 1, 0, 1] },
    ]);
    expect(descriptors[0]!.depthStencilAttachment).toMatchObject({
      depthLoadOp: 'load',
      depthClearValue: 0,
    });
    expect(() => pass.begin(encoder, { clear: [other.hdr] })).toThrow('writable attachment');
    const override = passes.create(root, { ...plan, depthClear: 0.4, depthCompare: 'always' });
    override.begin(encoder).end();
    expect(override.state.depthStencil?.depthCompare).toBe('always');
    expect(descriptors[1]!.depthStencilAttachment?.depthClearValue).toBe(0.4);
  });

  it('checks the exact shared snapshot even when its group is warm and the attachment swaps', () => {
    const { root } = recordingRoot();
    const t = targets.create(root, size, { a: targets.HDR, b: targets.HDR });
    const wet = targets.pair(t.a, t.b);
    let reads = 0;
    const source = {
      get output() {
        reads++;
        return t.a.output;
      },
    };
    const part = bindings.layout({ source: { texture: d.texture2d(d.f32) } }).bind({ source });
    const pass = passes.create(root, { color: wet.write, shared: bindings.share(root, [part]) });
    const { encoder, descriptors, groups } = watch();
    t.fit();
    pass.begin(encoder).end();
    pass.begin(encoder).end();
    expect(groups).toHaveLength(2);
    expect(groups[1]).toBe(groups[0]);
    wet.swap();
    expect(() => pass.begin(encoder)).toThrow(/shared/);
    expect(() => pass.begin(encoder)).toThrow(/shared/);
    expect([descriptors.length, reads]).toEqual([2, 4]);
  });

  it('crops viewport and scissor to active regions, and checks extents and fit on each begin', () => {
    const { root } = recordingRoot();
    let scale = 0.5;
    const a = targets.create(root, size, { hdr: targets.HDR }, { resolution: 0.5 });
    const source = { ...size };
    const b = targets.create(root, source, { depth: targets.DEPTH }, { resolution: () => scale });
    const pass = passes.create(root, { color: a.hdr, depth: b.depth });
    const { encoder, descriptors, viewport, scissor } = watch();
    a.fit();
    b.fit();
    pass.begin(encoder).end();
    expect([viewport, scissor]).toEqual([[[0, 0, 32, 16, 0, 1]], [[0, 0, 32, 16]]]);
    scale = 1;
    b.fit();
    expect(() => pass.begin(encoder)).toThrow('active regions');
    source.width = 32;
    source.height = 16;
    b.fit();
    expect(() => pass.begin(encoder)).toThrow('match in size');
    expect(descriptors).toHaveLength(1);

    source.width = 64;
    expect(() => passes.create(root, { depth: b.depth }).begin(encoder)).toThrow('Call `fit()`');
  });

  it('rejects feedback through shared, mismatched resolves, layers and depth-test writes', () => {
    const { root } = recordingRoot();
    const t = targets.create(root, size, {
      hdr: targets.HDR,
      depth: targets.DEPTH,
      stencil: { format: 'depth24plus-stencil8', sampled: true },
      cascade: { format: 'depth24plus', layers: 2 },
      ms: { format: 'rgba16float', samples: 4 },
      small: { ...targets.HDR, scale: 0.5 },
      other: { format: 'rgba8unorm' },
    });
    t.fit();
    const { encoder, descriptors, groups } = watch();
    for (const depth of [t.depth, t.stencil]) {
      expect(() => passes.create(root, { depth, shared: [depth] }).begin(encoder)).toThrow(
        /shared/,
      );
    }
    const plan = { color: t.ms, resolve: t.hdr };
    expect(() => passes.create(root, { ...plan, shared: [t.hdr] }).begin(encoder)).toThrow(
      'shared',
    );
    expect(descriptors).toHaveLength(0);
    const resolved = passes.create(root, plan);
    expect(resolved.state.multisample).toEqual({ count: 4 });
    resolved.begin(encoder).end();
    expect([...descriptors[0]!.colorAttachments][0]).toMatchObject({
      resolveTarget: t.hdr.view,
      storeOp: 'discard',
    });
    expect(() => resolved.begin(encoder, { clear: false })).toThrow('transient');
    expect(() => passes.create(root, { color: t.hdr, resolve: t.ms })).toThrow('multisampled');
    expect(() => passes.create(root, { color: t.ms, depth: t.depth })).toThrow('sample count');
    expect(() => passes.create(root, { color: t.ms, resolve: t.small })).toThrow('match in size');
    expect(() => passes.create(root, { color: t.ms, resolve: t.other })).toThrow('same format');
    expect(() => passes.create(root, { color: t.hdr, depth: t.cascade })).toThrow('layers');

    passes.create(root, { depth: t.stencil, stencilClear: 3 }).begin(encoder).end();
    expect(descriptors[1]!.depthStencilAttachment).toMatchObject({
      stencilClearValue: 3,
      stencilLoadOp: 'clear',
      depthClearValue: 1,
    });
    const tested = passes.create(root, { color: t.hdr, depthTest: t.stencil, shared: [t.stencil] });
    tested.begin(encoder).end();
    expect(descriptors[2]!.depthStencilAttachment).toEqual({
      view: t.stencil.view,
      depthReadOnly: true,
      stencilReadOnly: true,
    });
    expect(groups).toHaveLength(1);
    const stencilWrite = { stencilFront: { passOp: 'replace' } } as const;
    expect(() => tested.pipeline({ ...flat, depthStencil: stencilWrite })).toThrow('depthTest');

    const createLayout = vi.spyOn(root.device, 'createBindGroupLayout');
    passes.create(root, { color: t.hdr, shared: [] }).begin(encoder).end();
    expect(createLayout).not.toHaveBeenCalled();
  });

  it('reports bad handles, tokens, writers and formats at the offending property', async () => {
    const { root } = recordingRoot();
    const t = targets.create(root, size, {
      hdr: targets.HDR,
      depth: targets.DEPTH,
      ids: { format: 'r32uint' },
      scratch: { format: 'r32float', storage: true, render: false },
    });
    const idWrite = passes.output(d.u32, {
      write: () => {
        'use gpu';
        return d.u32(1);
      },
    });
    // @ts-expect-error storage-only attachment
    expect(() => passes.create(root, { color: t.scratch })).toThrow('storage-only');
    // @ts-expect-error thunks are not attachment handles
    expect(() => passes.create(root, { color: () => t.hdr })).toThrow('handle');
    // @ts-expect-error depth format in a color slot
    expect(() => passes.create(root, { color: t.depth })).toThrow('color format');
    expect(() =>
      // @ts-expect-error float output into uint target
      passes.create(root, { outputs: { ids: { target: t.ids, write: shaded } } }),
    ).toThrow('writes float values into r32uint');
    expect(() =>
      // @ts-expect-error uint output into float target
      passes.create(root, { outputs: { hdr: { target: t.hdr, write: idWrite } } }),
    ).toThrow('writes uint values into rgba16float');
    // @ts-expect-error invalid plan key
    passes.create(root, { color: t.hdr, colour: t.hdr });
    // @ts-expect-error invalid output option
    passes.create(root, { outputs: { hdr: { target: t.hdr, wirte: shaded } } });

    const plan = { color: t.hdr, outputs: { ids: { target: t.ids } } };
    const pass = passes.create(root, plan);
    const foreign = passes.create(root, plan).outputs.ids;
    expect(() => pass.without(foreign)).toThrow('unknown output');
    expect(() => pass.instead(foreign, id)).toThrow('unknown output');
    expect(() => pass.add(flat)).toThrow(/ids.*write/);
    expect(() => pass.pipeline(flat)).toThrow(/ids.*write/);
    pass.without(pass.outputs.ids).add(flat);
    pass.instead(pass.outputs.ids, id).add(flat);
    await pass.initAsync();

    // Readonly clear tuples and conditional target keys both typecheck cleanly.
    const clear = [0, 0, 0, 1] as const;
    const cond = true as boolean;
    const opt = targets.create(root, size, {
      depth: { format: 'depth32float' },
      ...(cond ? { probe: { format: 'rgba16float', sampled: true } } : {}),
    });
    passes.create(root, { color: opt.probe, depth: opt.depth, clearColor: clear });
  });
});

describe('viewport', () => {
  const Region = d.struct({ position: d.vec4f });
  const Shown = d.struct({ color: d.vec4f });

  it('holds the surface size and its pixel ratio, written only when either changes', () => {
    const recording = recordingRoot();
    const { root } = recording;
    const surface = {
      format: 'bgra8unorm' as const,
      width: 64,
      height: 32,
      pixelRatio: 2,
      view: () => ({}) as GPUTextureView,
    };
    const canvas = passes.create(root, { color: surface });
    // Its vertex reads `passes.viewport`, so its pipeline binds it
    const drawn = canvas.add({
      Vertex: Region,
      at: () => {
        'use gpu';
        const view = passes.viewport.$;
        return Region({ position: d.vec4f(view.size * view.pixelRatio, 0, 1) });
      },
      pixelOf: () => {
        'use gpu';
        return Shown({ color: d.vec4f() });
      },
      color: passes.shaded,
      draw: (pass: TgpuRenderCommands) => pass.draw(3),
    });
    const frame = () =>
      canvas.record({ encoder: root.createCommandEncoder() } as frames.Frame, drawn);
    const last = () => {
      const write = recording.log.writes.findLast(({ buffer }) =>
        buffer.label.includes('viewport'),
      );
      return write && [...new Float32Array(recording.bytes(write.buffer).slice(0, 12).buffer)];
    };

    frame();
    expect(last()).toEqual([64, 32, 2]);
    const writes = recording.log.writes.length;
    frame();
    expect(recording.log.writes.length).toBe(writes);
    surface.width = 128;
    surface.pixelRatio = 1;
    frame();
    expect(last()).toEqual([128, 32, 1]);
  });
});

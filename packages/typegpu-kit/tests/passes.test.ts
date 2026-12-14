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

const shaded = passes.output(d.vec4f, {
  write: (pixel: { color: d.v4f }) => {
    'use gpu';
    return d.vec4f(pixel.color);
  },
});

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
function compiled(root: TgpuRoot, stages: Stages) {
  const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
  const pipeline = root.pipe(view.inject()).createRenderPipeline(stages);
  return tgpu.resolve([pipeline]);
}

describe('passes', () => {
  it('builds a renderer’s stages around its vertex and surface, running every output', () => {
    const { root } = recordingRoot();
    const { pass } = scene(root);
    const stages = stagesOf(pass, { Vertex, at, pixelOf, color: shaded });
    const wgsl = compiled(root, stages);

    expect(Object.keys(stages.targets)).toEqual(['color', 'motion', 'id']);
    expect(stages.targets.id).toEqual({ format: 'r32uint' });
    // Integers go between the stages flat: the vertex's id, written out by `id`.
    expect(wgsl).toMatch(/@location\(\d+\) @interpolate\(flat\) id: u32/);
    expect(wgsl).toContain('motion_0: vec4f');
    expect(wgsl).toContain('motion_1: vec4f');
    expect(wgsl).toMatch(
      /@location\(0\) color: vec4f,\s*@location\(1\) motion: vec2f,\s*@location\(2\) id: u32/,
    );
    // Motion's `vary` takes last frame's vertex, so `at` compiles twice, the second reading last
    // frame's camera.
    expect(wgsl.match(/var<uniform>/g)).toHaveLength(2);
    expect(wgsl.match(/fn at(_\d+)?\(/g)).toHaveLength(2);
  });

  it('writes the clear of outputs an opaque renderer leaves out, as if nothing drew there', () => {
    const { root } = recordingRoot();
    const { pass } = scene(root);
    const stages = stagesOf(pass.without(pass.outputs.motion, pass.outputs.id), {
      Vertex: Flat,
      at: flatAt,
      pixelOf: flatSurface,
      color: shaded,
    });
    const wgsl = compiled(root, stages);

    expect(stages.targets).toEqual({
      color: { format: 'rgba16float' },
      motion: { format: 'rg16float' },
      id: { format: 'r32uint' },
    });
    expect(wgsl).not.toContain('motion_0');
    expect(wgsl).toContain('4294967295u');
  });

  it('writes nothing into the targets of outputs a blended renderer leaves out, carrying nothing for them', () => {
    const { root } = recordingRoot();
    const { pass } = scene(root);
    const stages = stagesOf(pass.without(pass.outputs.motion, pass.outputs.id), {
      Vertex: Flat,
      at: flatAt,
      pixelOf: flatSurface,
      color: shaded,
      blend: { color: { dstFactor: 'one' }, alpha: { dstFactor: 'one' } },
    });
    const wgsl = compiled(root, stages);

    expect(stages.targets).toEqual({
      color: {
        format: 'rgba16float',
        blend: { color: { dstFactor: 'one' }, alpha: { dstFactor: 'one' } },
      },
      motion: { format: 'rg16float', writeMask: 0 },
      id: { format: 'r32uint', writeMask: 0 },
    });
    expect(wgsl).not.toContain('motion_0');
    expect(wgsl.match(/var<uniform>/g)).toBeNull();
  });

  it('writes depth alone under a write mask of 0, still running its colour', () => {
    const { root } = recordingRoot();
    const { pass } = scene(root);
    const stages = stagesOf(pass, {
      Vertex: Flat,
      at: flatAt,
      pixelOf: flatSurface,
      color: shaded,
      writeMask: 0,
    });
    const wgsl = compiled(root, stages);

    expect(stages.targets).toEqual({
      color: { format: 'rgba16float', writeMask: 0 },
      motion: { format: 'rg16float', writeMask: 0 },
      id: { format: 'r32uint', writeMask: 0 },
    });
    expect(wgsl).not.toContain('motion_0');
    expect(stages.depthStencil).toMatchObject({ depthWriteEnabled: true });
  });

  it('writes a renderer’s own output in place of the description’s', () => {
    const { root } = recordingRoot();
    const { pass } = scene(root);
    const still = passes.output(d.vec2f, {
      write: () => {
        'use gpu';
        return d.vec2f(0.125, 0);
      },
    });
    const wgsl = compiled(
      root,
      stagesOf(pass.instead(pass.outputs.motion, still), {
        Vertex: Flat,
        at: flatAt,
        pixelOf: flatSurface,
        color: shaded,
      }),
    );

    expect(wgsl).toContain('0.125');
    expect(wgsl).not.toContain('motion_0');
  });

  it('builds a drawing it adds through what is piped into it, after the drawing’s own', async () => {
    const { root, log } = recordingRoot();
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
    const screen = targets.create(root, size, {
      color: { format: 'rgba16float' },
      depth: { format: 'depth24plus' },
    });
    // The drawing reads the camera, which only the description fills.
    const pass = passes
      .create(root, { color: screen.color, depth: screen.depth })
      .pipe(view.inject());
    screen.fit();
    let built = 0;
    const drawn = pass.add({
      Vertex,
      at,
      pixelOf,
      color: shaded,
      primitive: { cullMode: 'back' },
      draw: (begun) => begun.draw(3, 4),
      initAsync: async () => {
        built += 1;
      },
    });
    const plain = passes.create(root, { color: screen.color, depth: screen.depth });
    plain.add({ Vertex, at, pixelOf, color: shaded, draw: () => {} });

    await pass.initAsync();
    expect(built).toBe(1);
    expect(log.pipelines).toBe(1);
    await expect(plain.initAsync()).rejects.toThrow('camera');

    const encoder = root.createCommandEncoder();
    const begun = pass.begin(encoder);
    drawn.draw(begun);
    begun.end();
    expect(log.events.filter((name) => name === 'draw')).toHaveLength(1);
  });

  it('sets the pipeline and its groups once for draws of one drawing into a pass', () => {
    const { root, log } = recordingRoot();
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
    const screen = targets.create(root, size, { hdr: { format: 'rgba16float' } });
    screen.fit();
    const colored = passes.create(root, { color: screen.hdr }).pipe(view.inject());
    const drawn = colored.add({
      Vertex,
      at,
      pixelOf,
      color: shaded,
      draw: (into) => into.draw(3),
    });

    const begun = colored.begin(root.createCommandEncoder());
    drawn.draw(begun);
    const once = [...log.state];
    drawn.draw(begun);
    drawn.draw(begun);
    begun.end();
    expect(log.events.filter((name) => name === 'draw')).toHaveLength(3);
    expect(once.filter((name) => name === 'set-pipeline')).toHaveLength(1);
    expect(log.state).toEqual(once);
  });

  it('compiles a destroyed drawing no more, and frees what it built', async () => {
    const { root } = recordingRoot();
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
    const screen = targets.create(root, size, { hdr: { format: 'rgba16float' } });
    const pass = passes.create(root, { color: screen.hdr }).pipe(view.inject());
    screen.fit();
    let built = 0;
    let freed = 0;
    const drawn = pass.add({
      Vertex,
      at,
      pixelOf,
      color: shaded,
      draw: (begun) => begun.draw(3),
      initAsync: async () => {
        built += 1;
      },
    });
    const compound = pass.add({
      build: () => ({
        draw: () => {},
        initAsync: async () => {
          built += 1;
        },
        destroy: () => {
          freed += 1;
        },
      }),
    });

    await pass.initAsync();
    expect(built).toBe(2);
    drawn.destroy();
    compound[Symbol.dispose]();
    await pass.initAsync();
    expect(built).toBe(2);
    expect(freed).toBe(1);
  });

  it('destroys every drawing added to it and to what it made, also after one throws', () => {
    const { root } = recordingRoot();
    const screen = targets.create(root, size, {
      color: { format: 'rgba16float' },
      motion: { format: 'rg16float' },
    });
    const pass = passes.create(root, {
      color: screen.color,
      outputs: { motion: { target: screen.motion, write: motion } },
    });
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

  it('builds depth alone without a fragment stage, unless a drawing writes its own depth', () => {
    const { root } = recordingRoot();
    const map = targets.create(root, size, { depth: { format: 'depth16unorm', sampled: true } });
    const shadow = passes.create(root, {
      depth: map.depth,
      bias: { constant: 2, slope: 2 },
      enabled: () => false,
    });
    expect(shadow.depthOnly).toBe(true);
    expect(shadow.enabled).toBe(false);

    const wgsl = tgpu.resolve([shadow.pipeline({ Vertex: Flat, at: flatAt })]);
    expect(wgsl).not.toContain('@fragment');
    expect(stagesOf(shadow, { Vertex: Flat, at: flatAt }).fragment).toBeUndefined();

    const written = stagesOf(shadow, {
      Vertex: Flat,
      at: flatAt,
      pixelOf: flatSurface,
      depthOf: () => {
        'use gpu';
        return d.f32(0.25);
      },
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
    // Two steps of a 16-bit depth and twice the slope, as the rasteriser adds them.
    expect(writing).toContain('dpdx');
    expect(writing).toContain('(slope * 2f)) + 3.0517578125e-5f');
  });

  it('writes no depth of its own into a description without a depth target', () => {
    const { root } = recordingRoot();
    const plain = targets.create(root, size, { hdr: { format: 'rgba16float' } });
    const flat = passes.create(root, { color: plain.hdr });
    const stages = stagesOf(flat, {
      Vertex: Flat,
      at: flatAt,
      pixelOf: flatSurface,
      color: shaded,
      depthOf: () => {
        'use gpu';
        return d.f32(0.25);
      },
    });

    expect(stages.depthStencil).toBeUndefined();
    expect(compiled(root, stages)).not.toContain('frag_depth');
  });

  it('writes a sample mask, but not beside alpha to coverage', () => {
    const { root } = recordingRoot();
    const many = targets.create(root, size, { hdr: { format: 'rgba16float', samples: 4 } });
    const flat = passes.create(root, { color: many.hdr });
    const masked = {
      Vertex: Flat,
      at: flatAt,
      pixelOf: flatSurface,
      color: shaded,
      sampleMask: () => {
        'use gpu';
        return d.u32(0b0101);
      },
    };

    const stages = stagesOf(flat, masked);
    expect(stages.multisample).toEqual({ count: 4 });
    expect(compiled(root, stages)).toContain('@builtin(sample_mask)');
    expect(() => stagesOf(flat, { ...masked, alphaToCoverage: true })).toThrow(
      'takes `sampleMask` or `alphaToCoverage`, not both',
    );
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
    const shadow = passes.create(root, { depth: map.depth });
    const casting = compiled(root, stagesOf(shadow, sprite));
    expect(casting).toContain('discard;');
    expect(casting).not.toContain('frag_depth');

    const { pass } = scene(root);
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
    const pipeline = root
      .pipe(view.inject())
      .with(lit, 2)
      .createRenderPipeline(stagesOf(pass.without(pass.outputs.motion, pass.outputs.id), sprite));
    const shading = tgpu.resolve([pipeline]);
    const fragment = shading.slice(shading.indexOf('@fragment'));
    expect(fragment.indexOf('discard;')).toBeGreaterThan(0);
    expect(fragment.indexOf('discard;')).toBeLessThan(fragment.indexOf('pixelOf('));
  });
});
function watchLayers(recording: ReturnType<typeof recordingRoot>) {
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
      indexOf.set(group, new Uint32Array(bytes(resource.buffer).slice().buffer)[0]);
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
      pass.setBindGroup = ((index: number, group: GPUBindGroup, ...rest: unknown[]) => {
        const layer = indexOf.get(group);
        if (layer !== undefined) seen.layers.push(layer);
        set(index, group, ...rest);
      }) as never;
      return pass;
    };
    return encoder;
  };

  return begun;
}

function layeredScene(count: number) {
  const recording = recordingRoot();
  const { root } = recording;
  const begun = watchLayers(recording);
  const screen = targets.create(root, size, {
    depth: { format: 'depth16unorm', layers: count, sampled: true },
  });
  const views = cameras.layered(root, count);
  screen.fit();
  const casters = passes
    .create(root, { depth: screen.depth, label: 'casters' })
    .pipe(views.inject());
  return { ...recording, begun, screen, views, scene: casters };
}

describe('layers', () => {
  const casterAt = (vertexIndex: number, _instanceIndex: number) => {
    'use gpu';
    const corners = [d.vec3f(-1, -1, 0), d.vec3f(1, -1, 0), d.vec3f(0, 1, 0)];
    return Flat({ position: cameras.current.$.viewProjection * d.vec4f(corners[vertexIndex], 1) });
  };
  const caster = {
    label: 'caster',
    Vertex: Flat,
    at: casterAt,
    pixelOf: flatSurface,
    draw: (pass: { draw(count: number): void }) => pass.draw(3),
  };

  it('builds pipelines once and records a pass into each layer, binding its index', () => {
    const one = layeredScene(1);
    one.scene.record(one.root.createCommandEncoder(), one.scene.add(caster));
    const three = layeredScene(3);
    const drawn = three.scene.add(caster);
    const encoder = three.root.createCommandEncoder();
    three.scene.record(encoder, drawn);
    expect(three.log.pipelines).toBe(one.log.pipelines);

    const steady = three.log.counts();
    three.scene.record(encoder, drawn);
    expect(three.log.counts()).toEqual(steady);

    expect(three.log.events.filter((name) => name === 'begin-render')).toHaveLength(6);
    expect(three.log.events.filter((name) => name === 'draw')).toHaveLength(6);
    expect(three.begun.map((each) => each.layers)).toEqual([[0], [1], [2], [0], [1], [2]]);
    expect(three.begun.map(({ descriptor }) => descriptor.label)).toEqual([
      'casters 0',
      'casters 1',
      'casters 2',
      'casters 0',
      'casters 1',
      'casters 2',
    ]);
    expect(three.begun.map(({ descriptor }) => descriptor.depthStencilAttachment?.view)).toEqual([
      ...three.screen.depth.layers,
      ...three.screen.depth.layers,
    ]);
    expect(three.scene.layers).toBe(3);
  });

  it("gives a compound drawing's draw the layer of each pass", () => {
    const { root, scene: casters } = layeredScene(3);
    const seen: number[] = [];
    const drawn = casters.add({
      build: () => ({
        draw: (_pass, layer) => seen.push(layer),
        initAsync: async () => {},
      }),
    });
    const encoder = root.createCommandEncoder();

    casters.record(encoder, drawn);
    const pass = casters.begin(encoder, { layer: 1 });
    drawn.draw(pass);
    pass.end();
    expect(seen).toEqual([0, 1, 2, 1]);
  });

  it('throws as a pipeline builds when its layered camera holds another number of views', () => {
    const { root } = recordingRoot();
    const screen = targets.create(root, size, { depth: { format: 'depth16unorm', layers: 3 } });
    screen.fit();
    const casters = passes
      .create(root, { depth: screen.depth })
      .pipe(cameras.layered(root, 2).inject());
    const drawn = casters.add(caster);
    expect(() => casters.record(root.createCommandEncoder(), drawn)).toThrow(
      'has 2 views. The pass description draws 3 layers.',
    );
  });

  it('records or begins one layer when given, and begins none without it', () => {
    const { root, begun, scene: casters } = layeredScene(3);
    const drawn = casters.add(caster);
    const encoder = root.createCommandEncoder();

    casters.record(encoder, drawn, { layer: 1 });
    const pass = casters.begin(encoder, { layer: 2 });
    drawn.draw(pass);
    pass.end();
    expect(begun.map((each) => each.layers)).toEqual([[1], [2]]);

    expect(() => casters.begin(encoder)).toThrow('begins one layer at a time');
    expect(() => casters.begin(encoder, { layer: 3 })).toThrow(RangeError);
  });

  it('times a record over every layer from the start of the first pass to the end of the last', () => {
    const { root, begun, scene: casters } = layeredScene(3);
    const drawn = casters.add(caster);
    const encoder = root.createCommandEncoder();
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
});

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
  expect(Object.keys(pass.state.targets)).toEqual(['color', 'id', 'delta']);
  const derived = pass.without(pass.outputs.delta).instead(pass.outputs.id, id);
  expect(derived.out).toBe(pass.out);
  expect(derived.state).toBe(pass.state);
  const native = tgpu.fragmentFn({ out: pass.out })((_, Result) => {
    'use gpu';
    return Result({ color: d.vec4f(1), id: d.vec4u(7), delta: d.vec4i(-1) });
  });
  await root
    .pipe(pass.inject())
    .createRenderPipeline({ ...pass.state, vertex: common.fullScreenTriangle, fragment: native })
    .initAsync();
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
  expect([...descriptors[0].colorAttachments].map((a) => a?.view)).toEqual([
    t.hdr.view,
    t.id.view,
    t.delta.view,
  ]);
  const depth = passes.create(root, { depth: t.depth });
  expect(depth).not.toHaveProperty('out');
  expect(depth.state).not.toHaveProperty('targets');
});

it('builds a single native color output on a surface and shares depth from another set', async () => {
  const { root } = recordingRoot();
  const surface = offscreenSurface(root, { ...size, format: 'rgba8unorm' });
  const t = targets.create(root, size, { depth: targets.DEPTH });
  const pass = passes.create(root, { color: surface, depthTest: t.depth, shared: [t.depth] });
  const fragment = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: pass.out })(({ uv }) => {
    'use gpu';
    return { color: d.vec4f(uv, 0, 1) };
  });
  await root
    .pipe(pass.inject())
    .createRenderPipeline({ ...pass.state, vertex: common.fullScreenTriangle, fragment })
    .initAsync();
  t.fit();
  const { encoder, descriptors } = watch();
  expect(() => pass.begin(encoder)).toThrow('frame');
  const manual = frames.manual();
  const frame = manual.begin(encoder, 0);
  pass.begin(frame).end();
  expect(descriptors[0].depthStencilAttachment).toEqual({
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

it('rejects foreign tokens and requires writers only for generated outputs still present', async () => {
  const { root } = recordingRoot();
  const { screen } = scene(root);
  const plan = { color: screen.hdr, outputs: { id: { target: screen.id } } };
  const pass = passes.create(root, plan);
  const foreign = passes.create(root, plan).outputs.id;
  expect(() => pass.without(foreign)).toThrow('unknown output');
  expect(() => pass.instead(foreign, id)).toThrow('unknown output');
  const drawing = { Vertex: Flat, at: flatAt, pixelOf: flatSurface, color: shaded, draw: () => {} };
  expect(() => pass.add(drawing)).toThrow(/id.*write/);
  expect(() => pass.pipeline(drawing)).toThrow(/id.*write/);
  pass.without(pass.outputs.id).add(drawing);
  pass.instead(pass.outputs.id, id).add(drawing);
  await pass.initAsync();
});

it('matches clear handles by identity and uses reversed camera defaults across sets', () => {
  const { root } = recordingRoot();
  const { screen } = scene(root);
  const other = scene(root).screen;
  const camera = cameras.custom(root, { reversed: true });
  const plan = {
    color: screen.hdr,
    depth: other.depth,
    camera,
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
  expect([...descriptors[0].colorAttachments]).toMatchObject([
    { loadOp: 'clear', clearValue: [1, 0, 0, 1] },
    { loadOp: 'load', clearValue: [0, 1, 0, 1] },
  ]);
  expect(descriptors[0].depthStencilAttachment).toMatchObject({
    depthLoadOp: 'load',
    depthClearValue: 0,
  });
  expect(() => pass.begin(encoder, { clear: [other.hdr] })).toThrow('writable attachment');
  const override = passes.create(root, { ...plan, depthClear: 0.4, depthCompare: 'always' });
  override.begin(encoder).end();
  expect(override.state.depthStencil?.depthCompare).toBe('always');
  expect(descriptors[1].depthStencilAttachment?.depthClearValue).toBe(0.4);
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
  const shared = bindings.share(root, [part]);
  const pass = passes.create(root, { color: wet.write, shared });
  const { encoder, descriptors, groups } = watch();
  t.fit();
  pass.begin(encoder).end();
  pass.begin(encoder).end();
  expect(groups).toHaveLength(2);
  expect(groups[1]).toBe(groups[0]);
  wet.swap();
  expect(() => pass.begin(encoder)).toThrow(/shared/);
  expect(() => pass.begin(encoder)).toThrow(/shared/);
  expect(descriptors).toHaveLength(2);
  expect(reads).toBe(4);
});

it('rejects feedback through writable depth and resolves before opening a pass', () => {
  const { root } = recordingRoot();
  const t = targets.create(root, size, {
    depth: targets.DEPTH,
    ms: { format: 'rgba16float', samples: 4 },
    hdr: targets.HDR,
  });
  const { encoder, descriptors } = watch();
  t.fit();
  expect(() => passes.create(root, { depth: t.depth, shared: [t.depth] }).begin(encoder)).toThrow(
    'shared',
  );
  const plan = { color: t.ms, resolve: t.hdr };
  expect(() => passes.create(root, { ...plan, shared: [t.hdr] }).begin(encoder)).toThrow('shared');
  expect(descriptors).toHaveLength(0);
  const pass = passes.create(root, plan);
  expect(pass.state.multisample).toEqual({ count: 4 });
  pass.begin(encoder).end();
  expect([...descriptors[0].colorAttachments][0]).toMatchObject({
    resolveTarget: t.hdr.view,
    storeOp: 'discard',
  });
  expect(() => pass.begin(encoder, { clear: false })).toThrow('transient');
  expect(() => passes.create(root, { color: t.hdr, resolve: t.ms })).toThrow('multisampled');
  expect(() => passes.create(root, { color: t.ms, depth: t.depth })).toThrow('sample count');
});

it('checks both full and active extents on each begin and crops viewport and scissor together', () => {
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
  expect(viewport).toEqual([[0, 0, 32, 16, 0, 1]]);
  expect(scissor).toEqual([[0, 0, 32, 16]]);
  scale = 1;
  b.fit();
  expect(() => pass.begin(encoder)).toThrow('active regions');
  source.width = 32;
  source.height = 16;
  b.fit();
  expect(() => pass.begin(encoder)).toThrow('match in size');
  expect(descriptors).toHaveLength(1);
});

it('keeps a scoped compile limit through async drawing setup and late additions', async () => {
  const { root } = recordingRoot();
  const { pass } = scene(root);
  const make = root.device.createRenderPipelineAsync.bind(root.device);
  let pending = 0,
    peak = 0,
    total = 0;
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
  const drawing = { Vertex: Flat, at: flatAt, pixelOf: flatSurface, color: shaded, draw: () => {} };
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
  expect(total).toBe(5);
  expect(peak).toBe(1);
});

it('reports bad handles, mismatched output formats and bad keys at the offending property', () => {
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
});

it('throws when a pass draws into targets whose size or resolution changed without fit()', () => {
  const { root } = recordingRoot();
  const source = { width: 64, height: 32 };
  let scale = 1;
  const screen = targets.create(root, source, { hdr: targets.HDR }, { resolution: () => scale });
  screen.fit();
  const pass = passes.create(root, { color: screen.hdr });
  const { encoder } = watch();
  pass.begin(encoder).end();
  source.width = 128;
  expect(() => pass.begin(encoder)).toThrow('Call `fit()`');
  screen.fit();
  pass.begin(encoder).end();
  scale = 0.5;
  expect(() => pass.begin(encoder)).toThrow('Call `fit()`');
  screen.fit();
  pass.begin(encoder).end();
});
it('gives last frame’s vertex to a `vary` made with `tgpu.fn`, which hides its parameters', () => {
  const { root } = recordingRoot();
  const { screen } = scene(root);
  const vary = tgpu.fn((current: { position: d.v4f }, previous: { position: d.v4f }) => {
    'use gpu';
    return Clips({ current: current.position, previous: previous.position });
  });
  expect(vary.length).toBe(0);
  const wrapped = passes.output(d.vec2f, {
    varyings: Clips,
    previous: true,
    vary,
    write: (_pixel: unknown, clips) => {
      'use gpu';
      return uvOf(clips.previous) - uvOf(clips.current);
    },
  });
  const pass = passes.create(root, {
    color: screen.hdr,
    outputs: { motion: { target: screen.motion, write: wrapped } },
  });
  const wgsl = compiled(root, stagesOf(pass, { Vertex, at, pixelOf, color: shaded }));

  expect(wgsl.match(/fn at(_\d+)?\(/g)).toHaveLength(2);
});

it("numbers an output's varying past a vertex field that has its name", () => {
  const { root } = recordingRoot();
  const { pass } = scene(root);
  const Clashing = d.struct({ position: d.vec4f, motion_0: d.vec4f });
  const stages = stagesOf(pass, {
    Vertex: Clashing,
    at: () => {
      'use gpu';
      return Clashing();
    },
    pixelOf: () => {
      'use gpu';
      return Surface();
    },
    color: shaded,
  });

  expect(compiled(root, stages)).toMatch(/motion_0_1/);
});

/** What the last pass wrote into its viewport: width, height and pixels per point. */
const lastOf = (recording: ReturnType<typeof recordingRoot>) => {
  const write = recording.log.writes.findLast(({ buffer }) => buffer.label.includes('viewport'));
  return write && [...new Float32Array(recording.bytes(write.buffer).slice(0, 12).buffer)];
};

describe('viewport', () => {
  const Region = d.struct({ position: d.vec4f });

  const Shown = d.struct({ color: d.vec4f });
  const blank = () => {
    'use gpu';
    return Shown({ color: d.vec4f() });
  };

  /** A drawing whose vertex reads `passes.viewport`, so its pipeline binds it. */
  const sized = {
    Vertex: Region,
    at: () => {
      'use gpu';
      const view = passes.viewport.$;
      return Region({ position: d.vec4f(view.size * view.pixelRatio, 0, 1) });
    },
    draw: (pass: TgpuRenderCommands) => pass.draw(3),
  };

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
    const drawn = canvas.add({ ...sized, pixelOf: blank, color: passes.shaded });
    const frame = () =>
      canvas.record({ encoder: root.createCommandEncoder() } as frames.Frame, drawn);

    frame();
    expect(lastOf(recording)).toEqual([64, 32, 2]);
    const writes = recording.log.writes.length;
    frame();
    expect(recording.log.writes.length).toBe(writes);

    surface.width = 128;
    surface.pixelRatio = 1;
    frame();
    expect(lastOf(recording)).toEqual([128, 32, 1]);
  });
});

it('uses a writer and blend on an output without a primary color', async () => {
  const { root } = recordingRoot();
  const t = targets.create(root, size, { light: targets.HDR });
  const pass = passes.create(root, {
    outputs: { light: { target: t.light, write: shaded, blend: pipelines.blend.over } },
  });
  const drawing = { Vertex: Flat, at: flatAt, pixelOf: flatSurface, draw: () => {} };
  expect(stagesOf(pass, drawing).targets).toEqual({
    light: { format: 'rgba16float', blend: pipelines.blend.over },
  });
  pass.add(drawing);
  await pass.initAsync();
});

it('validates layer counts, depth states, stencil clears and resolve destinations', () => {
  const { root } = recordingRoot();
  const t = targets.create(root, size, {
    a: targets.HDR,
    depth: { format: 'depth24plus-stencil8' },
    cascade: { format: 'depth24plus', layers: 2 },
    ms: { format: 'rgba16float', samples: 4 },
    small: { ...targets.HDR, scale: 0.5 },
    other: { format: 'rgba8unorm' },
  });
  t.fit();
  expect(() => passes.create(root, { color: t.a, depth: t.cascade })).toThrow('layers');
  expect(() => passes.create(root, { color: t.ms, resolve: t.small })).toThrow('match in size');
  expect(() => passes.create(root, { color: t.ms, resolve: t.other })).toThrow('same format');
  const { encoder, descriptors } = watch();
  passes.create(root, { depth: t.depth, stencilClear: 3 }).begin(encoder).end();
  expect(descriptors[0].depthStencilAttachment).toMatchObject({
    stencilClearValue: 3,
    stencilLoadOp: 'clear',
    depthClearValue: 1,
  });
  const tested = passes.create(root, { color: t.a, depthTest: t.depth });
  tested.begin(encoder).end();
  expect(descriptors[1].depthStencilAttachment).toEqual({
    view: t.depth.view,
    depthReadOnly: true,
    stencilReadOnly: true,
  });
  expect(() =>
    tested.pipeline({
      Vertex: Flat,
      at: flatAt,
      pixelOf: flatSurface,
      color: shaded,
      depthStencil: { stencilFront: { passOp: 'replace' } },
    }),
  ).toThrow('depthTest');
});

it('rejects sampled depth-stencil attached as writable depth in shared, and skips empty shared', () => {
  const { root } = recordingRoot();
  const t = targets.create(root, size, {
    color: targets.HDR,
    depth: { format: 'depth24plus-stencil8', sampled: true },
  });
  t.fit();
  const { encoder, groups } = watch();

  expect(() => passes.create(root, { depth: t.depth, shared: [t.depth] }).begin(encoder)).toThrow(
    /writable attachment 'depth' is also in shared/,
  );

  const readOnly = passes.create(root, { color: t.color, depthTest: t.depth, shared: [t.depth] });
  readOnly.begin(encoder).end();
  expect(groups).toHaveLength(1);

  const createLayout = vi.spyOn(root.device, 'createBindGroupLayout');
  const empty = passes.create(root, { color: t.color, shared: [] });
  expect(empty.reversed).toBe(false);
  empty.begin(encoder).end();
  expect(createLayout).not.toHaveBeenCalled();
  expect(groups).toHaveLength(1);
});

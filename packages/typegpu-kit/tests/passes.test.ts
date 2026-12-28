import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { describe, expect, it, onTestFinished, vi } from 'vitest';
import * as bindings from '../src/bindings.ts';
import * as cameras from '../src/cameras.ts';
import * as frames from '../src/frames.ts';
import * as passes from '../src/passes.ts';
import * as pipelines from '../src/pipelines.ts';
import * as targets from '../src/targets.ts';
import { offscreenSurface, recordingRoot } from '../src/testing.ts';

const size = { width: 64, height: 32 };

const Vertex = d.struct({ position: d.vec4f, world: d.vec3f, id: d.u32 });
const triangle = {
  Vertex,
  at: (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corners = [d.vec3f(-1, -1, 0), d.vec3f(1, -1, 0), d.vec3f(0, 1, 0)];
    const world = corners[vertexIndex] + d.vec3f(d.f32(instanceIndex), 0, 0);
    return Vertex({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1),
      world,
      id: instanceIndex,
    });
  },
  pixelOf: (vertex: d.Infer<typeof Vertex>) => {
    'use gpu';
    return d.vec4f(vertex.world, 1);
  },
  draw: (pass: { draw(count: number): void }) => pass.draw(3),
};

const Flat = d.struct({ position: d.vec4f });
const flat = {
  Vertex: Flat,
  at: (vertexIndex: number, _instanceIndex: number) => {
    'use gpu';
    const corners = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];
    return Flat({ position: d.vec4f(corners[vertexIndex], 0.5, 1) });
  },
  pixelOf: () => {
    'use gpu';
    return d.vec4f(0.5);
  },
  only: 'color',
  draw: (pass: { draw(count: number): void }) => pass.draw(3),
} as const;

const id = {
  clearColor: [0xffffffff, 0, 0, 0] as const,
  write: (_color: d.v4f, vertex: { id: number }) => {
    'use gpu';
    return d.vec4u(vertex.id);
  },
};

const orbit = (root: TgpuRoot) => cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });

/** A pass that writes colour, motion and ids, and the pipelines the device built. */
function scene() {
  const recording = recordingRoot();
  const { root } = recording;
  const screen = targets.create(root, size, {
    hdr: targets.HDR,
    depth: targets.DEPTH,
    id: { format: 'r32uint' },
    motion: { format: 'rg16float' },
  });
  const pass = passes.create(root, {
    color: screen.hdr,
    depth: screen.depth,
    motion: screen.motion,
    camera: orbit(root),
    outputs: { id: { target: screen.id, ...id } },
  });
  return { ...recording, pass, screen, built: lastBuilt(root) };
}

/** Returns the descriptor of the last pipeline built, once `pipeline` compiles. */
function lastBuilt(root: TgpuRoot) {
  const made = vi.spyOn(root.device, 'createRenderPipeline');
  return (pipeline: { initSync(): void }) => {
    pipeline.initSync();
    return made.mock.lastCall![0];
  };
}

/** An encoder that keeps what the render passes begun on it set. */
function watch() {
  const descriptors: GPURenderPassDescriptor[] = [];
  const crops: number[][] = [];
  const encoder = {
    beginComputePass(descriptor: GPURenderPassDescriptor) {
      descriptors.push(descriptor);
      return { end() {} };
    },
    beginRenderPass(descriptor: GPURenderPassDescriptor) {
      descriptors.push(descriptor);
      return {
        setViewport: (...values: number[]) => crops.push(values),
        setScissorRect: (...values: number[]) => crops.push(values),
        setBindGroup() {},
        end() {},
      };
    },
  } as unknown as TgpuCommandEncoder;
  return { encoder, descriptors, crops };
}

describe('the pipelines a pass builds', () => {
  it('writes colour, motion and outputs in order, from one `at` run for this frame and the last', () => {
    const { pass } = scene();
    expect(Object.keys(pass.state.targets!)).toEqual(['color', 'motion', 'id']);
    const wgsl = tgpu.resolve([pass.pipeline(triangle)]);
    expect(wgsl).toMatch(/@location\(\d+\) @interpolate\(flat\) id: u32/);
    expect(wgsl).toMatch(
      /@location\(0\) color: vec4f,\s*@location\(1\) motion: vec4f,\s*@location\(2\) id: vec4u/,
    );
    expect(wgsl.match(/var<uniform>/g)).toHaveLength(2);
    expect(wgsl.match(/fn at(_\d+)?\(/g)).toHaveLength(2);
  });

  it('leaves the other outputs of a colour-only drawing cleared, and masks them when it blends', () => {
    const { pass, built } = scene();
    const opaque = pass.pipeline(flat);
    const wgsl = tgpu.resolve([opaque]);
    expect(wgsl).toContain('4294967295');
    expect(wgsl).not.toContain('var<uniform>');

    const { add } = pipelines.blend;
    const blended = built(pass.pipeline({ ...flat, blend: add }));
    expect([...blended.fragment!.targets]).toEqual([
      { format: 'rgba16float', blend: add },
      { format: 'rg16float', writeMask: 0 },
      { format: 'r32uint', writeMask: 0 },
    ]);
    expect(blended.depthStencil?.depthWriteEnabled).toBe(false);
  });

  it('runs a cutout before the colour, and without it into depth alone', () => {
    const { root } = recordingRoot();
    const { depth, color } = targets.create(root, size, {
      depth: { format: 'depth16unorm' },
      color: { format: 'rgba8unorm' },
    });
    const lit = tgpu.accessor(d.f32);
    const sprite = {
      ...flat,
      cutout: (vertex: d.Infer<typeof Flat>) => {
        'use gpu';
        return vertex.position.x > 1;
      },
      // Shading reads a fill the shadow has none of
      pixelOf: () => {
        'use gpu';
        return d.vec4f(lit.$);
      },
    };
    expect(tgpu.resolve([passes.create(root, { depth }).pipeline(flat)])).not.toContain(
      '@fragment',
    );
    const shadow = tgpu.resolve([passes.create(root, { depth }).pipeline(sprite)]);
    expect(shadow).toContain('discard;');

    const pass = passes.create(root, { color }).pipe((cfg) => cfg.with(lit, 2));
    const wgsl = tgpu.resolve([pass.pipeline(sprite)]);
    const fragment = wgsl.slice(wgsl.indexOf('@fragment'));
    expect(fragment.indexOf('discard;')).toBeLessThan(fragment.indexOf('pixelOf('));
  });

  it('biases a depth the drawing writes as the rasteriser biases its own', () => {
    const { root } = recordingRoot();
    const { depth } = targets.create(root, size, { depth: { format: 'depth16unorm' } });
    const shadow = passes.create(root, { depth, bias: { constant: 2, slope: 2 } });
    const own = shadow.pipeline({
      ...flat,
      depthOf: () => {
        'use gpu';
        return d.f32(0.25);
      },
    });
    expect(tgpu.resolve([own])).toContain('raised(own, 3.0517578125e-5f, 2f)');
    expect(lastBuilt(root)(own).depthStencil).toMatchObject({
      depthBias: 2,
      depthBiasSlopeScale: 2,
    });
  });

  it('covers samples by alpha only where there is a colour to read it from', () => {
    const { root } = recordingRoot();
    const { color, depth } = targets.create(root, size, {
      color: { format: 'rgba16float', samples: 4 },
      depth: { format: 'depth24plus', samples: 4 },
    });
    const covered = { ...triangle, alphaToCoverage: true };
    const camera = orbit(root);
    const built = lastBuilt(root);
    const seen = built(passes.create(root, { color, depth, camera }).pipeline(covered));
    expect(seen.multisample).toEqual({ count: 4, alphaToCoverageEnabled: true });
    const cast = built(passes.create(root, { depth, camera }).pipeline(covered));
    expect(cast.multisample).toEqual({ count: 4 });
  });

  it('draws nearer over farther whichever way the camera keeps its depth', () => {
    const { root } = recordingRoot();
    const { depth } = targets.create(root, size, { depth: targets.DEPTH });
    const { encoder, descriptors } = watch();
    for (const [reversed, depthCompare, depthClearValue] of [
      [false, 'less', 1],
      [true, 'greater', 0],
    ] as const) {
      const pass = passes.create(root, { depth, camera: cameras.custom(root, { reversed }) });
      expect(pass.state.depthStencil).toMatchObject({ depthCompare });
      pass.begin(encoder).end();
      expect(descriptors.pop()!.depthStencilAttachment).toMatchObject({ depthClearValue });
    }
  });
});

describe('the drawings of a pass', () => {
  it('builds each once, draws them in the order added or listed, and frees what they made', async () => {
    const { root, pass, log } = scene();
    const calls: string[] = [];
    const named =
      (name: string): passes.Drawing =>
      () => {
        calls.push(`build ${name}`);
        return {
          draw: () => calls.push(name),
          initAsync: async () => {},
          destroy: () => calls.push(`free ${name}`),
        };
      };
    const [a, b, c] = [named('a'), named('b'), named('c')];
    pass.add(a, b);
    pass.add(b);
    const encoder = root.createCommandEncoder();
    pass.record(encoder);
    pass.record(encoder, { drawings: [c, a] });
    expect(calls).toEqual(['build a', 'build b', 'a', 'b', 'build c', 'c', 'a']);
    calls.length = 0;
    pass.remove(b);
    pass.record(encoder);
    pass.destroy();
    pass.destroy();
    expect(calls).toEqual(['free b', 'a', 'free a', 'free c']);
    expect(log.events.filter((event) => event === 'begin-render')).toHaveLength(3);
  });

  it('creates nothing in a steady frame', () => {
    const { root, pass, log } = scene();
    pass.add(passes.drawing(triangle), passes.drawing(flat));
    const frame = () => pass.record(root.createCommandEncoder());
    frame();
    const counts = log.counts();
    frame();
    expect(log.counts()).toEqual(counts);
  });

  it('fills camera, pass and drawing in the order piped, the last one winning', async () => {
    const { root, log } = recordingRoot();
    const { color } = targets.create(root, size, { color: targets.HDR });
    const [a, b, c, e] = [tgpu.slot(0), tgpu.slot(0), tgpu.slot(0), tgpu.slot(0)];
    const pass = passes
      .create(root, {
        color,
        camera: { inject: () => (cfg) => cfg.with(a, 1).with(b, 1).with(c, 1).with(e, 1) },
      })
      .pipe((cfg) => cfg.with(b, 9).with(c, 2).with(e, 2))
      .pipe((cfg) => cfg.with(b, 2));
    const filled = passes
      .drawing({
        ...flat,
        pixelOf: () => {
          'use gpu';
          return d.vec4f(a.$, b.$, c.$, e.$);
        },
      })
      .pipe((cfg) => cfg.with(c, 3).with(e, 9))
      .pipe((cfg) => cfg.with(e, 4));
    pass.add(filled);
    await pass.initAsync();
    expect(log.shaders.join()).toContain('vec4f(1, 2, 3, 4)');
  });

  it('draws what was added through any pipe, each built with the fills of its own', () => {
    const { root, pass } = scene();
    const piped = pass.pipe((cfg) => cfg);
    const calls: string[] = [];
    const item: passes.Drawing = (into) => {
      const from = into === (pass as unknown) ? 'pass' : 'piped';
      return {
        draw: () => calls.push(from),
        initAsync: async () => {},
        destroy: () => calls.push(`free ${from}`),
      };
    };
    piped.add(item);
    pass.add(item);
    pass.record(root.createCommandEncoder());
    piped.record(root.createCommandEncoder());
    expect(calls).toEqual(['piped', 'pass', 'piped', 'pass']);
    calls.length = 0;
    pass.remove(item);
    piped.record(root.createCommandEncoder());
    expect(calls).toEqual(['free piped', 'free pass']);
  });

  it('warns once about a pass piped in each frame, which builds its drawings each time', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    onTestFinished(() => warn.mockRestore());
    const { root, pass } = scene();
    let built = 0;
    const item: passes.Drawing = () => {
      built++;
      return { draw: () => {}, initAsync: async () => {} };
    };
    const encoder = root.createCommandEncoder();
    for (let frame = 0; frame < 500; frame++) pass.record(encoder, { drawings: [item] });
    expect([built, warn.mock.calls.length]).toEqual([1, 0]);
    for (let frame = 0; frame < 500; frame++) {
      pass.pipe((cfg) => cfg).record(encoder, { drawings: [item] });
    }
    expect([built, warn.mock.calls.length]).toEqual([501, 1]);
  });

  it('keeps a scoped compile limit through late additions', async () => {
    const { root, pass } = scene();
    const make = root.device.createRenderPipelineAsync.bind(root.device);
    let [pending, peak, total] = [0, 0, 0];
    root.device.createRenderPipelineAsync = async (descriptor) => {
      total++;
      peak = Math.max(peak, ++pending);
      await new Promise((resolve) => setTimeout(resolve, 1));
      pending--;
      return make(descriptor);
    };
    pass.add((into) => ({
      draw: () => {},
      async initAsync(compile = pipelines.compile) {
        await compile([into.pipeline(flat), into.pipeline(flat)]);
        pass.add(passes.drawing(flat), passes.drawing(flat));
      },
    }));
    await pipelines.compile([pass], { maxInFlight: 1 });
    expect([total, peak]).toEqual([4, 1]);
  });
});

const layered = () => {
  const recording = recordingRoot();
  const { root } = recording;
  const { depth } = targets.create(root, size, { depth: { format: 'depth16unorm', layers: 3 } });
  const shown = [true, true, true];
  const pass = passes.create(root, {
    depth,
    label: 'casters',
    camera: cameras.layered(root, 3),
    active: (layer) => shown[layer]!,
  });
  const drawn: number[] = [];
  const item: passes.Drawing = () => ({
    draw: (_, layer) => drawn.push(layer),
    initAsync: async () => {},
  });
  pass.add(item);
  return { ...recording, pass, depth, shown, drawn, item };
};

describe('a pass into layers', () => {
  it('records a pass into each active layer, and tells drawings which', () => {
    const { pass, depth, shown, drawn } = layered();
    const { encoder, descriptors } = watch();
    pass.record(encoder);
    expect(descriptors.map(({ label }) => label)).toEqual(['casters 0', 'casters 1', 'casters 2']);
    expect(descriptors.map((each) => each.depthStencilAttachment!.view)).toEqual(depth.layers);
    shown[1] = false;
    pass.record(encoder);
    expect(drawn).toEqual([0, 1, 2, 0, 2]);
  });

  it('opens and draws the one layer asked for, and asks which', () => {
    const { pass, depth, drawn, item } = layered();
    const { encoder, descriptors } = watch();
    const begun = pass.begin(encoder, { layer: 2 });
    pass.draw(begun, item, 2);
    begun.end();
    pass.record(encoder, { layer: 1 });
    expect(descriptors.map((each) => each.depthStencilAttachment!.view)).toEqual([
      depth.layers[2],
      depth.layers[1],
    ]);
    expect(drawn).toEqual([2, 1]);
    expect(() => pass.begin(encoder)).toThrow('have 3 layers');
    expect(() => pass.draw(begun, item)).toThrow('have 3 layers');
  });

  it('times from the first pass to the last, and an idle record too', () => {
    const { root, pass, shown, log } = layered();
    const querySet = root.device.createQuerySet({ type: 'timestamp', count: 2 });
    const timestampWrites = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    const { encoder, descriptors } = watch();
    pass.record(encoder, { timestampWrites });
    expect(descriptors.map((descriptor) => descriptor.timestampWrites)).toEqual([
      { querySet, beginningOfPassWriteIndex: 0 },
      undefined,
      { querySet, endOfPassWriteIndex: 1 },
    ]);
    // A scene that times earlier passes too gives the end alone
    descriptors.length = 0;
    const closing = { querySet, endOfPassWriteIndex: 1 } as typeof timestampWrites;
    pass.record(encoder, { layer: 0, timestampWrites: closing });
    expect(descriptors.map((descriptor) => descriptor.timestampWrites)).toEqual([closing]);

    shown.fill(false);
    log.events.length = 0;
    pass.record(root.createCommandEncoder(), { timestampWrites });
    expect(log.events).toEqual(['begin-compute', 'end-compute']);
  });

  it('prepares what needs it in one timed compute pass, for the layers it draws', () => {
    const { root, pass, shown } = layered();
    const prepared: string[] = [];
    const needy =
      (name: string): passes.Drawing =>
      (into) => ({
        prepare: () => prepared.push(`${name} ${[0, 1, 2].filter((at) => into.active(at))}`),
        draw: () => {},
        initAsync: async () => {},
      });
    const [first, second] = [needy('first'), needy('second')];
    pass.add(first, second);

    const { encoder, descriptors } = watch();
    const querySet = root.device.createQuerySet({ type: 'timestamp', count: 2 });
    const timestampWrites = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    shown[1] = false;
    pass.record(encoder, { timestampWrites });
    expect(descriptors.map(({ label, timestampWrites: writes }) => [label, writes])).toEqual([
      ['prepare', { querySet, beginningOfPassWriteIndex: 0 }],
      ['casters 0', undefined],
      ['casters 2', { querySet, endOfPassWriteIndex: 1 }],
    ]);
    expect(prepared.splice(0)).toEqual(['first 0,2', 'second 0,2']);

    pass.record(encoder, { layer: 2, drawings: [second] });
    pass.prepare(root.createCommandEncoder().beginComputePass(), first, 0);
    expect(prepared).toEqual(['second 2', 'first 0']);
  });

  it('binds its shared parts for the kernels that prepare its drawings', () => {
    const { root } = recordingRoot();
    const { hdr } = targets.create(root, size, { hdr: targets.HDR });
    const tide = bindings
      .layout({ height: { uniform: d.f32 } })
      .bind({ height: root.createUniform(d.f32) });
    const out = root.createMutable(d.f32);
    const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      out.$ = tide.$.height;
    });
    const pass = passes.create(root, { color: hdr, shared: [tide] });
    pass.add((into) => {
      const kernel = root.pipe(into.inject()).createComputePipeline({ compute });
      return {
        prepare: (kernels) => kernel.with(kernels).dispatchWorkgroups(1),
        draw: () => {},
        initAsync: async () => {},
      };
    });
    expect(() => pass.record(root.createCommandEncoder())).not.toThrow();
  });
});

describe('the attachments of a pass', () => {
  it('clears each target with its own colour of the moment, or keeps what they hold', () => {
    const { root } = recordingRoot();
    const horizon: [number, number, number, number] = [0, 0, 0, 1];
    const { hdr, mask } = targets.create(root, size, { hdr: targets.HDR, mask: targets.HDR });
    const pass = passes.create(root, {
      color: hdr,
      clearColor: horizon,
      outputs: { mask: { target: mask, clearColor: [0, 1, 0, 1] } },
    });
    const { encoder, descriptors } = watch();
    horizon[0] = 1;
    pass.begin(encoder).end();
    pass.begin(encoder, { clear: false }).end();
    expect(descriptors.map((each) => [...each.colorAttachments])).toMatchObject([
      [
        { view: hdr.view, loadOp: 'clear', clearValue: [1, 0, 0, 1] },
        { view: mask.view, loadOp: 'clear', clearValue: [0, 1, 0, 1] },
      ],
      [{ loadOp: 'load' }, { loadOp: 'load' }],
    ]);
  });

  it('resolves a multisampled target into a surface and stores neither samples nor depth', () => {
    const { root } = recordingRoot();
    const surface = offscreenSurface(root, { ...size, format: 'rgba8unorm' });
    const { color, depth } = targets.create(root, size, {
      color: { format: 'rgba8unorm', samples: 4 },
      depth: { format: 'depth24plus', samples: 4 },
    });
    const pass = passes.create(root, { color, resolve: surface, depth });
    expect(pass.state.multisample).toEqual({ count: 4 });
    const { encoder, descriptors } = watch();
    const manual = frames.manual();
    const frame = manual.begin(encoder, 0);
    pass.begin(frame).end();
    expect([...descriptors[0]!.colorAttachments]).toMatchObject([
      { view: color.view, resolveTarget: surface.view(frame), storeOp: 'discard' },
    ]);
    expect(descriptors[0]!.depthStencilAttachment).toMatchObject({ depthStoreOp: 'discard' });
    manual.settle(frame, 'discarded');
    surface.destroy();
  });

  it('stores what the frame still needs, and no target it says nothing reads later', () => {
    const { root } = recordingRoot();
    const { hdr, msaa, mask, depth } = targets.create(root, size, {
      hdr: targets.HDR,
      msaa: { format: 'rgba16float', samples: 4, transient: false },
      mask: { format: 'r8unorm', samples: 4, transient: false },
      depth: { format: 'depth24plus-stencil8', samples: 4, transient: false },
    });
    const pass = passes.create(root, {
      color: msaa,
      resolve: hdr,
      depth,
      outputs: { mask: { target: mask } },
    });
    const { encoder, descriptors } = watch();
    pass.record(encoder);
    pass.record(encoder, { clear: false, discard: ['color', 'depth'] });
    const [kept, last] = descriptors as [GPURenderPassDescriptor, GPURenderPassDescriptor];
    expect([...kept.colorAttachments]).toMatchObject([{ storeOp: 'store' }, { storeOp: 'store' }]);
    expect(kept.depthStencilAttachment).toMatchObject({ depthStoreOp: 'store' });
    expect([...last.colorAttachments]).toMatchObject([
      { storeOp: 'discard', resolveTarget: hdr.view },
      { storeOp: 'store' },
    ]);
    expect(last.depthStencilAttachment).toMatchObject({
      depthLoadOp: 'load',
      depthStoreOp: 'discard',
      stencilStoreOp: 'discard',
    });
    // @ts-expect-error a pass discards only targets of its own
    pass.begin(encoder, { discard: ['motions'] }).end();
  });

  it('throws rather than load a transient target, whose contents its last pass discarded', () => {
    const { root } = recordingRoot();
    const { msaa, depth, hdr } = targets.create(root, size, {
      msaa: { format: 'rgba16float', samples: 4, transient: false },
      depth: { format: 'depth24plus', samples: 4 },
      hdr: targets.HDR,
    });
    const encoder = root.createCommandEncoder();
    const over = passes.create(root, { color: msaa, resolve: hdr, depth });
    expect(() => over.record(encoder, { clear: false })).toThrow('transient: false');
    const tested = passes.create(root, { color: msaa, resolve: hdr, depth, depthReadOnly: true });
    expect(() => tested.record(encoder)).toThrow('transient: false');
  });

  it('names what does not fit together, which WebGPU would leave out or report late', () => {
    const { root } = recordingRoot();
    const { color, msaa, depth, map } = targets.create(root, size, {
      color: targets.HDR,
      msaa: { format: 'rgba16float', samples: 4 },
      depth: targets.DEPTH,
      map: { format: 'depth16unorm', layers: 3 },
    });
    expect(() => passes.create(root, { color: msaa, depth })).toThrow('`depth` has samples 1');
    expect(() => passes.create(root, { color, depth: map })).toThrow(
      '`depth` has samples 1 and layers 3',
    );
    const camera = cameras.layered(root, 2);
    expect(() => passes.create(root, { depth: map, camera })).toThrow('camera has 2 views');
  });

  it('tests a depth it only reads, sampled in the same pass', () => {
    const { root } = recordingRoot();
    const { color, depth } = targets.create(root, size, {
      color: targets.HDR,
      depth: { format: 'depth24plus-stencil8', sampled: true },
    });
    const pass = passes.create(root, { color, depth, depthReadOnly: true, shared: [depth] });
    const { encoder, descriptors } = watch();
    pass.begin(encoder, { discard: ['depth'] }).end();
    expect(descriptors[0]!.depthStencilAttachment).toEqual({
      view: depth.view,
      depthReadOnly: true,
      stencilReadOnly: true,
    });
    expect(pass.state.depthStencil).toMatchObject({ depthWriteEnabled: false });
  });

  it('crops to the region drawn of targets kept larger', () => {
    const { root } = recordingRoot();
    let resolution = 1;
    const screen = targets.create(
      root,
      size,
      { hdr: targets.HDR, depth: targets.DEPTH },
      { resolution: () => resolution },
    );
    const pass = passes.create(root, { color: screen.hdr, depth: screen.depth });
    const { encoder, crops } = watch();
    pass.begin(encoder).end();
    expect(crops).toEqual([]);
    resolution = 0.5;
    pass.begin(encoder).end();
    expect(crops).toEqual([
      [0, 0, 32, 16, 0, 1],
      [0, 0, 32, 16],
    ]);
  });

  it('holds the region drawn in `viewport`, written only when it changes', () => {
    const { root, log, bytes } = recordingRoot();
    const surface = {
      format: 'bgra8unorm' as const,
      width: 64,
      height: 32,
      pixelRatio: 2,
      view: () => ({}) as GPUTextureView,
    };
    const canvas = passes.create(root, { color: surface });
    canvas.add(
      passes.drawing({
        ...flat,
        at: () => {
          'use gpu';
          return Flat({ position: d.vec4f(std.ceil(passes.viewport.$.size), 0, 1) });
        },
      }),
    );
    const written = () => {
      const from = log.writes.length;
      canvas.record({ encoder: root.createCommandEncoder() } as frames.Frame);
      return log.writes
        .slice(from)
        .map(({ buffer }) => [...new Float32Array(bytes(buffer).slice(0, 12).buffer)]);
    };
    canvas.record({ encoder: root.createCommandEncoder() } as frames.Frame);
    expect(written()).toEqual([]);
    surface.width = 128;
    surface.pixelRatio = 1;
    expect(written()).toEqual([[128, 32, 1]]);
  });
});

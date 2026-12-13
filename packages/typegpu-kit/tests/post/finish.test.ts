import * as targets from '../../src/targets.ts';
import * as bindings from '../../src/bindings.ts';
import * as bloom from '../../src/post/bloom.ts';
import * as post from '../../src/post/post.ts';
import * as finish from '../../src/post/finish.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { common, d, std, tgpu } from 'typegpu';
import { describe, expect, it, vi } from 'vitest';
import { aces, agx, luminance, neutral, reinhard } from '../../src/post/tone.ts';

function setup(size = { width: 64, height: 32 }) {
  const recording = recordingRoot();
  const { root } = recording;
  const screen = targets.create(root, size, { hdr: { format: 'rgba16float', sampled: true } });
  screen.fit();
  const source = screen.hdr;

  return { recording, root, size, screen, source };
}

const passes = (events: string[]) => events.filter((event) => event === 'begin-render').length;

/** The view and timer writes of each render pass `root` begins, as they were when it began. */
function watchPasses(root: ReturnType<typeof recordingRoot>['root']) {
  const device = root.device;
  const begun: { view: unknown; timestampWrites: unknown }[] = [];
  const createEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (descriptor) => {
    const encoder = createEncoder(descriptor);
    const begin = encoder.beginRenderPass.bind(encoder);
    encoder.beginRenderPass = (pass) => {
      const [color] = [...pass.colorAttachments];
      begun.push({ view: color?.view, timestampWrites: pass.timestampWrites });
      return begin(pass);
    };
    return encoder;
  };
  return begun;
}

/** A grade that reads the picture beside its pixel, and the glow. */
const shifted = (_color: d.v3f, uv: d.v2f) => {
  'use gpu';
  return finish.picture(uv + 0.01) + finish.glow(uv);
};

describe('bloom', () => {
  it('downsamples through every level and adds them back up, in one encoder', async () => {
    const { recording, root, source } = setup();
    const glow = bloom.create(root, { source, levels: 4 });
    await glow.initAsync();
    expect(recording.log.pipelines).toBe(3);

    const encoder = root.createCommandEncoder();
    glow.record(encoder);
    encoder.submit();

    // Four levels down, three back up.
    expect(passes(recording.log.events)).toBe(7);
    expect(recording.log.submissions).toBe(1);
  });

  it('stops at the smallest level the source allows', () => {
    const { recording, root, source } = setup({ width: 16, height: 9 });
    const glow = bloom.create(root, { source, levels: 8 });

    const encoder = root.createCommandEncoder();
    glow.record(encoder);
    encoder.submit();

    // Half of 16×9 is 8×5, which has 4 levels.
    expect(passes(recording.log.events)).toBe(7);
  });

  it('follows a source that is rebuilt at a new size', () => {
    const { root, size, screen, source } = setup();
    const glow = bloom.create(root, { source });
    const before = glow.output;

    expect(glow.output).toBe(before);

    size.width = 128;
    screen.fit();
    expect(glow.output).not.toBe(before);
  });
});

describe('finish', () => {
  it('compiles one pipeline, choosing the tone curve and the filter when it is created', async () => {
    const { recording, root, source } = setup();
    const posts = [
      finish.create(root, { format: 'bgra8unorm', source, tone: aces, filter: 'sharp' }),
      finish.create(root, { format: 'bgra8unorm', source, tone: null }),
    ];
    await Promise.all(posts.map((final) => final.initAsync()));

    const [sharp, linear] = recording.log.shaders.filter((code) => code.includes('@fragment'));
    expect(recording.log.pipelines).toBe(2);
    expect(sharp).toContain('fwidth');
    expect(linear).not.toContain('fwidth');
  });

  it('starts its settings and its bloom’s at the settings options, over the defaults', () => {
    const { recording, root, source } = setup();
    const glow = bloom.create(root, { source, settings: { knee: 0.25 } });
    const final = finish.create(root, {
      format: 'bgra8unorm',
      source,
      settings: { dither: 0 },
      glow,
    });

    const floats = (buffer: GPUBuffer) => [
      ...new Float32Array(recording.bytes(buffer).slice().buffer),
    ];
    expect(floats(root.unwrap(final.settings.buffer))).toEqual([
      ...Float32Array.of(1, 0.35, 0, 0.12),
    ]);
    expect(floats(root.unwrap(glow.settings.buffer))).toEqual([1, 0.25, 1]);
  });

  it('patches one look into its settings and its bloom’s, each taking its own fields', () => {
    const { recording, root, source } = setup();
    const glow = bloom.create(root, { source });
    const final = finish.create(root, {
      format: 'bgra8unorm',
      source,
      settings: { vignette: 0.5 },
      glow,
    });

    const look = { exposure: 2, spread: 1.5 };
    final.settings.patch(look);
    glow.settings.patch(look);

    const floats = (buffer: GPUBuffer) => [
      ...new Float32Array(recording.bytes(buffer).slice().buffer),
    ];
    expect(floats(root.unwrap(final.settings.buffer))).toEqual([
      ...Float32Array.of(2, 0.5, 1, 0.12),
    ]);
    expect(floats(root.unwrap(glow.settings.buffer))).toEqual([1, 0.5, 1.5]);
  });

  it('takes only sources it can sample as floats', () => {
    const { root, size, source } = setup();
    const odd = targets.create(root, size, {
      ids: { format: 'r32uint', sampled: true },
      depth: { format: 'depth24plus', sampled: true },
      msaa: { format: 'rgba16float', samples: 4, sampled: true },
    });
    odd.fit();

    bloom.create(root, { source });
    // @ts-expect-error -- an integer texture samples as integers.
    finish.create(root, { format: 'bgra8unorm', source: odd.ids });
    // @ts-expect-error -- a depth texture samples as depth.
    finish.create(root, { format: 'bgra8unorm', source: odd.depth });
    // @ts-expect-error -- a multisampled texture can't be sampled with a sampler.
    finish.create(root, { format: 'bgra8unorm', source: odd.msaa });
  });

  it('takes a picture beside a glow, which may bloom another', () => {
    const { root, size, source } = setup();
    const emission = targets.create(root, size, {
      glowing: { format: 'rgba16float', sampled: true },
    });
    emission.fit();
    const glow = bloom.create(root, { source: emission.glowing });

    finish.create(root, { format: 'bgra8unorm', source, glow });
  });

  it('grades through a lookup table its grade carries in a fill', async () => {
    const { recording, root, source } = setup();
    const lut = root
      .createTexture({ size: [16, 16, 16], format: 'rgba8unorm', dimension: '3d' })
      .$usage('sampled');
    const view = lut.createView(d.texture3d(d.f32));
    const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const table = tgpu.accessor(d.texture3d(d.f32));

    const looked = (color: d.v3f, _uv: d.v2f) => {
      'use gpu';
      return std.textureSampleLevel(table.$, linear.$, std.saturate(color), 0).xyz;
    };
    const grade = tgpu.fn(looked).pipe((cfg) => cfg.with(table, () => view.$));
    await finish.create(root, { format: 'bgra8unorm', source, grade }).initAsync();

    const [fragment] = recording.log.shaders.filter((code) => code.includes('@fragment'));
    expect(fragment).toContain('texture_3d<f32>');
  });

  it('shows another target through its grade, which follows the target through a shared part', () => {
    const recording = recordingRoot();
    const { root } = recording;
    const size = { width: 64, height: 32 };
    const screen = targets.create(root, size, {
      hdr: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth24plus', sampled: true },
    });
    screen.fit();
    const shown = bindings.layout({ depth: { texture: d.textureDepth2d() } });
    const part = shown.bind({ depth: screen.depth });
    const shared = bindings.share(root, [part]);

    const depthOf = (_color: d.v3f, uv: d.v2f) => {
      'use gpu';
      const texel = d.vec2i(uv * d.vec2f(std.textureDimensions(part.$.depth)));
      return d.vec3f(1 - std.textureLoad(part.$.depth, texel, 0));
    };
    const final = finish.create(root, {
      format: 'bgra8unorm',
      source: screen.hdr,
      shared,
      grade: depthOf,
    });

    const frame = () => {
      screen.fit();
      const encoder = root.createCommandEncoder();
      const pass = encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });

      final.draw(pass);
      pass.end();
      encoder.submit();
    };

    frame();
    const pipelines = recording.log.pipelines;
    const [fragment] = recording.log.shaders.filter((code) => code.includes('@fragment'));
    expect(fragment).toContain('texture_depth_2d');

    size.height = 64;
    frame();
    expect(recording.log.pipelines).toBe(pipelines);
    expect(part.resources.depth).toBe(screen.depth);
  });

  it('lets only its grade read the picture elsewhere', async () => {
    const { recording, root, source } = setup();
    await finish.create(root, { format: 'bgra8unorm', source, grade: shifted }).initAsync();
    expect(recording.log.pipelines).toBe(1);

    const stray = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
      'use gpu';
      return d.vec4f(finish.picture(uv), 1);
    });
    const outside = root.createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: stray,
      targets: { format: 'bgra8unorm' },
    });
    await expect(async () => outside.initAsync()).rejects.toThrow(
      'only from the `grade` callback of `finish.create`',
    );
  });

  it('takes a tone curve, not its name', () => {
    const { root, source } = setup();

    // @ts-expect-error -- `tone` is the curve itself.
    finish.create(root, { format: 'bgra8unorm', source, tone: 'neutral' });
  });

  it('binds a new bind group only when the source or the glow changes', () => {
    const { root, size, screen, source } = setup();
    const glow = bloom.create(root, { source });
    const final = finish.create(root, { format: 'bgra8unorm', source, glow });
    const bind = vi.spyOn(root, 'createBindGroup');

    const frame = () => {
      const encoder = root.createCommandEncoder();
      glow.record(encoder);
      const pass = encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      final.draw(pass);
      pass.end();
      encoder.submit();
    };

    frame();
    const initial = bind.mock.calls.length;
    expect(initial).toBeGreaterThanOrEqual(2);

    frame();
    expect(bind).toHaveBeenCalledTimes(initial);

    // The source, every level of the chain, and the glow.
    size.height = 64;
    screen.fit();
    frame();
    expect(bind.mock.calls.length).toBeGreaterThan(initial + 2);
    const rebound = bind.mock.calls.length;

    frame();
    expect(bind).toHaveBeenCalledTimes(rebound);
  });

  it('binds each of three sources taking turns once', () => {
    const { recording, root, size } = setup();
    const shown = targets.create(root, size, {
      a: { format: 'rgba16float', sampled: true },
      b: { format: 'rgba16float', sampled: true },
      c: { format: 'rgba16float', sampled: true },
      out: { format: 'bgra8unorm' },
    });
    shown.fit();
    const turns = [shown.a.output, shown.b.output, shown.c.output];
    let turn = 0;
    const final = finish.create(root, {
      format: 'bgra8unorm',
      source: {
        get output() {
          return turns[turn % 3];
        },
      },
    });
    const frame = () => {
      const encoder = root['~unstable'].createCommandEncoder();
      final.record(encoder, shown.out.view);
      encoder.submit();
      turn++;
    };

    for (const _ of turns) frame();
    const counts = recording.log.counts();
    for (let i = 0; i < 6; i++) frame();
    expect(recording.log.counts()).toEqual(counts);
  });

  it('records into a pass of its own on the view it is given, timed when asked', () => {
    const { recording, root, size, source } = setup();
    const begun = watchPasses(root);
    const shown = targets.create(root, size, {
      first: { format: 'bgra8unorm' },
      second: { format: 'bgra8unorm' },
    });
    shown.fit();
    const final = finish.create(root, { format: 'bgra8unorm', source });
    const querySet = root.device.createQuerySet({ type: 'timestamp', count: 2 });
    const timestampWrites = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };

    const encoder = root.createCommandEncoder();
    final.record(encoder, shown.first.view);
    final.record(encoder, shown.second.view, { timestampWrites });
    encoder.submit();

    const pass = ['begin-render', 'draw', 'end-render'];
    expect(recording.log.events).toEqual([...pass, ...pass, 'submit']);
    expect(begun).toEqual([
      { view: shown.first.view, timestampWrites: undefined },
      { view: shown.second.view, timestampWrites },
    ]);
  });

  it('makes no pipeline in a steady frame, each pipeline holding its groups', () => {
    const { root, screen, source } = setup();
    const glow = bloom.create(root, { source, levels: 4 });
    const final = finish.create(root, { format: 'bgra8unorm', source, glow });

    const frame = () => {
      const encoder = root.createCommandEncoder();
      glow.record(encoder);
      const pass = encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      final.draw(pass);
      pass.end();
      encoder.submit();
    };
    frame();

    // Every render pipeline's `with`, which makes a new pipeline whatever it binds.
    const probe = root.createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: tgpu.fragmentFn({ out: d.vec4f })(() => {
        'use gpu';
        return d.vec4f();
      }),
      targets: { format: 'bgra8unorm' },
    });
    const bind = vi.spyOn(Object.getPrototypeOf(probe), 'with');

    frame();
    expect(bind).not.toHaveBeenCalled();
    bind.mockRestore();
  });
});

describe('fxaa', () => {
  it('compiles one pipeline and draws one triangle into the caller’s pass', async () => {
    const { recording, root, size } = setup();
    const screen = targets.create(root, size, { ldr: { format: 'rgba8unorm', sampled: true } });
    screen.fit();
    const smooth = post.fxaa(root, { format: 'bgra8unorm', source: screen.ldr });
    await smooth.initAsync();
    expect(recording.log.pipelines).toBe(1);

    const encoder = root.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: { view: screen.ldr.view } });
    smooth.draw(pass);
    pass.end();
    encoder.submit();

    expect(recording.log.events).toEqual(['begin-render', 'draw', 'end-render', 'submit']);
  });

  it('records into a pass of its own on the view it is given', () => {
    const { recording, root, size } = setup();
    const begun = watchPasses(root);
    const screen = targets.create(root, size, {
      ldr: { format: 'rgba8unorm', sampled: true },
      output: { format: 'bgra8unorm' },
    });
    screen.fit();
    const smooth = post.fxaa(root, { format: 'bgra8unorm', source: screen.ldr });

    const encoder = root.createCommandEncoder();
    smooth.record(encoder, screen.output.view);
    encoder.submit();

    expect(recording.log.events).toEqual(['begin-render', 'draw', 'end-render', 'submit']);
    expect(begun).toEqual([{ view: screen.output.view, timestampWrites: undefined }]);
  });

  it('binds a new bind group only when the source is rebuilt', () => {
    const { root, size } = setup();
    const screen = targets.create(root, size, {
      ldr: { format: 'rgba8unorm', sampled: true },
      output: { format: 'bgra8unorm' },
    });
    screen.fit();
    const smooth = post.fxaa(root, { format: 'bgra8unorm', source: screen.ldr });
    const bind = vi.spyOn(root, 'createBindGroup');

    const frame = () => {
      const encoder = root.createCommandEncoder();
      const pass = encoder.beginRenderPass({ colorAttachments: { view: screen.output.view } });
      smooth.draw(pass);
      pass.end();
      encoder.submit();
    };

    frame();
    frame();
    expect(bind).toHaveBeenCalledTimes(1);

    size.width = 128;
    screen.fit();
    frame();
    frame();
    expect(bind).toHaveBeenCalledTimes(2);
  });

  it('starts its settings at the settings option, over the defaults', () => {
    const { recording, root, size } = setup();
    const screen = targets.create(root, size, { ldr: { format: 'rgba8unorm', sampled: true } });
    screen.fit();
    const smooth = post.fxaa(root, {
      format: 'bgra8unorm',
      source: screen.ldr,
      settings: { subpixel: 0.5 },
    });

    const floats = [
      ...new Float32Array(recording.bytes(root.unwrap(smooth.settings.buffer)).slice().buffer),
    ];
    expect(floats).toEqual([...Float32Array.of(0.166, 0.0833, 0.5)]);
  });

  it('throws for a source that decodes as it is read', () => {
    const { root, size } = setup();
    const screen = targets.create(root, size, {
      ldr: { format: 'rgba8unorm-srgb', sampled: true },
    });
    screen.fit();
    const smooth = post.fxaa(root, { format: 'bgra8unorm', source: screen.ldr });

    const encoder = root.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: { view: screen.ldr.view } });
    expect(() => smooth.draw(pass)).toThrow('Draw the picture into rgba8unorm instead');
  });
});

describe('regions', () => {
  it('follows a rendered picture’s region with writes, not textures or bind groups', () => {
    const recording = recordingRoot();
    const { root } = recording;
    let resolution = 1;
    const screen = targets.create(
      root,
      { width: 64, height: 32 },
      { hdr: { format: 'rgba16float', sampled: true } },
      { resolution: () => resolution },
    );
    screen.fit();
    // A rendered picture brings its region along
    const picture = {
      get output() {
        return screen.hdr.output;
      },
      region: screen.hdr.region,
    };

    const glow = bloom.create(root, { source: picture, levels: 3 });
    const final = finish.create(root, { format: 'bgra8unorm', source: picture, glow });

    const frame = () => {
      screen.fit();
      const encoder = root.createCommandEncoder();
      glow.record(encoder);
      const pass = encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      final.draw(pass);
      pass.end();
      encoder.submit();
    };

    frame();
    expect([glow.region.width, glow.region.height]).toEqual([32, 16]);
    const { textures, bindGroups } = recording.log;
    const writes = recording.log.writes.length;

    frame();
    expect(recording.log.writes.length).toBe(writes);

    resolution = 0.5;
    frame();
    expect([glow.region.width, glow.region.height]).toEqual([16, 8]);
    expect(recording.log.textures).toBe(textures);
    expect(recording.log.bindGroups).toBe(bindGroups);
    // The source's and three levels' parts for the bloom, and finish's regions.
    expect(recording.log.writes.length).toBe(writes + 5);

    // Finish reads its part of the source, and the glow's part of the output.
    const regions = recording.bytes(recording.log.writes.at(-1)!.buffer);
    expect([...new Float32Array(regions.slice().buffer)]).toEqual([32, 16, 16, 8]);
  });
});

describe('colour', () => {
  it('runs every tone curve on the CPU', () => {
    const bright = d.vec3f(8, 2, 0.5);

    for (const tone of [aces, agx, neutral, reinhard]) {
      const mapped = tone(bright);
      expect(luminance(mapped)).toBeLessThan(1);
      expect(mapped.x).toBeGreaterThan(mapped.z);
    }
  });
});

it('draws beforeTone with a shared part in one pass and omits disabled glow', async () => {
  const { root, source, recording, size } = setup();
  const output = targets.create(root, size, { color: { format: 'rgba8unorm' } });
  output.fit();
  const part = bindings
    .layout({ gain: { uniform: d.f32 } })
    .bind({ gain: root.createUniform(d.f32, 0.5) });
  const lens = {
    part,
    composite: (color: d.v4f, _uv: d.v2f) => {
      'use gpu';
      return color * part.$.gain;
    },
  };
  const final = finish.create(root, {
    format: 'rgba8unorm',
    source,
    glow: null,
    shared: [lens],
    beforeTone: lens.composite,
  });
  await final.initAsync();
  const shader = recording.log.shaders.find((code) => code.includes('@fragment'))!;
  expect(shader.match(/textureSampleLevel\(/g)).toHaveLength(1);
  const encoder = root.createCommandEncoder();
  final.record(encoder, output.color.view);
  encoder.submit();
  expect(passes(recording.log.events)).toBe(1);
});

it("rebinds only bloom's first pass for a new source", () => {
  const recording = recordingRoot();
  const { root } = recording;
  const make = () => {
    const set = targets.create(
      root,
      { width: 64, height: 32 },
      { hdr: { format: 'rgba16float', sampled: true } },
    );
    set.fit();
    return set.hdr.output;
  };
  const sources = [make(), make(), make()];
  let current = 0;
  const glow = bloom.create(root, {
    source: {
      get output() {
        return sources[current];
      },
    },
  });
  for (current = 0; current < 3; current++) glow.record(root.createCommandEncoder());
  const groups = recording.log.bindGroups;
  current = 0;
  glow.record(root.createCommandEncoder());
  expect(recording.log.bindGroups).toBe(groups + 1);
});

import * as targets from '../../src/targets.ts';
import * as bloom from '../../src/post/bloom.ts';
import * as post from '../../src/post/post.ts';
import * as finish from '../../src/post/finish.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { common, d, tgpu } from 'typegpu';
import { describe, expect, it, vi } from 'vitest';
import { aces } from '../../src/post/tone.ts';

function setup(size = { width: 64, height: 32 }) {
  const recording = recordingRoot();
  const { root } = recording;
  const screen = targets.create(root, size, { hdr: { format: 'rgba16float', sampled: true } });
  screen.fit();
  const source = screen.hdr;

  return { recording, root, size, screen, source };
}

const passes = (events: string[]) => events.filter((event) => event === 'begin-render').length;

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

  it('clears its glow once while off', () => {
    const { recording, root, source } = setup();
    let on = false;
    const glow = bloom.create(root, { source, levels: 4, enabled: () => on });
    const frame = () => {
      const encoder = root.createCommandEncoder();
      const from = recording.log.events.length;
      glow.record(encoder);
      encoder.submit();
      return passes(recording.log.events.slice(from));
    };
    expect([frame(), frame()]).toEqual([1, 0]);
    on = true;
    expect(frame()).toBe(7);
    on = false;
    expect([frame(), frame()]).toEqual([1, 0]);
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

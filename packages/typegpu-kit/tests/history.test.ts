import { d, tgpu } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as frames from '../src/frames.ts';
import * as history from '../src/history.ts';
import { byStage } from '../src/inject.ts';
import { recordingRoot } from '../src/testing.ts';

describe('history', () => {
  it('fills an accessor with a buffer now, and with last frame’s in code `previously` compiled', () => {
    const { root } = recordingRoot();
    const now = root.createBuffer(d.arrayOf(d.f32, 4)).$usage('storage');
    const before = root.createBuffer(d.arrayOf(d.f32, 4)).$usage('storage');
    const values = tgpu.accessor(d.arrayOf(d.f32, 4));
    const out = root.createMutable(d.f32);

    const first = () => {
      'use gpu';
      return values.$[0];
    };
    const firstBefore = history.previously(first);
    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      out.$ = first() - firstBefore();
    });
    const vertex = tgpu.vertexFn({ out: { position: d.builtin.position } })(() => {
      'use gpu';
      return { position: d.vec4f(first(), firstBefore(), 0, 1) };
    });
    const fragment = tgpu.fragmentFn({ out: d.vec4f })(() => {
      'use gpu';
      return d.vec4f(1);
    });

    const cfg = root.with(values, history.temporal(byStage(now), byStage(before)));
    const compute = tgpu.resolve([cfg.createComputePipeline({ compute: kernel })]);
    const render = tgpu.resolve([
      cfg.createRenderPipeline({ vertex, fragment, targets: { format: 'rgba8unorm' } }),
    ]);

    expect(compute.match(/var<storage, read_write> \w+: array<f32, 4>/g)).toHaveLength(2);
    expect(render.match(/var<storage, read> \w+: array<f32, 4>/g)).toHaveLength(2);
  });

  it('resolves a temporal fill of plain values as each frame’s', () => {
    const { root } = recordingRoot();
    const speed = tgpu.accessor(d.f32);
    const out = root.createMutable(d.f32);
    const read = () => {
      'use gpu';
      return speed.$;
    };
    const readBefore = history.previously(read);
    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      out.$ = read() * 10 + readBefore();
    });

    const wgsl = tgpu.resolve([
      root
        .with(speed, history.temporal(d.f32(0.25), d.f32(0.75)))
        .createComputePipeline({ compute: kernel }),
    ]);

    expect(wgsl).toContain('0.25');
    expect(wgsl).toContain('0.75');
  });

  it('also wraps typed and generic `tgpu.fn` functions so they read last frame’s temporal fills', () => {
    const { root } = recordingRoot();
    const speed = tgpu.accessor(d.f32);
    const out = root.createMutable(d.f32);
    const typed = tgpu.fn(
      [d.f32],
      d.f32,
    )((scale) => {
      'use gpu';
      return speed.$ * scale;
    });
    const generic = tgpu.fn((scale: number) => {
      'use gpu';
      return speed.$ * scale;
    });
    const typedBefore = history.previously(typed);
    const genericBefore = history.previously(generic);
    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      out.$ = typed(10) + typedBefore(1) + generic(d.f32(2)) + genericBefore(d.f32(3));
    });

    const wgsl = tgpu.resolve([
      root
        .with(speed, history.temporal(d.f32(0.25), d.f32(0.75)))
        .createComputePipeline({ compute: kernel }),
    ]);

    expect(wgsl).toContain('0.25');
    expect(wgsl).toContain('0.75');
  });

  it('leaves code without `previously` reading the state now only', () => {
    const { root } = recordingRoot();
    const now = root.createUniform(d.f32);
    const before = root.createUniform(d.f32);
    const value = tgpu.accessor(d.f32);
    const out = root.createMutable(d.f32);
    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      out.$ = value.$;
    });

    const wgsl = tgpu.resolve([
      root.with(value, history.temporal(now, before)).createComputePipeline({ compute: kernel }),
    ]);
    expect(wgsl.match(/var<uniform>/g)).toHaveLength(1);
  });
});

it('turns a texture back once for each turn of a discarded frame', () => {
  const { root } = recordingRoot();
  const size = { width: 4, height: 4 };
  const picture = history.texture(root, size, { format: 'rgba8unorm', sampled: true });
  const host = frames.manual();
  const turn = (times: number, outcome: frames.Outcome) => {
    const frame = host.begin(root.createCommandEncoder(), 0);
    const held = Array.from({ length: times }, () => picture.turn(frame));
    if (outcome === 'submitted') frame.encoder.submit();
    host.settle(frame, outcome);
    return held;
  };
  expect(turn(2, 'discarded')).toEqual([false, true]);
  expect(turn(1, 'submitted')).toEqual([false]);
  expect(turn(1, 'submitted')).toEqual([true]);
  expect(picture.count).toBe(2);
});

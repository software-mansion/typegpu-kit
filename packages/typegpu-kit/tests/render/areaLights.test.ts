import { recordingRoot } from '@typegpu/kit/testing';
import { d, tgpu } from 'typegpu';
import { describe, expect, it, vi } from 'vitest';
import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import { meshes } from '@typegpu/kit/geometry';
import * as areaLights from '../../src/render/areaLights.ts';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as materials from '../../src/render/materials.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as shading from '../../src/render/shading.ts';
import * as table from '../../src/table.ts';
import * as targets from '../../src/targets.ts';
import { recorded } from '../recorded.ts';

const size = { width: 64, height: 32 };

const lightsIn = (root: ReturnType<typeof recordingRoot>['root'], capacity = 4) =>
  table.create(root, areaLights.AreaLight, { capacity, defaults: areaLights.WHITE });

const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
  'use gpu';
  const point = shading.pointAt(d.vec3f(), d.vec3f(0, 1, 0));
  const lit = shading.shade(materials.matte(d.vec3f(1)), point);
  if (lit.x > 1e9) return;
});

describe('without shadows', () => {
  it('keeps two small textures, or nothing without specular', () => {
    const { root, log } = recordingRoot();
    const lights = lightsIn(root);
    const before = log.counts();
    const plain = areaLights.create(root, lights, { specular: false });
    expect(log.counts()).toEqual(before);

    const areas = areaLights.create(root, lights);
    expect(log.counts()).toEqual({ ...before, textures: before.textures + 2 });

    plain.destroy();
    areas.destroy();
    lights.destroy();
    expect(log.alive({ uniforms: false })).toEqual([]);
  });

  it('adds itself only to pipelines that inject it, without a trace of shadows', () => {
    const { root, log } = recordingRoot();
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
    const light = lighting.create(root);
    const areas = areaLights.create(root, lightsIn(root));
    const lit = root.pipe(view.inject()).pipe(light.inject());
    const shaderOf = (cfg: typeof lit) => {
      cfg.createComputePipeline({ compute: kernel }).initSync();
      return log.shaders.at(-1)!;
    };

    const plain = shaderOf(lit);
    expect(plain).not.toMatch(/areaLight|ltc/i);
    const added = shaderOf(lit.pipe(areas.inject()));
    expect(added).toMatch(/areaLightSum/);
    expect(added).not.toMatch(/PanelShadow|texture_depth/);
    // The pipeline before is no different for the area lights beside it
    expect(shaderOf(lit)).toBe(plain);
  });
});

function shadowed(count: 1 | 2 | 3 | 4 = 2) {
  const recording = recordingRoot({ features: ['indirect-first-instance'] });
  const { root, log, bytes } = recording;
  const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
  const early = targets.create(root, size, {
    depth: { format: 'depth32float', sampled: true },
    normal: { format: 'rg16float', sampled: true },
  });
  early.fit();
  const pool = meshPool.create(root, { capacity: 1 });
  const things = instances.create(root, pool, { capacity: 1 });
  things.add(pool.add(meshes.box()));
  const lights = lightsIn(root);
  const lamps = [0, 1, 2].map((x) => lights.add({ position: [x, 0, 3] }));
  const held = log.alive({ uniforms: false });
  const switched = { on: true };
  const areas = areaLights.create(root, lights, {
    shadow: {
      camera: view,
      depth: early.depth,
      normal: early.normal,
      count,
      size: 64,
      enabled: () => switched.on,
    },
  });
  const casters = areas.shadow.add(things.renderer());
  areas.shadow.cast(lamps.slice(0, count));

  const manual = frames.manual();
  let tick = 0;
  const frame = (outcome: frames.Outcome = 'submitted', redraw?: () => boolean) => {
    const made = manual.begin(root.createCommandEncoder(), tick++ / 60);
    things.flush();
    lights.flush();
    areas.shadow.record(made, casters, redraw && { redraw });
    if (outcome === 'submitted') made.encoder.submit();
    manual.settle(made, outcome);
  };
  /** Whether the last frame read the one before. */
  const settled = () => {
    const state = log.writes.findLast((write) => write.buffer.size === 16)!;
    return new Uint32Array(bytes(state.buffer).slice().buffer)[2] === 1;
  };
  return {
    ...recording,
    view,
    early,
    lights,
    lamps,
    areas,
    things,
    switched,
    held,
    frame,
    settled,
  };
}

describe('with shadows', () => {
  it('draws four layers a panel, then three passes, and a steady frame creates nothing', async () => {
    const { log, areas, frame, held, lights } = shadowed(2);
    await areas.shadow.initAsync();
    expect(areas.shadow.layers).toBe(8);
    for (let i = 0; i < 3; i++) frame();

    const counts = log.counts();
    const writes = log.writes.length;
    const events = recorded(log, () => frame());
    expect(events.filter((event) => event === 'begin-render')).toHaveLength(8 + 3);
    expect(log.counts()).toEqual(counts);
    // The number of the frame alone
    expect(log.writes.length).toBe(writes + 1);
    // A still light over still casters keeps its layers
    const still = recorded(log, () => frame('submitted', () => false));
    expect(still.filter((event) => event === 'begin-render')).toHaveLength(3);

    areas.destroy();
    expect(log.alive({ uniforms: false }).toSorted()).toEqual(held.toSorted());
    expect(lights.count).toBe(3);
  });

  it('builds on the frame before, unless that drew no shadow', () => {
    const { areas, lamps, lights, frame, settled, switched, log } = shadowed(2);
    const [a, b] = lamps;
    frame();
    expect(settled()).toBe(false);
    frame();
    expect(settled()).toBe(true);

    // A discarded frame never wrote what the next would build on
    frame('discarded');
    frame();
    expect(settled()).toBe(false);
    frame();
    expect(settled()).toBe(true);

    // Nothing draws without a light that casts: switched off, none picked, or none that shines
    const idle = [
      [() => (switched.on = false), () => (switched.on = true)],
      [() => areas.shadow.cast([]), () => areas.shadow.cast([a, b])],
      [
        () => [a, b].forEach((lamp) => lights.write(lamp!, { range: 0 })),
        () => [a, b].forEach((lamp) => lights.write(lamp!, { range: 10 })),
      ],
    ] as const;
    for (const [stop, start] of idle) {
      stop();
      expect(recorded(log, () => frame())).toEqual(['submit']);
      start();
      frame();
      expect(settled()).toBe(false);
      frame();
      expect(settled()).toBe(true);
    }
    for (const lamp of [a, b]) lights.remove(lamp!);
    expect(recorded(log, () => frame())).toEqual(['submit']);
  });

  it('writes each end of a timer once, from passes that draw while a panel casts', () => {
    const { areas, root, things, lamps, switched, frame } = shadowed(1);
    const casters = areas.shadow.add(things.renderer());
    const querySet = root.device.createQuerySet({ type: 'timestamp', count: 2 });
    const timestampWrites = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    const written = (redraw = true) => {
      const encoder = root.createCommandEncoder();
      const writes: (number | undefined)[] = [];
      const kinds = new Set<string>();
      for (const kind of ['beginComputePass', 'beginRenderPass'] as const) {
        const begin = encoder[kind].bind(encoder) as (pass: unknown) => never;
        vi.spyOn(encoder, kind).mockImplementation((pass?: GPURenderPassDescriptor | object) => {
          // Read at once, since later passes reuse the descriptor
          const timed = (pass as GPURenderPassDescriptor | undefined)?.timestampWrites;
          writes.push(timed?.beginningOfPassWriteIndex, timed?.endOfPassWriteIndex);
          kinds.add(kind);
          return begin(pass);
        });
      }
      areas.shadow.record(encoder, casters, { timestampWrites, redraw: () => redraw });
      expect(kinds.size).toBe(1);
      return writes.filter((index) => index !== undefined);
    };
    // The maps are drawn, so only the passes that smooth them are left to time
    frame();
    expect(written(false)).toEqual([0, 1]);
    expect(written()).toEqual([0, 1]);
    switched.on = false;
    expect(written()).toEqual([0, 1]);
    switched.on = true;
    areas.shadow.cast([]);
    expect(written()).toEqual([0, 1]);
    areas.shadow.cast([lamps[0]]);
    expect(written()).toEqual([0, 1]);
  });

  it('casts from one to four lights of a table the CPU holds', () => {
    const { root, view, early, lights, lamps, areas } = shadowed(2);
    expect(() => areas.shadow.cast(lamps)).toThrow(/2 area shadows/);
    const shadow = { camera: view, depth: early.depth, normal: early.normal };
    // @ts-expect-error five shadows don't fit the four channels
    expect(() => areaLights.create(root, lights, { shadow: { ...shadow, count: 5 } })).toThrow(
      /1 to 4 shadows/,
    );
    const { host } = lights.buffers;
    const rows = table.view(areaLights.AreaLight, { host: host!, live: lights.live() });
    // @ts-expect-error a view has no rows on the CPU to place cameras from
    expect(() => areaLights.create(root, rows, { shadow })).toThrow();
  });
});

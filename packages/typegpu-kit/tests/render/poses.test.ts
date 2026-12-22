import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as history from '../../src/history.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { meshes } from '@typegpu/kit/geometry';
import { d, tgpu, type TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as instances from '../../src/render/instances.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as poses from '../../src/render/poses.ts';
import { bend, leg, rest, shin, slow, sway } from './leg.ts';
import { recorded } from '../recorded.ts';

/** Passes into an HDR target and depth, of `samples`, seen through `view`. */
const hdr = (root: TgpuRoot, view: cameras.View, samples = 1) => {
  const screen = targets.create(
    root,
    { width: 1, height: 1 },
    {
      hdr: { format: 'rgba16float', samples },
      depth: { format: 'depth24plus', samples },
    },
  );
  screen.fit();
  return passes.create(root, { color: screen.hdr, depth: screen.depth, camera: view });
};

/** Adds `renderer` to passes seen through `view`, and to the lighting's shadow when it has one. */
function compiled(
  root: TgpuRoot,
  view: cameras.View,
  light: lighting.Lighting,
  renderer: instances.Renderer,
  samples = 1,
) {
  const lit = hdr(root, view, samples);
  lit.add(renderer);
  light.shadow?.add(renderer);
  return Promise.all([lit.initAsync(), light.shadow?.initAsync()]).then(() => undefined);
}

const FIRST_INSTANCE = ['indirect-first-instance'];

const Walker = instances.define('Walker', {
  host: { pose: d.u32 },
  pose: (walker) => {
    'use gpu';
    return walker.pose;
  },
});

/** A pool with a shin and a box, a camera and a lighting with a shadow. */
function scene(root: TgpuRoot) {
  const pool = meshPool.create(root, { vertices: 100, indices: 200, capacity: 4 });
  const model = pool.add({ meshes: [shin], images: [] });
  const box = pool.add(meshes.box());
  const view = cameras.orbit(root, {
    size: { width: 1, height: 1 },
    target: [0, 0, 0],
    distance: 5,
  });
  return { pool, model, box, view, light: lighting.create(root, { shadow: {} }) };
}

/** Puts the knee where it is. */
const solve = () => {
  'use gpu';
  poses.place(1, poses.placed(1));
};

describe('poses', () => {
  it('find every pose in one dispatch a frame, a workgroup a pose and a thread a joint', async () => {
    const { root, log } = recordingRoot();
    const figures = poses.create(root, leg, { bend, rest }, { capacity: 8 });
    const loop = frames.create(root, (frame) => {
      const pass = frame.encoder.beginComputePass();
      figures.animate(pass, frame.time);
      pass.end();
    });

    // No pose, nothing to find.
    expect(recorded(log, () => loop.run(0))).toEqual(['begin-compute', 'end-compute', 'submit']);

    figures.add('bend', 0);
    figures.add('rest', 0);
    let pipelineCount = 0;
    await figures.initAsync(async (items) => {
      pipelineCount = ('warmables' in items ? items.warmables : items).length;
    });
    expect(pipelineCount).toBe(1);
    await figures.initAsync();
    expect(log.shaders.at(-1)).toContain('@workgroup_size(2)');
    expect(log.shaders.at(-1)).toMatch(/var<workgroup> \w+: array<mat4x4f, 2>/);

    loop.run(1);
    const counts = log.counts();
    expect(recorded(log, () => loop.run(2))).toEqual([
      'begin-compute',
      'dispatch',
      'end-compute',
      'submit',
    ]);
    expect(log.counts()).toEqual(counts);
    expect([figures.count, figures.joints, figures.capacity]).toEqual([2, 2, 8]);
  });

  it('draw a posed kind through the poses given after the options, from its meshes with joints', async () => {
    const { root, log } = recordingRoot({ features: FIRST_INSTANCE });
    const { pool, model, box, view, light } = scene(root);
    const figures = poses.create(root, leg, { bend }, { capacity: 256 });
    const walkers = instances.create(root, pool, { kind: Walker, capacity: 1024 });
    walkers.add(model, { pose: figures.add('bend', 0) });
    expect(() => walkers.add(box)).toThrow(
      "The kind 'Walker' uses pose and requires a mesh with joints.",
    );

    // A lighting of its own: a description compiles every drawing added to it, again.
    const unposed = lighting.create(root, { shadow: {} });
    await expect(
      compiled(root, view, unposed, walkers.renderer().pipe(unposed.inject())),
    ).rejects.toThrow(
      'The pipeline is missing a fill for the poses. Create it from `root.pipe(figures.inject())`, where `figures` is a `poses.create`.',
    );

    const shaders = log.shaders.length;
    await compiled(
      root,
      view,
      light,
      walkers.renderer().pipe(light.inject()).pipe(figures.inject()),
    );
    const made = log.shaders.slice(shaders);
    const color = made.find((code) => code.includes('@fragment'))!;
    const shadow = made.find((code) => !code.includes('@fragment'))!;
    expect(color).toContain('unpack4x8unorm');
    // The shadow's pass figures positions alone, without the normals.
    expect(shadow).toContain('unpack4x8unorm');
    expect(shadow).not.toContain('unpack2x16snorm');
  });

  it('pose a vertex through the joints and the clock, this frame and last', async () => {
    const { root, log } = recordingRoot();
    const pool = meshPool.create(root, { vertices: 100, indices: 200, capacity: 4 });
    pool.add({ meshes: [shin], images: [] });
    const figures = poses.create(root, leg, { bend }, { capacity: 8 });
    const which = root.createUniform(d.u32);
    const place = (i: number) => {
      'use gpu';
      return d.vec4f(poses.skinnedPosition(i, meshPool.positionAt(i), which.$), 1);
    };
    const placedBefore = history.previously(place);

    const shaded = (motion: boolean) => {
      const vertex = tgpu.vertexFn({
        in: { i: d.builtin.vertexIndex },
        out: { position: d.builtin.position, before: d.vec4f },
      })(({ i }) => {
        'use gpu';
        let before = d.vec4f();
        if (motion) before = placedBefore(i);
        return { position: place(i), before };
      });
      const fragment = tgpu.fragmentFn({ in: { before: d.vec4f }, out: d.vec4f })(({ before }) => {
        'use gpu';
        return before;
      });
      return root
        .pipe(pool.inject())
        .pipe(figures.inject())
        .createRenderPipeline({ vertex, fragment, targets: { format: 'rgba16float' } })
        .initAsync();
    };

    for (const motion of [false, true]) {
      await shaded(motion);
      // The pool's vertices and joints, the poses' joints; the pose's uniform, the slots and clock.
      const code = log.shaders.at(-1)!.split('@fragment')[0];
      expect(code.match(/var<storage/g)).toHaveLength(3);
      expect(code.match(/var<uniform>/g)).toHaveLength(3);
    }
  });

  it('solve on one thread between two barriers, and only when given a solver', async () => {
    const { root, log } = recordingRoot();
    const codeOf = async (hooks: Partial<poses.Options>) => {
      await poses.create(root, leg, { bend }, { capacity: 8, ...hooks }).initAsync();
      return log.shaders.at(-1)!;
    };
    const plain = await codeOf({});
    expect(plain.match(/workgroupBarrier\(\)/g)).toHaveLength(1);
    expect(plain).not.toMatch(/poses_place|solve/);
    const solved = await codeOf({ solve });
    expect(solved.match(/workgroupBarrier\(\)/g)).toHaveLength(2);
    expect(solved).toContain('poses_placed');

    // `local` runs before the other joints are there to read, also beside a `solve`
    const early = codeOf({
      solve,
      local: (played, joint) => {
        'use gpu';
        const out = poses.Placement(played);
        out.position = poses.placed(d.u32(joint)).columns[3].xyz;
        return out;
      },
    });
    await expect(early).rejects.toThrow(
      '`poses.placed` and `poses.place` work only in the `solve` hook given to `poses.create`.',
    );
  });

  it('write nothing on a steady frame whose mix and weight stay as they were', () => {
    const { root, log } = recordingRoot();
    const figures = poses.create(
      root,
      leg,
      { both: [bend, slow], sway },
      { capacity: 8, layers: { arms: {} } },
    );
    const id = figures.add('both', 0, { mix: 0.3 });
    figures.play(id, 'sway', 0, { layer: 'arms', weight: 0.5 });
    let time = 0;
    const loop = frames.create(root, (frame) => {
      figures.mix(id, 0.3, time);
      figures.weigh(id, 0.5, { layer: 'arms' });
      const pass = frame.encoder.beginComputePass();
      figures.animate(pass, time);
      pass.end();
    });
    loop.run(0);
    const counts = log.counts();
    const from = log.writes.length;
    time = 1;
    loop.run(1);
    // The clock alone.
    expect(log.writes.slice(from).map(({ size }) => size)).toEqual([12]);
    expect(log.counts()).toEqual(counts);

    figures.mix(id, 0.4, 1);
    const changed = log.writes.length;
    loop.run(2);
    // One track of 52 bytes, then the clock.
    expect(log.writes.slice(changed).map(({ size }) => size)).toEqual([52, 12]);
  });

  it('rejects singular or non-finite inverse binds before allocating GPU resources', () => {
    const { root, log } = recordingRoot();
    const [hip, knee] = leg.joints;
    const withBind = (inverseBind: readonly number[]) => ({
      joints: [hip!, { ...knee!, inverseBind }],
    });
    const singular = Array.from({ length: 16 }, () => 0);
    const nonFinite = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, Infinity, 0, 0, 1];
    const notNumber = [1, 0, 0, 0, 0, NaN, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const hugeF32 = [1e40, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const singularF32 = [1, 1, 0, 0, 1, 1 + 1e-8, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const overflow = [1e-5, 0, 0, 0, 0, 1e-5, 0, 0, 0, 0, 1e-5, 0, 1e35, 0, 0, 1];

    expect(() => poses.create(root, withBind(singular), { bend }, { capacity: 2 })).toThrow(
      "can't be inverted",
    );
    expect(() => poses.create(root, withBind(singularF32), { bend }, { capacity: 2 })).toThrow(
      "can't be inverted",
    );
    expect(() => poses.create(root, withBind(nonFinite), { bend }, { capacity: 2 })).toThrow(
      "isn't a number",
    );
    expect(() => poses.create(root, withBind(notNumber), { bend }, { capacity: 2 })).toThrow(
      "isn't a number",
    );
    expect(() => poses.create(root, withBind(hugeF32), { bend }, { capacity: 2 })).toThrow(
      "isn't a number",
    );
    expect(() => poses.create(root, withBind(overflow), { bend }, { capacity: 2 })).toThrow(
      "can't be inverted as float32",
    );
    expect(log.alive()).toEqual([]);

    // Invertible mirrored and small-scale binds stay legal
    const mirrored = [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1];
    const tiny = [1e-11, 0, 0, 0, 0, 1e-11, 0, 0, 0, 0, 1e-11, 0, 0, 0, 0, 1];
    for (const valid of [mirrored, tiny]) {
      const figures = poses.create(root, withBind(valid), { bend }, { capacity: 2 });
      figures.destroy();
    }
  });
});

const near = (actual: number[], expected: readonly number[]) =>
  expected.forEach((value, c) => expect(actual[c]).toBeCloseTo(value, 5));
const EIGHTH_Z = [0, 0, Math.sin(Math.PI / 8), Math.cos(Math.PI / 8)];

describe('clips on the CPU', () => {
  it('sample rotations along the arc and cubic keys along their spline', () => {
    near(poses.sample(bend.channels[0], 0.5), EIGHTH_Z);
    // Flat tangents ease out of the first key: a quarter of the way in, 5/32 of the way along.
    const eased: poses.ChannelData = {
      joint: 'hip',
      path: 'position',
      interpolation: 'cubic',
      times: [0, 1],
      values: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0],
    };
    near(poses.sample(eased, 0.25), [0, 2 * (5 / 32), 0]);
  });
});

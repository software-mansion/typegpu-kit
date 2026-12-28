import * as pipelines from '../../src/pipelines.ts';
import * as frames from '../../src/frames.ts';
import * as history from '../../src/history.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, tgpu, type TgpuComputePass, type TgpuReadonly, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import type * as clips from '../../src/render/clips.ts';
import * as meshPool from '../../src/render/meshPool.ts';
import * as poses from '../../src/render/poses.ts';
import * as skins from '../../src/render/skins.ts';
import { jointHalf, Pose, poseJoints } from '../../src/render/skinning.ts';
import { bend, blade, leg, moving, rest, shin, slow, sway } from './leg.ts';

/** The shin's three vertices, then the blade's. */
const VERTICES = 6;
const POSES = 4;
/** Two joints of three rows each. */
const ROWS = 6;

/** Where the shin's and the blade's vertices go with the knee turned `degrees` about +z. */
function bent(degrees: number) {
  const s = Math.sin((degrees * Math.PI) / 180);
  const c = Math.cos((degrees * Math.PI) / 180);
  return [
    [0, 0.5, 0],
    [-s, 1 + c, 0],
    // Half on the hip and half on the knee, which the pool keeps as 128 and 127 255ths.
    [(127 / 255) * -0.5 * s, (128 / 255) * 1.5 + (127 / 255) * (1 + 0.5 * c), 0],
    [-s, 1 + c, 0],
    [c - s, 1 + s + c, 0],
    [-s, 1 + c, 1],
  ];
}

type Kernel = (pass: TgpuComputePass) => void;

/** Row `row` of the joints that vertices read, this frame's or, through `previously`, last. */
const rowOf = (row: number) => {
  'use gpu';
  return d.vec4f(poseJoints.$[jointHalf.$ + row]);
};
const lastRowOf = history.previously(rowOf);

/** Poses of the leg playing `bend` and `rest`, with `local` from `hook`. */
const legPoses =
  (hook?: (root: TgpuRoot) => NonNullable<poses.Options['local']>) => (root: TgpuRoot) =>
    poses.create(
      root,
      leg,
      { bend, rest },
      { capacity: POSES, ...(hook && { local: hook(root) }) },
    );

/**
 * Poses that `make` makes, over a pool of the shin and of a blade the knee holds; and a reader of
 * where figures put their vertices and joints, each frame recording `before`'s kernel, the figures,
 * then reading every vertex and joint row in each pose asked for, in one compute pass.
 */
async function posing<P extends poses.Poses>(
  make: (root: TgpuRoot) => P,
  before?: (root: TgpuRoot, poses: P) => Kernel,
) {
  const root = await gpuRoot();
  const pool = meshPool.create(root);
  const armed = pool.group([
    pool.add({ meshes: [shin], images: [], skin: leg }),
    pool.add(skins.attach({ meshes: [blade], images: [] }, leg, 'knee')),
  ]);
  const start = armed.meshes[0]!.baseVertex;
  const figures = make(root);
  const kernel = before?.(root, figures);

  const ids = root.createBuffer(d.arrayOf(d.u32, POSES)).$usage('storage');
  const output = root.createBuffer(d.arrayOf(d.vec4f, POSES * VERTICES)).$usage('storage');
  const rows = root.createBuffer(d.arrayOf(d.vec4f, POSES * ROWS * 2)).$usage('storage');
  const spheres = root.createBuffer(d.arrayOf(d.vec4f, POSES)).$usage('storage');
  const asked = ids.as('readonly');
  const placed = output.as('mutable');
  const around = spheres.as('mutable');
  const copied = rows.as('mutable');

  // A workgroup a pose, a thread a vertex.
  const vertices = tgpu.computeFn({
    workgroupSize: [VERTICES],
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
  })(({ wid, lid }) => {
    'use gpu';
    const i = start + lid;
    const position = poses.skinnedPosition(i, meshPool.positionAt(i), asked.$[wid.x]);
    const bound = meshPool.influencesAt(i);
    const skin = poses.skinMatrix(asked.$[wid.x], bound.joints, bound.weights);
    const off = std.distance((skin * d.vec4f(meshPool.positionAt(i), 1)).xyz, position);
    placed.$[wid.x * VERTICES + lid] = d.vec4f(position, off);
    if (lid > 0) return;
    const sphere = poses.around(asked.$[wid.x], armed.index);
    around.$[wid.x] = d.vec4f(sphere.center, sphere.radius);
  });

  // A workgroup a pose, a thread a joint's row, this frame's and last.
  const joints = tgpu.computeFn({
    workgroupSize: [ROWS],
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
  })(({ wid, lid }) => {
    'use gpu';
    const row = Pose.slotOf(asked.$[wid.x]) * ROWS + lid;
    const at = (wid.x * ROWS + lid) * 2;
    copied.$[at] = rowOf(row);
    copied.$[at + 1] = lastRowOf(row);
  });
  const reading = root
    .pipe(pool.inject())
    .pipe(figures.inject())
    .createComputePipeline({ compute: vertices });
  const rowing = root.pipe(figures.inject()).createComputePipeline({ compute: joints });

  await pipelines.compile([figures, reading, rowing], { maxInFlight: 1 });

  let now = 0;
  let count = 0;
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    kernel?.(pass);
    figures.animate(pass, now);
    if (count > 0) {
      pass.setPipeline(reading);
      pass.dispatchWorkgroups(count);
      pass.setPipeline(rowing);
      pass.dispatchWorkgroups(count);
    }
    pass.end();
  });

  const run = async (time: number, ...posed: poses.Id[]) => {
    now = time;
    count = posed.length;
    ids.write(Array.from({ length: POSES }, (_, k) => posed[k] ?? 0));
    loop.run(time);
    const [values, both, balls] = await Promise.all([output.read(), rows.read(), spheres.read()]);
    // Whatever a test plays, culling keeps every vertex in sight
    posed.forEach((_, k) => {
      for (const { xyz, w: off } of values.slice(k * VERTICES, (k + 1) * VERTICES)) {
        expect(std.distance(xyz, balls[k].xyz)).toBeLessThanOrEqual(balls[k].w + 1e-5);
        expect(off).toBeLessThan(1e-5);
      }
    });
    const flat = (from: number) =>
      posed.map((_, k) =>
        Array.from({ length: ROWS }, (__, r) => both[(k * ROWS + r) * 2 + from]).flatMap(
          ({ x, y, z, w }) => [x, y, z, w],
        ),
      );
    return {
      vertices: posed.map((_, k) =>
        values.slice(k * VERTICES, (k + 1) * VERTICES).map(({ x, y, z }) => [x, y, z]),
      ),
      /** Each pose's joint rows this frame, as flat floats. */
      now: flat(0),
      /** Each pose's joint rows last frame. */
      before: flat(1),
      /** The centre and radius of the sphere culling tests for each pose. */
      spheres: posed.map((_, k) => [...balls[k]]),
    };
  };

  /** Where each pose in `posed` puts the six vertices at `time`. */
  const at = async (time: number, ...posed: poses.Id[]) => (await run(time, ...posed)).vertices;

  return { root, figures, at, run };
}

/** Whether every coordinate is within a hundred-thousandth of what was expected. */
function expectNear(actual: number[][], expected: number[][]) {
  const off = actual.flatMap((vertex, v) =>
    vertex.flatMap((value, c) => (Math.abs(value - expected[v][c]) < 1e-5 ? [] : [[v, c]])),
  );
  expect(off, JSON.stringify({ actual, expected })).toEqual([]);
}

it('poses vertices as their joints move, a vertex on two between them', async () => {
  const { figures, at } = await posing(legPoses());
  const id = figures.add('bend', 0, { loop: false });

  for (const [time, degrees] of [
    [0, 0],
    [0.5, 45],
    [1, 90],
    // Held at its end.
    [3, 90],
  ] as const) {
    const [placed] = await at(time, id);
    expectNear(placed!, bent(degrees));
  }
});

/** The knee squashed to half its width along x. */
const squash: clips.ClipData = {
  name: 'squash',
  duration: 0,
  channels: [
    { joint: 'knee', path: 'scale', interpolation: 'step', times: [0], values: [0.5, 1, 1] },
  ],
};

it('keeps normals square to a surface whose joint stretches or mirrors it', async () => {
  const root = await gpuRoot();
  const pool = meshPool.create(root);
  // A slope at 45 degrees, facing up and out along x
  const slope: meshPool.MeshData = {
    ...blade,
    positions: new Float32Array([0, 1, 0, 1, 0, 0, 0, 1, 1]),
    normals: new Float32Array([0, 1, 2].flatMap(() => [Math.SQRT1_2, Math.SQRT1_2, 0])),
  };
  const held = skins.attach({ meshes: [slope], images: [] }, leg, 'knee');
  const start = pool.add(held).meshes[0]!.baseVertex;
  const [channel] = squash.channels;
  const mirrored = { ...squash, channels: [{ ...channel, values: [-0.5, 1, 1] }] };
  const figures = poses.create(root, leg, { squash, mirrored }, { capacity: 2 });
  const ids = [figures.add('squash', 0), figures.add('mirrored', 0)];

  const asked = root.createReadonly(d.arrayOf(d.u32, 2), ids);
  const out = root.createMutable(d.arrayOf(d.vec4f, 2));
  const pipeline = root
    .pipe(pool.inject())
    .pipe(figures.inject())
    .createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [2],
        in: { lid: d.builtin.localInvocationIndex },
      })(({ lid }) => {
        'use gpu';
        const at = d.u32(start);
        out.$[lid] = d.vec4f(poses.skinned(at, meshPool.vertexAt(at), asked.$[lid]).normal, 0);
      }),
    });
  await pipelines.compile([figures, pipeline], { maxInFlight: 1 });
  const encoder = root.createCommandEncoder();
  const pass = encoder.beginComputePass();
  figures.animate(pass, 0);
  pass.setPipeline(pipeline);
  pass.dispatchWorkgroups(1);
  pass.end();
  encoder.submit();

  // Half as wide, the slope falls 1 over 0.5, so it faces out twice as far as up. Turned by the
  // joint's own matrix, the normal would lean the other way, half as far out as up
  const [long, short] = [2 / Math.sqrt(5), 1 / Math.sqrt(5)];
  const expected = [
    [long, short, 0],
    [-long, short, 0],
  ];
  (await out.read()).forEach(({ xyz }, pose) => {
    // The pool packs normals, which costs them a ten-thousandth
    const normal = std.normalize(xyz);
    expected[pose].forEach((value, c) => expect(normal[c]).toBeCloseTo(value, 3));
  });
});

it('surrounds a pose no wider than its vertices reach', async () => {
  const { figures, run } = await posing(legPoses());
  const id = figures.add('bend', 0, { loop: false });
  // Joints at 0 and 1 metre, and the blade's far corners, √2 metres from the knee that holds it
  const [resting] = (await run(0, id)).spheres;
  [0, 0.5, 0, 0.5 + Math.SQRT2].forEach((value, c) => expect(resting[c]).toBeCloseTo(value, 5));
});

it('plays a clip looping, at a speed, from a time and backwards', async () => {
  const { figures, at } = await posing(legPoses());
  const looping = figures.add('bend', 0);
  const slowed = figures.add('bend', 1, { speed: 0.5, from: 0.25 });
  const backwards = figures.add('bend', 1, { speed: -1, from: 1, loop: false });

  const [a, b, c] = await at(1.25, looping, slowed, backwards);
  expectNear(a!, bent(22.5));
  expectNear(b!, bent(33.75));
  expectNear(c!, bent(67.5));
});

it('blends from what a pose played before over the fade, then plays the new clip alone', async () => {
  const { figures, at } = await posing(legPoses());
  const id = figures.add('bend', 0, { loop: false });
  figures.play(id, 'rest', 1, { fade: 1 });

  expectNear((await at(1.5, id))[0], bent(45));
  expectNear((await at(2, id))[0], bent(0));
});

/** Poses of the leg playing `bend`, `slow`, the line of both, `sway` and `rest`. */
const lined = (layers?: poses.Options<'over'>['layers']) => (root: TgpuRoot) =>
  poses.create(
    root,
    leg,
    { bend, slow, both: [bend, slow], sway, rest },
    { capacity: POSES, ...(layers && { layers }) },
  );

/** The hip's twelve floats of joint rows, then the knee's. */
const hipOf = (rows: number[]) => rows.slice(0, 12);
const kneeOf = (rows: number[]) => rows.slice(12, 24);

it('samples a line at one phase, each end its clip alone and halfway both', async () => {
  const { figures, at } = await posing(lined());
  const first = figures.add('both', 0);
  const second = figures.add('both', 0, { mix: 1 });
  const middle = figures.add('both', 0, { mix: 0.5 });

  // Half a cycle of bend's second, and a quarter of slow's two.
  const [a, b] = await at(0.5, first, second);
  expectNear(a!, bent(45));
  expectNear(b!, bent(45));

  // A cycle of a second and a half, both at their middle: 45 and 90 degrees, halfway 67.5.
  const [halfway] = await at(0.75, middle);
  expectNear(halfway!, bent(67.5));
});

it('moves only the joints a layer masks, leaving the rest bit for bit', async () => {
  const { figures, run } = await posing(lined({ over: { joints: ['knee'] } }));
  const plain = figures.add('bend', 0);
  const layered = figures.add('bend', 0);
  figures.play(layered, 'sway', 0, { layer: 'over' });

  const { now, vertices } = await run(0.5, plain, layered);
  expect(hipOf(now[1])).toEqual(hipOf(now[0]));
  expect(kneeOf(now[1])).not.toEqual(kneeOf(now[0]));
  // The knee takes sway's turn back, a quarter at a time, over the hip's rest.
  expectNear(vertices[1], bent(-45));
});

it('changes the speed of a clip where it is, from the CPU as from a kernel', async () => {
  const Order = d.struct({ id: d.u32, speed: d.f32 });
  let give: (order: d.InferInput<typeof Order>) => void;
  const { figures, at } = await posing(legPoses(), (root, made) => {
    const order = root.createUniform(Order);
    give = (value) => order.write(value);
    const pacing = root.pipe(made.inject()).createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        poses.pace(order.$.id, order.$.speed, 0);
      }),
    });
    return (pass) => {
      pass.setPipeline(pacing);
      pass.dispatchWorkgroups(1);
    };
  });
  const twins = (time: number, play?: poses.Play) =>
    [figures.add('bend', time, play), figures.add('bend', time, play)] as const;
  /** Paces the first twin here and the second in the kernel, and expects both at `degrees`. */
  const paces = async (
    [cpu, gpu]: readonly [poses.Id, poses.Id],
    steps: readonly (readonly [time: number, speed: number, degrees: number])[],
  ) => {
    for (const [time, value, degrees] of steps) {
      figures.pace(cpu, value, time);
      give({ id: gpu, speed: value });
      const [a, b] = await at(time, cpu, gpu);
      expectNear(a, bent(degrees));
      expectNear(b, bent(degrees));
    }
    figures.remove(cpu);
    figures.remove(gpu);
  };

  // Past a loop's first cycle: slowed, frozen, then backwards
  await paces(twins(0), [
    [1.25, 0.5, 22.5],
    [1.75, 0, 45],
    [5, -1, 45],
    [5.25, -1, 22.5],
  ]);

  // A clip long over plays back from its end at once, and forwards again from its start
  await paces(twins(6, { loop: false }), [
    [9, -1, 90],
    [9.5, -1, 45],
    [12, 1, 0],
    [12.25, 1, 22.5],
  ]);

  // A clip due in a second still waits, for two at half speed
  await paces(twins(16, { loop: false }), [
    [15, 0.5, 0],
    [17, 0.5, 0],
    [18, 0.5, 45],
  ]);
});

it('goes on with a fade whose clip is held, and with the layers beside it', async () => {
  const { figures, at } = await posing(lined({ over: { joints: ['knee'] } }));
  const id = figures.add('rest', 0);
  figures.play(id, 'bend', 0, { fade: 1 });
  figures.pace(id, 0, 0.5);
  // Bend holds at 45 degrees as the fade goes from halfway to whole
  expectNear((await at(0.5, id))[0], bent(22.5));
  expectNear((await at(1, id))[0], bent(45));

  // The layer turns the knee alone, from sway's quarter turn back
  figures.play(id, 'sway', 1, { layer: 'over' });
  figures.pace(id, 0, 1.5, { layer: 'over' });
  expectNear((await at(9, id))[0], bent(-45));
});

/** A joint's three rows of skinning, as `animate` writes them, from where `jointAt` places it. */
const rowsOf = (placed: d.m4x4f, inverseBind: ArrayLike<number>) =>
  Array.from({ length: 12 }, (_, i) => {
    const row = Math.floor(i / 4);
    const column = i % 4;
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += placed[k * 4 + row] * inverseBind[column * 4 + k];
    return sum;
  });

it('places joints on the CPU where animate places them on the GPU', async () => {
  // Off the other clips' axis
  const nod: clips.ClipData = {
    ...bend,
    name: 'nod',
    channels: [{ ...bend.channels[0]!, values: [0, 0, 0, 1, Math.SQRT1_2, 0, 0, Math.SQRT1_2] }],
  };
  const { figures, run } = await posing((root) =>
    poses.create(
      root,
      leg,
      { bend, slow, nod, both: [bend, slow], sway, rest },
      { capacity: POSES, layers: { upper: { joints: ['knee'] }, added: { add: true } } },
    ),
  );
  // A line between clips, slowed, with a masked layer fading in
  const along = figures.add('both', 0, { mix: 0.3, speed: 0.7 });
  figures.play(along, 'sway', 0.1, { layer: 'upper', fade: 0.5 });
  // A base blending to another clip under a weighed additive layer
  const blended = figures.add('bend', 0);
  figures.play(blended, 'nod', 0, { layer: 'added', weight: 0.6 });
  figures.play(blended, 'sway', 0.2, { fade: 0.4 });
  // A clip held at its end with a layer fading out
  const held = figures.add('sway', 0, { loop: false });
  figures.play(held, 'bend', 0, { layer: 'upper' });
  figures.stop(held, 0.3, { layer: 'upper', fade: 0.5 });

  const ids = [along, blended, held];
  for (const time of [0.35, 1.7]) {
    const { now } = await run(time, ...ids);
    ids.forEach((id, k) => {
      const cpu = leg.joints.flatMap(({ name, inverseBind }) =>
        rowsOf(figures.jointAt(id, name, time), inverseBind),
      );
      cpu.forEach((value, i) => expect(value).toBeCloseTo(now[k][i], 5));
    });
  }
});

const Found = d.struct({ now: d.mat4x4f, before: d.mat4x4f, position: d.vec3f });
const matrixBefore = history.previously(poses.jointMatrix);

/**
 * Poses that `make` makes, and a reader of where a kernel finds `joint` in each pose asked for:
 * its matrix this frame and last, and its position.
 */
async function finding<P extends poses.Poses>(make: (root: TgpuRoot) => P, joint: number) {
  const root = await gpuRoot();
  const figures = make(root);
  const asked = root.createReadonly(d.arrayOf(d.u32, POSES));
  const found = root.createMutable(d.arrayOf(Found, POSES));
  const reading = root.pipe(figures.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1], in: { wid: d.builtin.workgroupId } })(
      ({ wid }) => {
        'use gpu';
        const id = asked.$[wid.x];
        found.$[wid.x] = Found({
          now: poses.jointMatrix(id, joint),
          before: matrixBefore(id, joint),
          position: poses.jointPosition(id, joint),
        });
      },
    ),
  });

  let now = 0;
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    figures.animate(pass, now);
    pass.setPipeline(reading);
    pass.dispatchWorkgroups(POSES);
    pass.end();
  });
  const run = async (time: number, ...posed: poses.Id[]) => {
    now = time;
    asked.write(Array.from({ length: POSES }, (_, k) => posed[k] ?? 0));
    loop.run(time);
    return (await found.read()).slice(0, posed.length);
  };
  return { figures, run };
}

const expectClose = (actual: Iterable<number>, expected: Iterable<number>) => {
  const wanted = [...expected];
  [...actual].forEach((value, i) => expect(value).toBeCloseTo(wanted[i]!, 4));
};

it("returns a joint's matrix as `jointAt` finds it, this frame's and last", async () => {
  // The knee binds turned and scaled, so its bind matters beyond where it sits
  const [hip, knee] = leg.joints;
  const inverseBind = [0, 0.5, 0, 0, -0.5, 0, 0, 0, 0, 0, 0.5, 0, 0.5, 0, 0, 1];
  const { figures, run } = await finding(
    (root) =>
      poses.create(
        root,
        { joints: [hip!, { ...knee!, inverseBind }] },
        { sway, bend },
        { capacity: POSES, layers: { shin: { joints: ['knee'] } } },
      ),
    1,
  );
  // The hip and the knee turn the same way, so the knee moves and turns
  const id = figures.add('sway', 0);
  figures.play(id, 'bend', 0, { layer: 'shin' });

  await run(0.2, id);
  const [found] = await run(0.4, id);
  const expected = figures.jointAt(id, 'knee', 0.4);
  expectClose(found!.now, expected);
  expectClose(found!.before, figures.jointAt(id, 'knee', 0.2));
  expectClose(found!.position, [expected[12]!, expected[13]!, expected[14]!]);
  // 72 degrees about +z, a metre from the hip turned 36
  expectClose([expected[1]!, expected[12]!], [Math.sin(0.4 * Math.PI), -Math.sin(0.2 * Math.PI)]);
});

it("includes `local` in a joint's matrix, which `jointAt` leaves out", async () => {
  const { figures, run } = await finding(
    legPoses(() => (played, joint) => {
      'use gpu';
      const out = poses.Placement(played);
      if (joint === 0) out.rotation = d.vec4f(0, 0, Math.SQRT1_2, Math.SQRT1_2);
      return out;
    }),
    1,
  );
  const id = figures.add('rest', 0);
  const [found] = await run(0, id);
  // The hip's quarter turn takes the knee from +y to -x
  expectClose(found!.now, [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0, 1]);
  expectClose(figures.jointAt(id, 'knee', 0), moving(0, 1, 0));
});

it("recovers a joint's matrix through an invertible mirrored inverse bind", async () => {
  const [hip, knee] = leg.joints;
  const mirrored = [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1];
  const { figures, run } = await finding(
    (root) =>
      poses.create(
        root,
        { joints: [hip!, { ...knee!, inverseBind: mirrored }] },
        { bend },
        { capacity: POSES },
      ),
    1,
  );
  const id = figures.add('bend', 0);
  const [found] = await run(0.4, id);
  const expected = figures.jointAt(id, 'knee', 0.4);
  expectClose(found!.now, expected);
  expectClose(found!.position, [expected[12]!, expected[13]!, expected[14]!]);
});

const still = { rotation: [0, 0, 0, 1], scale: [1, 1, 1] } as const;
/** A chest a metre up, with an upper arm at it, then a lower arm and a hand a metre on each. */
const arm: skins.SkinData = {
  joints: [
    { name: 'chest', parent: -1, position: [0, 1, 0], ...still, inverseBind: moving(0, -1, 0) },
    { name: 'upper', parent: 0, position: [0, 0, 0], ...still, inverseBind: moving(0, -1, 0) },
    { name: 'lower', parent: 1, position: [0, 1, 0], ...still, inverseBind: moving(0, -2, 0) },
    { name: 'hand', parent: 2, position: [0, 1, 0], ...still, inverseBind: moving(0, -3, 0) },
  ],
};
const [UPPER, LOWER, HAND] = [1, 2, 3];

it('reaches a goal per pose with two bones a `solve` places, this frame and last', async () => {
  const goals = [d.vec3f(1, 1.5, 0.5), d.vec3f(-0.6, 2, 0.9), d.vec3f(0.2, 0.4, -1.2)];
  const moved = [d.vec3f(0.9, 1.2, 0.8), d.vec3f(-0.4, 2.3, 0.7), d.vec3f(0.5, 0.3, -1)];
  let goal!: TgpuReadonly<d.WgslArray<d.Vec3f>>;
  const { figures, run } = await finding((root) => {
    goal = root.createReadonly(d.arrayOf(d.vec3f, 3), goals);
    return poses.create(
      root,
      arm,
      { rest },
      {
        capacity: 3,
        // The chest leans, so the arm starts from a parent that turned
        local: (played, joint) => {
          'use gpu';
          const out = poses.Placement(played);
          if (joint === 0) out.rotation = d.vec4f(0, 0, 0.6, 0.8);
          return out;
        },
        solve: (slot) => {
          'use gpu';
          poses.reach(UPPER, LOWER, HAND, goal.$[slot], d.vec3f(0, 0, 1));
        },
      },
    );
  }, HAND);
  const ids = goals.map(() => figures.add('rest', 0));

  await run(0, ...ids);
  goal.write(moved);
  (await run(1, ...ids)).forEach(({ now, before, position }, i) => {
    expectClose(position, moved[i]!);
    expectClose(now.columns[3].xyz, moved[i]!);
    expectClose(before.columns[3].xyz, goals[i]!);
    // The hand turned with the arm: a metre back along it is the elbow, a metre from the shoulder
    const elbow = std.sub(position, now.columns[1].xyz);
    expect(std.distance(elbow, d.vec3f(0, 1, 0))).toBeCloseTo(1, 4);
    expect(elbow.z).toBeGreaterThan(moved[i]!.z / 2);
  });
});

// At rest the arm points straight up from its shoulder at (0, 1, 0)
it.each([
  ['directly opposite the arm, at full length', d.vec3f(0, -1, 0), d.vec3f(0, 0, 1)],
  ['along the way its elbow bends', d.vec3f(0, 2, 0), d.vec3f(0, 1, 0)],
])('reaches a goal %s', async (_where, goal, crook) => {
  const solve = () => {
    'use gpu';
    poses.reach(UPPER, LOWER, HAND, goal, crook);
  };
  const { figures, run } = await finding(
    (root) => poses.create(root, arm, { rest }, { capacity: 1, solve }),
    HAND,
  );
  const [found] = await run(0, figures.add('rest', 0));
  expectClose(found!.position, goal);
  expectClose(found!.now.columns[3].xyz, goal);
});

it('places joints under a parent of any scale, and leaves those under a flat one', async () => {
  const scales = [d.vec3f(1e-4), d.vec3f(0), d.vec3f(1, 0, 1)];
  const target = d.mat4x4f(0, 2, 0, 0, -2, 0, 0, 0, 0, 0, 2, 0, 0.5, 0.25, -1, 1);
  const scaled = (solves: boolean) => (root: TgpuRoot) => {
    const scale = root.createReadonly(d.arrayOf(d.vec3f, 3), scales);
    const placement = root.createUniform(d.mat4x4f, target);
    return poses.create(
      root,
      arm,
      { rest },
      {
        capacity: 3,
        local: (played, joint, slot) => {
          'use gpu';
          const out = poses.Placement(played);
          if (joint === 0) out.scale = d.vec3f(scale.$[slot]);
          // Turned, so a flat chest leaves three axes that only nearly share a plane
          if (joint < 2) out.rotation = std.normalize(d.vec4f(0.3, 0.5, 0.2, 0.7));
          return out;
        },
        ...(solves && {
          solve: () => {
            'use gpu';
            poses.place(HAND, placement.$);
          },
        }),
      },
    );
  };
  const matrices = async (solves: boolean) => {
    const { figures, run } = await finding(scaled(solves), HAND);
    const found = await run(0, ...scales.map(() => figures.add('rest', 0)));
    return found.map(({ now }) => [...now]);
  };
  const [[tiny, ...flat], [, ...untouched]] = await Promise.all([matrices(true), matrices(false)]);
  expectClose(tiny!, target);
  expect(flat.flat().every(Number.isFinite)).toBe(true);
  expect(flat).toEqual(untouched);
});

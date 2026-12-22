import * as pipelines from '../../src/pipelines.ts';
import * as frames from '../../src/frames.ts';
import * as history from '../../src/history.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import * as meshPool from '../../src/render/meshPool.ts';
import * as poses from '../../src/render/poses.ts';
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
  const pool = meshPool.create(root, { vertices: 16, indices: 16, capacity: 2 });
  pool.add({ meshes: [shin], images: [] });
  pool.add(poses.attach({ meshes: [blade], images: [] }, leg, 'knee'));
  const figures = make(root);
  const kernel = before?.(root, figures);

  const ids = root.createBuffer(d.arrayOf(d.u32, POSES)).$usage('storage');
  const output = root.createBuffer(d.arrayOf(d.vec4f, POSES * VERTICES)).$usage('storage');
  const rows = root.createBuffer(d.arrayOf(d.vec4f, POSES * ROWS * 2)).$usage('storage');
  const asked = ids.as('readonly');
  const placed = output.as('mutable');
  const copied = rows.as('mutable');

  // A workgroup a pose, a thread a vertex.
  const vertices = tgpu.computeFn({
    workgroupSize: [VERTICES],
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
  })(({ wid, lid }) => {
    'use gpu';
    const position = poses.skinnedPosition(lid, meshPool.positionAt(lid), asked.$[wid.x]);
    placed.$[wid.x * VERTICES + lid] = d.vec4f(position, 1);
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
    const [values, both] = await Promise.all([output.read(), rows.read()]);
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
  const { figures, run } = await posing((root) =>
    poses.create(
      root,
      leg,
      { bend, slow, both: [bend, slow], sway, rest },
      { capacity: POSES, layers: { upper: { joints: ['knee'] }, added: { add: true } } },
    ),
  );
  // A line between clips, slowed, with a masked layer fading in
  const along = figures.add('both', 0, { mix: 0.3, speed: 0.7 });
  figures.play(along, 'sway', 0.1, { layer: 'upper', fade: 0.5 });
  // A base blending to another clip under a weighed additive layer
  const blended = figures.add('bend', 0);
  figures.play(blended, 'slow', 0, { layer: 'added', weight: 0.6 });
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
      poses.create(root, { joints: [hip!, { ...knee!, inverseBind: mirrored }] }, { bend }, {
        capacity: POSES,
      }),
    1,
  );
  const id = figures.add('bend', 0);
  const [found] = await run(0.4, id);
  const expected = figures.jointAt(id, 'knee', 0.4);
  expectClose(found!.now, expected);
  expectClose(found!.position, [expected[12]!, expected[13]!, expected[14]!]);
});

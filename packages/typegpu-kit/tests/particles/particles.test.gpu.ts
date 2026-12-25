import * as frames from '../../src/frames.ts';
import * as cameras from '../../src/cameras.ts';
import * as lists from '../../src/lists.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import { Particle } from '../../src/particles/particles.ts';
import * as particles from '../../src/particles/particles.ts';

const STEP = 1 / 60;

/** An 8-bit texture's pixels, four bytes each, in rows of a multiple of 256 bytes. */
async function readPixels(root: TgpuRoot, texture: GPUTexture, width: number, height: number) {
  const readback = root.device.createBuffer({
    size: width * 4 * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const copy = root.device.createCommandEncoder();
  copy.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow: width * 4 }, [
    width,
    height,
  ]);
  root.device.queue.submit([copy.finish()]);
  await readback.mapAsync(GPUMapMode.READ);

  return new Uint8Array(readback.getMappedRange().slice(0));
}

/** How many of a system's particles are alive. */
async function aliveIn(system: particles.Particles) {
  return (await system.pool.read()).filter((p) => p.age < p.life).length;
}

async function setup(capacity: number, settings: NonNullable<particles.Options['settings']> = {}) {
  const root = await gpuRoot();
  const size = { width: 32, height: 32 };
  const screen = targets.create(root, size, { color: { format: 'rgba16float' } });
  screen.fit();
  const into = passes.create(root, { color: screen.color });
  const view = cameras.flat(root, { size, height: 10 });
  view.update(0);

  const system = () =>
    particles.create(root, { camera: view, capacity, step: STEP, dimensions: 2, settings });
  const sparks = system();
  const drawn = into.add(sparks.drawing);
  await into.initAsync();

  /** One frame: queued bursts, `steps` steps, lists and a draw. */
  const frame = (
    steps: number,
    extra?: (encoder: ReturnType<(typeof root)['~unstable']['createCommandEncoder']>) => void,
  ) => {
    const encoder = root.createCommandEncoder();
    const host = frames.manual();
    const batch = host.begin(encoder, 0);
    extra?.(encoder);

    const compute = encoder.beginComputePass();
    sparks.spawn(compute, batch);
    for (let i = 0; i < steps; i++) sparks.step(compute);
    sparks.compact(compute, 0);
    compute.end();

    const pass = encoder.beginRenderPass({ colorAttachments: { view: screen.color.view } });
    drawn.draw(pass);
    pass.end();
    encoder.submit();
    host.settle(batch, 'submitted');
  };

  const living = async () => (await sparks.pool.read()).filter((p) => p.age < p.life);

  return { root, into, system, sparks, frame, living };
}

it('bursts, moves and draws particles on a real device', async () => {
  const { root, sparks, frame, living } = await setup(256, { gravity: [0, -10, 0], drag: 0 });

  sparks.burst({ count: 100, position: [1, 2, 0], velocity: [3, 0, 0], life: 2, variance: 0 });
  frame(30);

  const alive = await living();
  expect(alive).toHaveLength(100);

  // Half a second at 3 units per second, falling under gravity, with no scatter or area.
  for (const particle of alive) {
    expect(particle.age).toBeCloseTo(0.5, 4);
    expect(particle.position.x).toBeCloseTo(2.5, 3);
    expect(particle.position.y).toBeLessThan(2 - 0.5 * 10 * 0.25 + 0.2);
    expect(particle.velocity.y).toBeCloseTo(-5, 3);
  }

  frame(100);
  expect(await living()).toHaveLength(0);
  root.destroy();
});

it('runs born on a burst particle as it is born, spreads an aged one across its life, and counts it in args', async () => {
  const root = await gpuRoot();
  const view = cameras.flat(root, { size: { width: 8, height: 8 }, height: 10 });
  const Mote = particles.schema('Mote', { slot: d.u32 });
  const dust = particles.create(root, {
    camera: view,
    capacity: 256,
    step: STEP,
    particle: Mote,
    born: (mote, slot) => {
      'use gpu';
      let next = Mote(mote);
      next.color = d.vec4f(0, 1, 0, 1);
      next.slot = slot;
      return next;
    },
  });

  dust.burst({ count: 200, position: [0, 0, 0], life: 4, variance: 0, aged: true });

  const encoder = root.createCommandEncoder();
  const host = frames.manual();
  const batch = host.begin(encoder, 0);
  const compute = encoder.beginComputePass();
  dust.spawn(compute, batch);
  dust.compact(compute, 0);
  compute.end();
  encoder.submit();
  host.settle(batch, 'submitted');

  // No step has run, and each mote is already green and knows its slot, at an age somewhere in its
  // four seconds.
  const born = (await dust.pool.read()).slice(0, 200);
  expect(born.every((mote) => mote.color.x === 0 && mote.color.y === 1)).toBe(true);
  expect(born.every((mote, i) => mote.slot === i)).toBe(true);

  const ages = born.map((mote) => mote.age);
  expect(Math.min(...ages)).toBeGreaterThanOrEqual(0);
  expect(Math.max(...ages)).toBeLessThan(4);
  expect(Math.max(...ages) - Math.min(...ages)).toBeGreaterThan(2);

  expect((await dust.args.read())[1]).toBe(200);

  root.destroy();
});

it('runs update once a step with its length, from the first, on fields a burst gives', async () => {
  const root = await gpuRoot();
  const view = cameras.flat(root, { size: { width: 8, height: 8 }, height: 10 });
  const Bubble = particles.schema('Bubble', { grown: d.f32, steps: d.u32 });
  const bubbles = particles.create(root, {
    camera: view,
    capacity: 64,
    step: STEP,
    particle: Bubble,
    update: (bubble, dt) => {
      'use gpu';
      let next = Bubble(bubble);
      next.grown = bubble.grown + dt;
      next.steps = bubble.steps + 1;
      return next;
    },
  });

  bubbles.burst({ count: 4, position: [0, 0, 0], life: 4, fields: { grown: 1 } });
  bubbles.burst({ count: 4, position: [0, 0, 0], life: 4 });

  const frame = (steps: number) => {
    const encoder = root.createCommandEncoder();
    const host = frames.manual();
    const batch = host.begin(encoder, 0);
    const compute = encoder.beginComputePass();
    bubbles.spawn(compute, batch);
    for (let i = 0; i < steps; i++) bubbles.step(compute);
    compute.end();
    encoder.submit();
    host.settle(batch, 'submitted');
  };

  frame(1);
  let pool = (await bubbles.pool.read()).slice(0, 8);
  expect(pool.map((bubble) => bubble.steps)).toEqual([1, 1, 1, 1, 1, 1, 1, 1]);
  for (const [i, bubble] of pool.entries()) {
    expect(bubble.grown).toBeCloseTo((i < 4 ? 1 : 0) + STEP, 6);
  }

  frame(2);
  pool = (await bubbles.pool.read()).slice(0, 8);
  expect(pool.every((bubble) => bubble.steps === 3)).toBe(true);
  expect(pool[7].grown).toBeCloseTo(3 * STEP, 6);

  root.destroy();
});

const white = () => {
  'use gpu';
  return d.vec4f(1);
};

it('fades a soft particle as the depth behind it nears, drops it behind, and keeps it over sky', async () => {
  const root = await gpuRoot();
  const size = { width: 64, height: 64 };
  const screen = targets.create(root, size, {
    color: { format: 'rgba8unorm' },
    depth: { format: 'depth32float', sampled: true },
  });
  screen.fit();
  const soft = { depth: screen.depth, reach: 0.25 };
  // 6.4 pixels a unit, the near plane at z = 1 and the far plane at z = -1
  const flat = cameras.flat(root, { size, height: 10 });
  const smoke = particles.create(root, {
    camera: flat,
    capacity: 3,
    step: STEP,
    blend: 'over',
    shade: white,
    soft,
  });
  const sky = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5, far: Infinity });
  const cloud = particles.create(root, {
    camera: sky,
    capacity: 1,
    step: STEP,
    blend: 'over',
    shade: white,
    soft,
  });
  // The scene lies at z = 0 on the left half and at the near plane on the right
  const seed = passes.create(root, { depth: screen.depth, depthClear: 0.5 });
  const right = seed.add({
    ...passes.fullScreen,
    cutout: (corner: d.Infer<typeof passes.fullScreen.Vertex>) => {
      'use gpu';
      return corner.position.x < 32;
    },
    draw: (pass) => pass.draw(3),
  });
  const empty = passes.create(root, { depth: screen.depth });
  // Without a depth target, only the fade hides a particle behind the scene
  const colour = passes.create(root, { color: screen.color });
  const puffs = colour.add(smoke.drawing);
  const open = colour.add(cloud.drawing);
  await Promise.all([seed.initAsync(), colour.initAsync()]);
  // Size 2 fades over half a unit: in front by more, by half that, and behind
  for (const [x, z] of [
    [-3.5, 0.75],
    [-1.5, 0.25],
    [3, 0.25],
  ] as const) {
    smoke.burst({ count: 1, position: [x, 0, z], size: 2, life: 10, variance: 0 });
  }
  cloud.burst({ count: 1, position: [0, 0, 0], size: 2, life: 10, variance: 0 });

  type Encoder = ReturnType<typeof root.createCommandEncoder>;
  const drawn = async (scene: (encoder: Encoder) => void, drawing: passes.Drawn) => {
    const encoder = root.createCommandEncoder();
    const host = frames.manual();
    const batch = host.begin(encoder, 0);
    const compute = encoder.beginComputePass();
    for (const system of [smoke, cloud]) {
      system.spawn(compute, batch);
      system.compact(compute, 0);
    }
    compute.end();
    scene(encoder);
    colour.record(encoder, drawing);
    encoder.submit();
    host.settle(batch, 'submitted');
    const pixels = await readPixels(root, root.unwrap(screen.color.output), 64, 64);
    return (x: number) => pixels[(x + 32 * 64) * 4];
  };

  const lit = await drawn((encoder) => seed.record(encoder, right), puffs);
  expect(lit(9)).toBe(255);
  expect(lit(22)).toBeCloseTo(128, -0.5);
  expect(lit(51)).toBe(0);
  // Over empty sky, which an infinite far plane puts at an infinite distance
  const clear = await drawn((encoder) => empty.begin(encoder).end(), open);
  expect(clear(32)).toBe(255);
  root.destroy();
});

it('runs died on each particle as its life ends, once, here emitting an ember into another system', async () => {
  const { root, system, frame, living } = await setup(16, { gravity: [0, 0, 0] });
  const embers = system();
  const view = cameras.flat(root, { size: { width: 4, height: 4 }, height: 10 });
  const sparks = particles.create(root, {
    camera: view,
    capacity: 16,
    step: STEP,
    died: (spark: Particle) => {
      'use gpu';
      let ember = Particle(spark);
      ember.age = 0;
      ember.life = 5;
      embers.emit(ember);
    },
  });

  sparks.burst({ count: 5, position: [0, 0, 0], life: 1.5 * STEP, variance: 0 });
  const steps = (count: number) => {
    const encoder = root.createCommandEncoder();
    const host = frames.manual();
    const batch = host.begin(encoder, 0);
    const pass = encoder.beginComputePass();
    sparks.spawn(pass, batch);
    for (let i = 0; i < count; i++) sparks.step(pass);
    pass.end();
    encoder.submit();
    host.settle(batch, 'submitted');
  };

  steps(1);
  expect([await aliveIn(sparks), await aliveIn(embers)]).toEqual([5, 0]);
  steps(1);
  expect([await aliveIn(sparks), await aliveIn(embers)]).toEqual([0, 5]);
  steps(3);
  expect(await aliveIn(embers)).toBe(5);
  frame(0);
  expect(await living()).toHaveLength(0);

  root.destroy();
});

it('rebounds a drop off a plane and pushes a particle out of a sphere along its normal', async () => {
  const root = await gpuRoot();
  const view = cameras.flat(root, { size: { width: 8, height: 8 }, height: 10 });
  const center = d.vec3f(3, 1, 0);
  const ground = particles.collide(
    {
      distance: (p) => {
        'use gpu';
        return std.min(p.y, std.length(p - center) - 1);
      },
    },
    { bounce: 0.6, friction: 0.1 },
  );
  const drops = particles.create(root, {
    camera: view,
    capacity: 2,
    step: STEP,
    update: ground,
    settings: { gravity: [0, 0, 0], drag: 0 },
  });
  // Half a size is 0.1: the drop sinks 0.05 into the plane, the other 0.6 into the sphere
  drops.burst({
    count: 1,
    position: [-3, 0.05, 0],
    velocity: [2, -4, 0],
    size: 0.2,
    life: 9,
    variance: 0,
  });
  drops.burst({ count: 1, position: [3.3, 1.4, 0], size: 0.2, life: 9, variance: 0 });
  const encoder = root.createCommandEncoder();
  const host = frames.manual();
  const batch = host.begin(encoder, 0);
  const compute = encoder.beginComputePass();
  drops.spawn(compute, batch);
  drops.step(compute);
  compute.end();
  encoder.submit();
  host.settle(batch, 'submitted');

  const pool = await drops.pool.read();
  const drop = pool.find((each) => each.position.x < 0)!;
  // Up at 0.6 of its fall, with 0.9 of its sideways speed, from the plane's surface
  expect([...drop.velocity]).toEqual([expect.closeTo(1.8, 5), expect.closeTo(2.4, 5), 0]);
  expect(drop.position.y).toBeCloseTo(0.1 + 2.4 * STEP, 5);
  const inside = pool.find((each) => each.position.x > 0)!;
  // From 0.5 along (0.6, 0.8) from the centre to 1.1 along it
  expect([...inside.position]).toEqual([
    expect.closeTo(3.66, 2),
    expect.closeTo(1.88, 2),
    expect.closeTo(0, 2),
  ]);
  expect([...inside.velocity]).toEqual([0, 0, 0]);
  root.destroy();
});

const solidParticle = (p: d.Infer<typeof Particle>) => {
  'use gpu';
  return d.vec4f(p.color);
};

it('draws overlapping particles in ascending key order, keeping max finite keys before dead slots', async () => {
  const root = await gpuRoot();
  const size = { width: 64, height: 64 };
  const screen = targets.create(root, size, { color: { format: 'rgba8unorm' } });
  screen.fit();
  const flat = cameras.flat(root, { size, height: 10 });
  const colour = passes.create(root, { color: screen.color });
  const flip = root.createUniform(d.f32, 1);
  const cards = particles.create(root, {
    camera: flat,
    capacity: 4,
    step: STEP,
    blend: 'over',
    shade: solidParticle,
    order: (p) => {
      'use gpu';
      const v = cameras.current.$;
      return -std.dot(p.position - v.position, cameras.forwardOf(v)) * flip.$;
    },
  });
  const top = particles.create(root, {
    camera: flat,
    capacity: 2,
    step: STEP,
    blend: 'over',
    shade: solidParticle,
    order: () => {
      'use gpu';
      return 3.4028234663852886e38;
    },
  });
  cards.burst({
    count: 1,
    position: [0, 0, 0.5],
    color: [1, 0, 0, 1],
    size: 4,
    life: 10,
    variance: 0,
  });
  cards.burst({
    count: 1,
    position: [0, 0, -0.5],
    color: [0, 0, 1, 1],
    size: 4,
    life: 10,
    variance: 0,
  });
  const [drawCards, drawTop] = [colour.add(cards.drawing), colour.add(top.drawing)];

  const middle = async (system: particles.Particles, drawn: passes.Drawn) => {
    const enc = root.createCommandEncoder();
    const host = frames.manual();
    const batch = host.begin(enc, 0);
    const cp = enc.beginComputePass();
    system.spawn(cp, batch);
    system.compact(cp, 0);
    cp.end();
    colour.record(enc, drawn);
    enc.submit();
    host.settle(batch, 'submitted');
    const px = await readPixels(root, root.unwrap(screen.color.output), 64, 64);
    const at = (32 + 32 * 64) * 4;
    return [...px.subarray(at, at + 3)];
  };

  expect(await middle(cards, drawCards)).toEqual([255, 0, 0]);
  flip.write(-1);
  expect(await middle(cards, drawCards)).toEqual([0, 0, 255]);
  top.burst({ count: 1, position: [0, 0, 0], color: [1, 0, 0, 1], size: 4, life: 0 });
  await middle(top, drawTop);
  top.burst({ count: 1, position: [0, 0, 0], color: [0, 0, 1, 1], size: 4, life: 10, variance: 0 });
  expect(await middle(top, drawTop)).toEqual([0, 0, 255]);
  root.destroy();
});

it('draws the particles of a list with a look of their own', async () => {
  const root = await gpuRoot();
  const size = { width: 64, height: 4 };
  const screen = targets.create(root, size, { color: { format: 'rgba8unorm' } });
  screen.fit();
  const view = cameras.flat(root, { size, height: 4 });
  view.update(0);
  const Spark = particles.schema('Spark', { kind: d.u32 });
  const sparks = particles.create(root, { capacity: 8, step: STEP, particle: Spark });
  const kinds = lists.create(root, sparks.live(), {
    group: (i) => {
      'use gpu';
      return sparks.particle(i).kind;
    },
    draws: [particles.QUAD, particles.QUAD],
  });
  const into = passes.create(root, { color: screen.color }).pipe(view.inject());
  const drawn = into.add(
    particles.sprites(root, sparks, {
      draws: kinds.groups[1],
      shade: (spark: d.InferGPU<typeof Spark>) => {
        'use gpu';
        return d.vec4f(0, d.f32(spark.kind), 0, 1);
      },
    }),
  );
  for (const kind of [0, 1]) {
    sparks.burst({ count: 1, position: [kind * 40 - 20, 0, 0], size: 4, fields: { kind } });
  }
  frames
    .create(root, (frame) => {
      const compute = frame.encoder.beginComputePass();
      sparks.spawn(compute, frame);
      sparks.compact(compute, 0);
      kinds.compact(compute);
      compute.end();
      into.record(frame, [drawn]);
    })
    .run(0);
  const pixels = await readPixels(root, root.unwrap(screen.color.output), 64, 4);
  const greenAt = (x: number) => pixels[(2 * 64 + x) * 4 + 1];
  expect([greenAt(12), greenAt(52)]).toEqual([0, 255]);
  root.destroy();
});

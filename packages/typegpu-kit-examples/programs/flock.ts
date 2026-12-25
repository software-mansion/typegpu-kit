// Boids: thousands of meshes moved by a compute shader that reads its neighbours (flock, crowd, swarm).
import {
  cameras,
  clock,
  grid,
  instances,
  lighting,
  meshPool,
  passes,
  pipelines,
  targets,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

const COUNT = 4096;
const SIGHT = 1.5;
const STEP = 1 / 60;
const HALF = d.vec3f(14, 7, 14);

const Boid = instances.define('Boid', {
  device: { velocity: d.vec3f },
  transform: 'device',
});
const Seen = d.struct({ position: d.vec3f, velocity: d.vec3f });
const Settings = d.struct({ align: d.f32, cohere: d.f32, separate: d.f32, speed: d.f32 });

/** From -1 to 1. */
const random = () => Math.random() * 2 - 1;

export async function createScene(root: TgpuRoot, surface: Surface) {
  const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: 40, pitch: 0.4 });
  const light = lighting.create(root);
  const pool = meshPool.create(root, { capacity: 1 });
  const dart = pool.add(meshes.box({ width: 0.12, height: 0.12, depth: 0.5 }));
  const boids = instances.create(root, pool, { kind: Boid, capacity: COUNT });
  for (let i = 0; i < COUNT; i++) {
    boids.add(dart, {
      position: [random() * HALF.x, random() * HALF.y, random() * HALF.z],
      velocity: [random() * 3, random(), random() * 3],
      color: [0.3 + 0.3 * random(), 0.6, 0.9],
    });
  }

  const boid = boids.gpu;
  const cells = grid.create(root, {
    ...boids.live(),
    low: d.vec3f(-14, -7, -14),
    size: d.vec3f(28, 14, 28),
    sight: SIGHT,
    item: Seen,
    position: boid.position,
    itemOf: (i: number) => {
      'use gpu';
      return Seen({ position: boid.position(i), velocity: boid.velocity(i) });
    },
  });

  const settings = root.createUniform(Settings, { align: 2, cohere: 1.2, separate: 5, speed: 5 });
  const steer = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= boid.span() || !boid.alive(i)) {
      return;
    }
    const position = boid.position(i);
    randf.seed4(d.vec4f(position, d.f32(i)));
    let heading = d.vec3f();
    let center = d.vec3f();
    let away = d.vec3f();
    let seen = d.f32(0);
    const walk = cells.walk(position);
    for (let r = d.u32(0); r < grid.RANGES; r++) {
      const range = cells.range(walk, r);
      for (let j = d.u32(0); j < range.count; j++) {
        const other = cells.neighbour(range, j);
        const offset = position - other.position;
        const distance = std.length(offset);
        if (distance < SIGHT) {
          heading += other.velocity;
          center += other.position;
          away += offset * std.max(1 - distance / (SIGHT * 0.4), 0);
          seen += 1;
        }
      }
    }
    const old = boid.velocity(i);
    let velocity = old + (heading / seen - old) * (settings.$.align * STEP);
    velocity += (center / seen - position) * (settings.$.cohere * STEP);
    velocity += away * (settings.$.separate * STEP);
    // Turn back at the walls
    const over = std.max(std.abs(position) - HALF * 0.9, d.vec3f());
    velocity -= std.sign(position) * over * (8 * STEP);
    velocity = std.normalize(velocity) * settings.$.speed;

    const row = boid.device.$[i];
    row.velocity = d.vec3f(velocity);
    row.position = position + velocity * STEP;
    row.rotation = instances.toward(std.normalize(velocity));
  });
  const steering = root.createComputePipeline({ compute: steer });

  const screen = targets.create(root, surface, {
    color: { format: surface.format, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
  });
  const scene = passes
    .create(root, { color: screen.color, resolve: surface, depth: screen.depth, camera: view })
    .beneath(light.inject());
  const shown = scene.add(boids.renderer());
  await pipelines.compile([cells, steering, scene]);

  const sim = clock.fixedStep({ step: STEP });
  return {
    view,
    frame(frame: Frame) {
      view.update(frame.dt);
      screen.fit();
      boids.flush();
      const compute = frame.encoder.beginComputePass();
      for (let steps = sim.update(frame.dt); steps > 0; steps--) {
        cells.sort(compute);
        compute.setPipeline(steering);
        compute.dispatchWorkgroups(Math.ceil(boids.span / 64));
      }
      compute.end();
      scene.record(frame, shown);
    },
    destroy() {
      for (const made of [scene, cells, boids, pool, light, screen]) made.destroy();
    },
  };
}

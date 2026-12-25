// Fireworks: bursts of GPU particles that fall, bounce off the ground and pull light trails.
import {
  bloom,
  cameras,
  clock,
  finish,
  Particle,
  particles,
  passes,
  pipelines,
  targets,
  trails,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

const COUNT = 2048;

/** Keeps sparks above the ground: `distance` is any signed distance function, negative inside. */
const bounce = particles.collide(
  {
    distance: (p: d.v3f) => {
      'use gpu';
      return p.y;
    },
  },
  { bounce: 0.6, friction: 0.05 },
);

/** Premultiplied colour, added to what is behind; it fades over the particle's life. */
const shade = (spark: Particle, local: d.v2f) => {
  'use gpu';
  const disc = std.saturate(1 - std.length(local));
  return d.vec4f(spark.color.rgb * (disc * (1 - spark.age / spark.life)), 0);
};

export async function createScene(root: TgpuRoot, surface: Surface) {
  const view = cameras.orbit(root, { size: surface, target: [0, 2, 0], distance: 10, pitch: 0.2 });
  const sim = clock.fixedStep({ step: 1 / 60 });

  const tails = trails.create(root, {
    capacity: COUNT,
    length: 12,
    settings: { width: 0.03, color: [1.2, 0.5, 0.15, 1] },
  });
  const sparks = particles.create(root, {
    capacity: COUNT,
    step: sim.step,
    settings: { gravity: [0, -9.8, 0], drag: 0.4 },
    born: (spark, slot) => {
      'use gpu';
      tails.reset(slot);
      return Particle(spark);
    },
    update: (spark, _dt, slot) => {
      'use gpu';
      const next = bounce(spark);
      tails.push(slot, next.position);
      return next;
    },
    shade,
  });

  const screen = targets.create(root, surface, { hdr: { format: 'rgba16float', sampled: true } });
  const scene = passes.create(root, {
    color: screen.hdr,
    camera: view,
    clearColor: [0.004, 0.005, 0.012, 1],
  });
  const drawn = [scene.add(tails.drawing), scene.add(sparks.drawing)];
  const glow = bloom.create(root, { source: screen.hdr });
  const final = finish.create(root, { format: surface.format, source: screen.hdr, glow });
  await pipelines.compile([sparks, scene, glow, final]);

  let next = 0;
  return {
    view,
    /** Queues a burst, such as from a click or a hit. */
    explode(position: readonly [number, number, number]) {
      sparks.burst({
        count: 200,
        position,
        velocity: [0, 3, 0],
        scatter: 5,
        color: [6, 2.4, 0.6, 1],
        size: 0.08,
        life: 2.5,
      });
    },
    frame(frame: Frame) {
      if (frame.time >= next) {
        this.explode([Math.sin(frame.time * 3) * 3, 3, Math.cos(frame.time * 2) * 2]);
        next = frame.time + 1;
      }
      view.update(frame.dt);
      screen.fit();
      const compute = frame.encoder.beginComputePass();
      sparks.spawn(compute, frame);
      for (let steps = sim.update(frame.dt); steps > 0; steps--) sparks.step(compute);
      sparks.compact(compute, sim.ahead);
      compute.end();
      scene.record(frame, drawn);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
    destroy() {
      for (const made of [scene, glow, sparks, tails, screen]) made.destroy();
    },
  };
}

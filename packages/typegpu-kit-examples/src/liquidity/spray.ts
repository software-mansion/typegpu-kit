import { type Frame, Particle, particles, readback } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { BACK } from './bulk.ts';
import type { Skin } from './skin.ts';
import { DEPTH, FLARE, gridAt, landAt, type StageView, WIDTH } from './stage.ts';
import { STEP, type Water } from './water.ts';

const CAPACITY = 6000;
/** Workgroups of 64 that try a column of the rim or a spot of the land for a drop, each step. */
const GROUPS = 3;
const GRAVITY = 9;
/** Steps of a side of the square a thread of the gauge adds up. */
const PATCH = 16;
/** Parts of a cell's depth the gauge counts in. */
const PARTS = 64;
/** Parts of a unit of height it reads the level in. */
const FINE = 1024;
/** Litres in a cubic unit of water. */
const LITRES = 42_000;

/** Drops thrown up where water breaks, and the gauge that adds up all the water there is. */
export function createSpray(
  root: TgpuRoot,
  stage: StageView,
  skin: Skin,
  water: Water,
  size: { columns: number; rows: number },
) {
  const { columns, rows } = size;
  const { uniform } = stage;
  const flux = water.flux.createView(d.texture2d(d.f32));
  const depth = water.depth.createView(d.texture2d(d.f32), { sampleType: 'unfilterable-float' });
  const rate = root.createUniform(d.struct({ seed: d.f32, rain: d.f32 }));
  const counts = readback.counters(root, ['water', 'leaving', 'level'], { per: 'frame', hz: 12 });

  const drops = particles.create(root, {
    capacity: CAPACITY,
    step: STEP,
    camera: stage.camera,
    settings: { gravity: [0, -GRAVITY, 0], drag: 0.35 },
    blend: 'over',
    label: 'spray',
    // They end where they fall
    update: (drop) => {
      'use gpu';
      const next = Particle(drop);
      const at = drop.position;
      const uv = gridAt(at.x, at.z);
      if (at.z < -0.1 && uv.y < 1 && drop.velocity.y < 0) {
        const field = skin.fieldAt(uv);
        if (at.y < field.x + field.y) {
          next.life = 0;
        }
      }
      return next;
    },
    // Streaks along their way
    place: (drop, corner) => {
      'use gpu';
      const speed = std.length(drop.velocity.xy);
      const along = d.vec2f(drop.velocity.xy) / std.max(speed, 0.01);
      const across = d.vec2f(-along.y, along.x);
      const long = drop.size * (0.5 + std.min(speed * speed * 0.055, 3.4));
      const off = along * corner.y * long + across * corner.x * drop.size * 0.42;
      return drop.position + d.vec3f(off, 0);
    },
    shade: (drop, local) => {
      'use gpu';
      const disc = std.smoothstep(1, 0.45, std.length(local));
      const left = std.saturate((1 - drop.age / drop.life) * 3);
      const bright = 0.75 + 0.6 * std.smoothstep(0.5, 0, std.length(local - d.vec2f(-0.2, 0.3)));
      const alpha = disc * left * drop.color.w;
      return d.vec4f(drop.color.xyz * bright * alpha, alpha);
    },
  });

  const toss = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    randf.seed3(d.vec3f(d.f32(gid.x), rate.$.seed, 3.7));
    const spin = d.vec3f(randf.sample(), randf.sample(), randf.sample()) * 2 - 1;
    const uv = d.vec2f(randf.sample(), randf.sample());
    const small = randf.sample();
    if (gid.x % 2 === 0) {
      // Over the rim
      const column = d.i32(uv.x * columns);
      const out = std.textureLoad(flux.$, d.vec2i(column, 0), 0).z;
      if (out < 0.16 || uv.y > out * 0.45) {
        return;
      }
      const field = skin.load(d.vec2i(column, 0));
      const x = (uv.x - 0.5) * WIDTH;
      drops.emit(
        Particle({
          position: d.vec3f(x, field.x + field.y * (0.5 + 0.5 * small), 0.05),
          age: 0,
          velocity: d.vec3f(spin.x * 1.1, 0.6 + spin.y * 1.4, 0.8 + out * (0.4 + small)),
          life: 0.7 + small * 0.8,
          color: d.vec4f(0.7, 0.93, 1, 0.75),
          size: 0.025 + small * small * 0.07,
          seed: small,
        }),
      );
      return;
    }
    if (small < rate.$.rain * 0.5) {
      const cloud = landAt(uv);
      drops.emit(
        Particle({
          position: d.vec3f(cloud.x, 6 + spin.y, cloud.y),
          age: 0,
          velocity: d.vec3f(-0.6, -7, 0),
          life: 0.75,
          color: d.vec4f(0.5, 0.75, 0.9, 0.4),
          size: 0.045,
          seed: small,
        }),
      );
      return;
    }
    const at = d.vec2f(uv.x, uv.y * uv.y);
    const look = skin.skinAt(at);
    if (look.x < 0.34 || look.z < 1.1) {
      return;
    }
    const field = skin.fieldAt(at);
    const spot = landAt(at);
    drops.emit(
      Particle({
        position: d.vec3f(spot.x, field.x + field.y + 0.02, spot.y),
        age: 0,
        velocity: d.vec3f(field.z * 0.5 + spin.x * 0.6, 0.7 + small * 1.7, -field.w * 0.4),
        life: 0.35 + small * 0.4,
        color: d.vec4f(0.8, 0.96, 1, 0.6),
        size: 0.02 + small * 0.04,
        seed: small,
      }),
    );
  });

  const sums = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    let sum = d.f32(0);
    let out = d.f32(0);
    const from = d.vec2i(gid.xy) * PATCH;
    for (let y = 0; y < PATCH; y++) {
      for (let x = 0; x < PATCH; x++) {
        const at = from + d.vec2i(x, y);
        if (at.x < columns && at.y < rows) {
          sum += std.textureLoad(depth.$, at, 0).x;
          if (at.y === 0) {
            out += std.textureLoad(flux.$, at, 0).z;
          }
        }
      }
    }
    // How high the lake stands where the whale is
    const spot = d.vec2i(
      d.i32((uniform.$.whale.x / WIDTH + 0.5) * columns),
      d.i32((BACK / DEPTH) * rows),
    );
    const field = skin.load(spot);
    const own = std.all(std.eq(spot / PATCH, d.vec2i(gid.xy)));
    counts.add.level(d.u32(std.select(d.f32(0), std.max(field.x + field.y, 0), own) * FINE));
    counts.add.water(d.u32(sum * PARTS));
    counts.add.leaving(d.u32(out * PARTS));
  });
  const tossing = root.createComputePipeline({ compute: toss });
  const adding = root.createComputePipeline({ compute: sums });
  const cell = WIDTH / columns;

  return {
    drops,
    /**
     * What was last measured: litres on the relief, the flow over the rim in cubic units a second,
     * and the height of the water where the whale lies.
     */
    read() {
      const { latest } = counts;
      if (!latest) return { litres: 0, leaving: 0, level: 0 };
      return {
        litres: (latest.water / PARTS) * cell * cell * LITRES,
        leaving: (latest.leaving / PARTS) * cell,
        level: latest.level / FINE,
      };
    },
    /** Spouts from the whale's back. */
    spout(steps: number) {
      const { whaleX, whaleUp } = stage.state;
      if (whaleUp <= 0 || steps === 0) return;
      drops.burst({
        count: steps * 26,
        position: [(whaleX - 1.15) * (1 + BACK * FLARE), whaleUp + 1.02, -BACK],
        area: [0.05, 0.02, 0.05],
        velocity: [0, 6.6, 0.2],
        scatter: [1, 3, 0.8],
        life: 1.35,
        size: 0.055,
        variance: 0.4,
        color: [0.85, 0.97, 1, 0.75],
      });
    },
    /** What is poured at a grid x and distance from the glass, falling in from above. */
    fall(x: number, z: number, steps: number) {
      if (steps === 0) return;
      drops.burst({
        count: steps * 18,
        position: [x * (1 + z * FLARE), 5.2, -z],
        area: [0.2, 0.7, 0.2],
        velocity: [0, -7, 0],
        scatter: [0.2, 1, 0.2],
        life: 1.2,
        size: 0.045,
        variance: 0.6,
        color: [0.5, 0.9, 1, 0.5],
      });
    },
    /** Throws up what `steps` steps of the water do. */
    toss(pass: TgpuComputePass, steps: number, time: number, rain: number) {
      rate.write({ seed: time % 97, rain });
      tossing.with(pass).dispatchWorkgroups(steps * GROUPS);
    },
    step(pass: TgpuComputePass) {
      drops.step(pass);
    },
    finish(pass: TgpuComputePass, frame: Frame, ahead: number) {
      adding
        .with(pass)
        .dispatchWorkgroups(Math.ceil(columns / PATCH / 8), Math.ceil(rows / PATCH / 8));
      drops.spawn(pass, frame);
      drops.compact(pass, ahead);
    },
    capture: (frame: Frame) => counts.capture(frame),
  };
}

export type Spray = ReturnType<typeof createSpray>;

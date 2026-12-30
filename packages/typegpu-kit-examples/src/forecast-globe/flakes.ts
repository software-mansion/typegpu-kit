import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Model } from './model.ts';
import { INNER, PART } from './parts.ts';
import type { Builder } from './shapes.ts';

const GROUP = 64;
/** Cells along a side of the height map the flakes land on, over the globe's width. */
const CELLS = 160;
/** How far inside the glass a flake stays. */
const WALL = INNER - 0.035;

const Flake = d.struct({
  position: d.vec3f,
  /** 1 while it lies still. */
  resting: d.f32,
  velocity: d.vec3f,
  size: d.f32,
});

export const Flow = d.struct({
  /** Down, in the globe. */
  down: d.vec3f,
  dt: d.f32,
  /** The pull of the globe's own motion on the liquid. */
  drag: d.vec3f,
  whirl: d.f32,
  time: d.f32,
  spin: d.f32,
  fall: d.f32,
  rain: d.f32,
  /** Share of the flakes there are, and height of the water. */
  shown: d.f32,
  level: d.f32,
});
export type FlowValues = d.InferInput<typeof Flow>;

const FlakePoint = d.struct({ position: d.vec4f, local: d.vec2f, size: d.vec2f, fresh: d.f32 });

/** Rasterises what faces up between two vertices of the model into heights over the globe's floor. */
function heightsOf(build: Builder, first: number, end: number) {
  const heights = new Float32Array(CELLS * CELLS).fill(-0.9);
  const toCell = (v: number) => ((v + 1) / 2) * CELLS - 0.5;
  for (let i = first; i < end; i += 3) {
    const [a, b, c] = [build.positionOf(i), build.positionOf(i + 1), build.positionOf(i + 2)];
    const [ax, az, bx, bz, cx, cz] = [a[0], a[2], b[0], b[2], c[0], c[2]].map(toCell) as [
      number,
      number,
      number,
      number,
      number,
      number,
    ];
    const area = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
    // Counter-clockwise from above is negative here, since z runs towards the eye
    if (area > -1e-6) continue;
    for (
      let z = Math.max(0, Math.ceil(Math.min(az, bz, cz)));
      z <= Math.min(CELLS - 1, Math.max(az, bz, cz));
      z++
    ) {
      for (
        let x = Math.max(0, Math.ceil(Math.min(ax, bx, cx)));
        x <= Math.min(CELLS - 1, Math.max(ax, bx, cx));
        x++
      ) {
        const u = ((bx - x) * (cz - z) - (cx - x) * (bz - z)) / area;
        const v = ((cx - x) * (az - z) - (ax - x) * (cz - z)) / area;
        if (u < 0 || v < 0 || u + v > 1) continue;
        const height = u * a[1] + v * b[1] + (1 - u - v) * c[1];
        const cell = z * CELLS + x;
        heights[cell] = Math.max(heights[cell]!, height);
      }
    }
  }
  return heights;
}

/**
 * Snow and rain in the globe, stepped on the GPU. The liquid carries the flakes when it is stirred;
 * as it calms they sink, land on roofs and hills and lie there until the next shake.
 */
export function createFlakes(
  root: TgpuRoot,
  model: Model,
  options: { build: Builder; first: number; end: number; count: number },
) {
  const { count } = options;
  const flakes = root.createMutable(d.arrayOf(Flake, count));
  const drawn = flakes.buffer.as('readonly');
  const heights = root.createReadonly(
    d.arrayOf(d.f32, CELLS * CELLS),
    Array.from(heightsOf(options.build, options.first, options.end)),
  );
  const flow = root.createUniform(Flow);

  const floorAt = (at: d.v2f) => {
    'use gpu';
    const cell = d.vec2u(std.clamp((at + 1) * (CELLS / 2), d.vec2f(), d.vec2f(CELLS - 1)));
    return heights.$[cell.y * CELLS + cell.x];
  };

  const scatter = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    randf.seed2(d.vec2f(d.f32(gid.x), 7));
    const size = 0.008 + 0.0135 * randf.sample() ** 4;
    const position = randf.inUnitSphere() * WALL;
    flakes.$[gid.x] = Flake({ position, resting: 0, velocity: d.vec3f(), size });
  });

  const step = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    const w = Flow(flow.$);
    randf.seed2(d.vec2f(d.f32(gid.x), std.fract(w.time * 0.137) * 91));
    const flake = Flake(flakes.$[gid.x]);
    let position = d.vec3f(flake.position);
    let velocity = d.vec3f(flake.velocity);
    let resting = flake.resting;

    // The liquid turns as one about the axis, with rolls and eddies in it
    const around = d.vec3f(position.z, 0, -position.x) * (6.2 * w.spin);
    const eddy = d.vec3f(
      std.sin(position.y * 6.1 + w.time * 5.3) + std.sin(position.z * 11 - w.time * 7),
      std.sin(position.x * 5.3 + w.time * 6.1) + std.sin(position.z * 7.7 + w.time * 4.1),
      std.sin(position.x * 6.7 - w.time * 5.7) + std.sin(position.y * 9.1 + w.time * 6.3),
    );
    const flutter =
      d.vec3f(std.sin(w.time * 1.9 + d.f32(gid.x)), 0, std.cos(w.time * 1.6 + d.f32(gid.x) * 1.7)) *
      (0.05 * (1 - w.rain));
    const stirred = std.saturate(w.whirl);
    const liquid = (around + eddy * 1.15) * stirred * stirred + w.drag * stirred;
    const heavy = w.fall * std.mix(0.6 + flake.size * 45, 1, w.rain);

    if (resting > 0.5 && stirred < 0.2) {
      velocity = d.vec3f();
      // Rain runs off at once; snow lies a while, then falls again
      const again = std.select(0.09, d.f32(40), w.rain > 0.5) * w.dt;
      if (randf.sample() < again) {
        const top = randf.inUnitCircle() * 0.82;
        position = d.vec3f(top.x, std.sqrt(std.max(0.8 - std.dot(top, top), 0)), top.y);
        velocity = w.down * heavy;
        resting = 0;
      }
    } else {
      resting = 0;
      const target = liquid + flutter + w.down * heavy * (1 - stirred * 0.8);
      velocity = std.mix(target, velocity, std.exp(-w.dt * 7));
      position += velocity * w.dt;
      const out = std.length(position);
      // Each has a wall of its own, so they fill the globe instead of lining it
      const wall = WALL * (0.72 + 0.28 * std.fract(d.f32(gid.x) * 0.618));
      if (out > wall) {
        position *= wall / out;
      }
      const floor = std.max(floorAt(position.xz), w.level) + flake.size * 0.55;
      if (position.y < floor) {
        position.y = floor;
        velocity.y = std.abs(velocity.y) * 0.3;
        if (stirred < 0.24) {
          resting = 1;
        }
      }
    }
    flakes.$[gid.x] = Flake({ position, resting, velocity, size: flake.size });
  });

  const scattering = root.createComputePipeline({ compute: scatter });
  const stepping = root.createComputePipeline({ compute: step });
  const { parts } = model;
  let scattered = false;

  const drawing = passes.drawing({
    label: 'flakes',
    Vertex: FlakePoint,
    draw: (pass) => pass.draw(4, count),
    primitive: { topology: 'triangle-strip' },
    alphaToCoverage: true,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const flake = Flake(drawn.$[instanceIndex]);
      const matrix = parts.$[PART.town];
      const eye = cameras.current.$;
      const world = (matrix * d.vec4f(flake.position, 1)).xyz;
      const shown = d.f32(instanceIndex) < flow.$.shown * count;
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;

      // Rain is drawn out along the way it falls, as seen from the eye
      const motion = (matrix * d.vec4f(flake.velocity, 0)).xyz;
      const seen = d.vec2f(std.dot(motion, eye.right), std.dot(motion, eye.up));
      const speed = std.length(seen);
      const streak =
        std.min(speed * std.mix(0.006, 0.03, flow.$.rain), std.mix(0.04, 0.075, flow.$.rain)) *
        (1 - flake.resting);
      const along = std.select(d.vec2f(0, 1), seen / std.max(speed, 1e-4), speed > 1e-3);
      const size =
        std.select(
          d.vec2f(),
          d.vec2f(flake.size * std.mix(1, 0.2, flow.$.rain), flake.size + streak) + 0.0025,
          shown,
        ) * std.min(std.length(world - eye.position) / 3.4, 1);
      const offset = d.vec2f(along.y, -along.x) * (corner.x * size.x) + along * (corner.y * size.y);
      return FlakePoint({
        position: cameras.toClip(world + eye.right * offset.x + eye.up * offset.y),
        local: corner * size,
        size,
        fresh: std.step(0.5, model.takenAt(world)),
      });
    },
    pixelOf: (point) => {
      'use gpu';
      // A capsule of paper
      const run = std.max(point.size.y - point.size.x, 0);
      const near = d.vec2f(point.local.x, point.local.y - std.clamp(point.local.y, -run, run));
      const off = std.length(near) - point.size.x;
      const pixel = std.max(std.fwidth(off), 1e-5);
      return d.vec4f(1, 0, point.fresh, std.saturate(-off / pixel));
    },
  });

  return {
    drawing,
    /** Steps the flakes by `values.dt` seconds, after scattering them the first time. */
    step(pass: TgpuComputePass, values: FlowValues) {
      flow.write(values);
      if (!scattered) {
        pass.setPipeline(scattering);
        pass.dispatchWorkgroups(Math.ceil(count / GROUP));
        scattered = true;
      }
      pass.setPipeline(stepping);
      pass.dispatchWorkgroups(Math.ceil(count / GROUP));
    },
  };
}

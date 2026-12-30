import { cameras, passes, pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { windAt } from './air.ts';
import type { Fleet } from './canopy.ts';
import { heightAt } from './ground.ts';
import { SUN, SUNLIGHT } from './light.ts';

const COUNT = 1536;
const WORKGROUP = 64;
/** The box of air round the view that they float in. One that leaves it comes back in opposite. */
const BOX = d.vec3f(78, 46, 62);
/** Seconds of flight that a streak shows. */
const TRAIL = 0.055;

const Seed = d.struct({ at: d.vec3f, size: d.f32, speed: d.vec3f, seed: d.f32 });
const Blowing = d.struct({ centre: d.vec3f, dt: d.f32 });
const Mote = d.struct({ position: d.vec4f, across: d.vec2f, light: d.f32 });

/** Thistledown in the evening sun, which shows the wind and every gust of the pointer. */
export function createSeeds(root: TgpuRoot, fleet: Fleet) {
  const buffer = root.createBuffer(d.arrayOf(Seed, COUNT)).$usage('storage');
  const seeds = buffer.as('mutable');
  const seen = buffer.as('readonly');
  const blowing = root.createUniform(Blowing);
  const { air } = fleet;

  const blow = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [WORKGROUP],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const seed = Seed(seeds.$[gid.x]);
      const centre = blowing.$.centre;
      const dt = blowing.$.dt;
      if (seed.size === 0) {
        randf.seed(d.f32(gid.x) * 0.317 + 0.1);
        seed.at = centre + (d.vec3f(randf.sample(), randf.sample(), randf.sample()) - 0.5) * BOX;
        seed.size = 0.025 + 0.035 * randf.sample() * randf.sample();
        seed.seed = randf.sample();
      }
      const own = d.vec3f(
        std.sin(air.$.time * 1.3 + seed.seed * 40),
        std.sin(air.$.time * 0.9 + seed.seed * 90) - 0.5,
        std.cos(air.$.time * 1.1 + seed.seed * 60),
      );
      const wind = windAt(air.$, seed.at) + own * 0.35;
      seed.speed += (wind - seed.speed) * (1 - std.exp(-5 * dt));
      seed.at += seed.speed * dt;
      seed.at = centre + (std.fract((seed.at - centre) / BOX + 0.5) - 0.5) * BOX;
      seed.at.y = std.max(seed.at.y, heightAt(seed.at.x, seed.at.z) + 0.3);
      seeds.$[gid.x] = Seed(seed);
    }),
  });

  const drawing = passes.drawing({
    label: 'thistledown',
    Vertex: Mote,
    blend: pipelines.blend.add,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const seed = seen.$[instanceIndex];
      const view = cameras.current.$;
      const corner = d.vec2f(d.f32(vertexIndex & 1) * 2 - 1, d.f32(vertexIndex >>> 1) * 2 - 1);
      const toward = view.position - seed.at;
      const far = std.length(toward);
      const flat = d.vec2f(std.dot(seed.speed, view.right), std.dot(seed.speed, view.up)) * TRAIL;
      const long = std.length(flat);
      const ahead = std.select(d.vec2f(1, 0), flat / std.max(long, 1e-4), long > 1e-3);
      const size = std.max(seed.size, far * 0.0011);
      const plane =
        ahead * (corner.x * (size + long * 0.5)) + d.vec2f(-ahead.y, ahead.x) * (corner.y * size);
      const at = seed.at + view.right * plane.x + view.up * plane.y;
      const facing = std.pow(std.saturate(std.dot(toward / far, SUN) * -1), 3);
      const shown = std.smoothstep(9, 22, far) * std.smoothstep(75, 40, far);
      const thin = seed.size / size;
      return Mote({
        position: cameras.toClip(at),
        across: corner,
        light: (0.16 + facing * 0.7) * shown * thin * thin * (size / (size + long * 0.3)),
      });
    },
    pixelOf: ({ across, light }) => {
      'use gpu';
      const soft = std.saturate(1 - std.dot(across, across));
      return d.vec4f(SUNLIGHT * (soft * soft * light), 0);
    },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, COUNT),
  });

  return {
    drawing,
    /** Carries them on by `dt` seconds, round `centre`. */
    update(pass: TgpuComputePass, centre: ArrayLike<number>, dt: number) {
      blowing.write({ centre: d.vec3f(centre[0]!, centre[1]!, centre[2]!), dt });
      blow.with(pass).dispatchWorkgroups(COUNT / WORKGROUP);
    },
  };
}

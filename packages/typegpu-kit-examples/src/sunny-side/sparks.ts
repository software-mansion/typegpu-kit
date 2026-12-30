import { randf } from '@typegpu/noise';
import { cameras } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { ALTITUDE, type Atmosphere } from './atmosphere.ts';
import { Shot, sunSine } from './shot.ts';
import { OUTLINE } from './white.ts';

const COUNT = 110;
/** Seconds a droplet flies, and how hard the pan pulls it back. */
const LIFE = 0.75;
const PULL = 2.6;

const flight = (index: number, life: number, turn: number, spread: number) => {
  'use gpu';
  randf.seed2(d.vec2f(index, turn));
  const angle = randf.sample() * 2 * Math.PI;
  const out = d.vec2f(std.cos(angle), std.sin(angle));
  const from = (OUTLINE.middle + out * (OUTLINE.radius * (0.86 + randf.sample() * 0.2))) * spread;
  const lean = out * (randf.sample() * 0.4 - 0.08);
  const up = 0.35 + randf.sample() ** 3 * 0.95;
  const t = life * LIFE;
  const place = from + lean * t;
  return d.vec3f(place.x, 0.02 + up * t - PULL * 0.5 * t * t, place.y);
};

/**
 * Oil that spits out from under the crust, each droplet on an arc that its number and the time
 * decide, drawn as a streak from where it was a moment ago.
 */
export function createSparks(
  root: TgpuRoot,
  options: {
    camera: cameras.View;
    format: GPUTextureFormat;
    shot: TgpuUniform<typeof Shot>;
    air: Atmosphere;
  },
) {
  const { camera, format, shot, air } = options;

  const vertex = tgpu.vertexFn({
    in: { corner: d.builtin.vertexIndex, index: d.builtin.instanceIndex },
    out: { position: d.builtin.position, at: d.vec2f, light: d.vec3f },
  })(({ corner, index }) => {
    'use gpu';
    const k = d.f32(index);
    randf.seed(k + 0.5);
    const wait = 1.2 + randf.sample() * 3.4;
    const clock = shot.$.time / wait + randf.sample();
    const turn = std.floor(clock);
    const life = (std.fract(clock) * wait) / LIFE;
    // None from an empty pan
    const fries = shot.$.spread > 0 && std.length(shot.$.carried.xyz) < 0.01;
    const on = fries && life < 1 && k < COUNT * shot.$.spit;
    const now = flight(k, life, turn, shot.$.spread);
    const before = flight(k, std.max(0, life - 0.045), turn, shot.$.spread);
    const view = cameras.current.$;
    const a = view.viewProjection * d.vec4f(now, 1);
    const b = view.viewProjection * d.vec4f(before, 1);
    const side = d.f32(corner & 1) * 2 - 1;
    const end = d.f32(corner >>> 1);
    const along = std.normalize(a.xy / a.w - b.xy / b.w + d.vec2f(1e-5, 0));
    const middle = std.mix(b, a, end);
    const size = 0.0062 * (0.6 + randf.sample() * 0.8);
    const offset = d.vec2f(-along.y, along.x) * side * size + along * (end * 2 - 1) * size;
    // Sunlit once clear of the crust, and faintly lit by the pan before
    const sun = air.sunlight(ALTITUDE, sunSine(shot.$.sun, now.y, std.length(now.xz)));
    const light = (sun * 26 + d.vec3f(0.5, 0.17, 0.03)) * (1 - life * life);
    const hidden = std.select(d.f32(0), d.f32(1), on && now.y > 0);
    return {
      position: d.vec4f(middle.xy + offset * middle.w * hidden, middle.zw),
      at: d.vec2f(side, end * 2 - 1),
      light: light * hidden,
    };
  });

  const fragment = tgpu.fragmentFn({ in: { at: d.vec2f, light: d.vec3f }, out: d.vec4f })(({
    at,
    light,
  }) => {
    'use gpu';
    const edge = std.saturate(1 - at.x * at.x) * std.saturate(1 - at.y ** 4);
    return d.vec4f(light * (edge * edge * edge), 0);
  });

  const add = { operation: 'add', srcFactor: 'one', dstFactor: 'one' } as const;
  const pipeline = root.pipe(camera.inject()).createRenderPipeline({
    vertex,
    fragment,
    primitive: { topology: 'triangle-strip' },
    targets: { format, blend: { color: add, alpha: add } },
  });

  return {
    draw(pass: TgpuRenderCommands) {
      pass.setPipeline(pipeline);
      pass.draw(4, COUNT);
    },
  };
}

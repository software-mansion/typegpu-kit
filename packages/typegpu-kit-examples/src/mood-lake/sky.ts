import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { ink, painted } from './light.ts';
import { DROPS, FALLING, phaseOf, scatter, type Rain } from './rain.ts';
import { FACES, type Faces } from './relief.ts';
import { cloud, drop } from './shapes.ts';
import { createToy, Stand } from './toys.ts';
import type { Water } from './water.ts';

export const Weatherman = d.struct({
  /** The cloud's belly in the world, and half its width. */
  cloud: d.vec4f,
  /** Its squash across and up, how it leans, and how dark it is. */
  shape: d.vec4f,
  /** The rainbow's middle on the table, half its width, and how much of it stands. */
  rainbow: d.vec4f,
});

const BANDS = ['#ff4d4d', '#ff9a2e', '#ffd93b', '#4fcf6b', '#3f9bff', '#a066f0'].map(ink);
const ARC = { steps: 72, thick: 0.2, deep: 0.07, height: 0.66 };

const Bow = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  band: d.f32,
});

/** The cloud, the rain that falls from it and the rainbow after it. */
export function createSky(root: TgpuRoot, options: { rain: Rain; faces: Faces; water: Water }) {
  const { rain, faces, water } = options;
  const weather = root.createUniform(Weatherman);

  const cloudToy = createToy(root, {
    label: 'cloud',
    shape: cloud(),
    count: 1,
    stand: (_i) => {
      'use gpu';
      const sky = weather.$;
      return Stand({
        position: sky.cloud.xyz,
        size: d.vec3f(sky.shape.x, sky.shape.y, sky.shape.x) * sky.cloud.w,
        forward: d.vec3f(sky.shape.z * 0.4, 0, 1),
        up: d.vec3f(sky.shape.z, 1, 0.1),
        tint: std.mix(d.vec3f(0.98, 0.98, 1), d.vec3f(0.5, 0.58, 0.76), sky.shape.w),
      });
    },
    gloss: 0.3,
  });

  const drops = createToy(root, {
    label: 'rain',
    shape: drop(),
    count: DROPS,
    stand: (i) => {
      'use gpu';
      const sky = rain.cloud.$;
      const phase = phaseOf(i, sky.time);
      // Each fall ends as its splash lands in the water
      const fallen = std.fract(phase) / FALLING;
      const off = scatter(i, std.floor(phase));
      const land = sky.place + off * sky.radius;
      let floor = d.f32(0);
      for (let tile = d.u32(0); tile < FACES; tile++) {
        const own = faces.$[tile]!;
        const p = (land - own.place) / own.size;
        if (std.dot(p, p) < 0.97) {
          const skin = water.skinAt(p, tile);
          floor = (skin.x + skin.y) * own.size + own.lift;
        }
      }
      randf.seed2(d.vec2f(d.f32(i), 7));
      const shown = d.f32(i) < sky.pour * DROPS && fallen < 1;
      const size = std.select(d.f32(0), 0.105 + randf.sample() * 0.03, shown);
      const height = std.mix(sky.height, floor, fallen * (0.55 + 0.45 * fallen));
      return Stand({
        position: d.vec3f(land.x, height, land.y),
        size: d.vec3f(0.62, 1, 0.62) * size,
        forward: d.vec3f(0, 0, 1),
        up: d.vec3f(0, 1, 0),
        tint: d.vec3f(1),
      });
    },
    gloss: 1.2,
  });

  const paints = tgpu.const(d.arrayOf(d.vec3f, BANDS.length), BANDS);
  const side = 6;
  const rainbow = passes.drawing({
    label: 'rainbow',
    Vertex: Bow,
    at: (vertexIndex: number, _instanceIndex: number) => {
      'use gpu';
      const bow = weather.$.rainbow;
      const step = std.intdiv(vertexIndex, d.u32(side * 4));
      const k = vertexIndex % (side * 4);
      const wall = std.intdiv(k, d.u32(side));
      const corner = k % side;
      const ends = d.vec2f(
        std.select(d.f32(0), 1, corner === 1 || corner === 2 || corner === 4),
        std.select(d.f32(0), 1, corner === 2 || corner === 4 || corner === 5),
      );
      // Around a bar with a rectangle for its section
      const round = [d.vec2f(0, 0), d.vec2f(1, 0), d.vec2f(1, 1), d.vec2f(0, 1), d.vec2f(0, 0)];
      const edge = std.mix(round[wall]!, round[wall + 1]!, ends.x);
      const outs = [d.vec2f(0, 1), d.vec2f(1, 0), d.vec2f(0, -1), d.vec2f(-1, 0)];
      const out = outs[wall]!;

      const along = ((d.f32(step) + ends.y) / ARC.steps) * bow.w;
      const turn = Math.PI * (1 - along);
      const ray = d.vec2f(std.cos(turn), std.sin(turn));
      const radius = bow.z * (1 - ARC.thick * (1 - edge.x));
      const world = d.vec3f(
        bow.x + ray.x * radius,
        ray.y * radius * ARC.height,
        bow.y - (edge.y - 0.5) * ARC.deep * 2,
      );
      const normal = d.vec3f(ray.x * out.x, ray.y * out.x, out.y);
      return Bow({ position: cameras.toClip(world), world, normal, band: 1 - edge.x });
    },
    pixelOf: (at) => {
      'use gpu';
      const level = std.clamp(at.band, 0, 0.999) * BANDS.length;
      const soft = std.fwidth(level) + 0.001;
      const k = d.u32(level);
      const next = std.min(k + 1, BANDS.length - 1);
      const color = std.mix(
        paints.$[k]!,
        paints.$[next]!,
        std.smoothstep(1 - soft, 1, std.fract(level)),
      );
      const view = std.normalize(cameras.current.$.position - at.world);
      const front = std.normalize(at.normal + d.vec3f(0, 0.35, 0));
      return d.vec4f(painted(color, at.world, front, view, d.f32(1), 0.5), 1);
    },
    draw(pass) {
      pass.draw(ARC.steps * side * 4, 1);
    },
  });

  return { weather, cloud: cloudToy, drops, rainbow };
}

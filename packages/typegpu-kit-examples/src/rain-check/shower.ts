import { cameras, instances, passes, pipelines, shading, type MeshPool } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { cloudMesh } from './toys.ts';
import type { Water } from './water.ts';
import { PAGE } from './week.ts';

/** How high the cloud hangs over the week. */
export const CLOUD_HEIGHT = 1.95;
const DROPS = 1100;
const STREAK = { seconds: 0.026, width: 0.0075, speed: 9.5 };

const WHITE = d.vec3f(0.95, 0.95, 0.97);
const SOAKED = d.vec3f(0.1, 0.125, 0.2);

export const Hanging = d.struct({
  at: d.vec3f,
  /** Size, with the water it still holds. */
  scale: d.f32,
  /** How dark it is, from fair at 0 to about to burst at 1. */
  dark: d.f32,
  /** Its lean as it is pulled along. */
  lean: d.f32,
});

/** The cloud and the rain under it. */
export function createShower(root: TgpuRoot, pool: MeshPool, water: Water) {
  const state = root.createUniform(Hanging);

  const Billow = instances.define('Billow', {
    place: () => {
      'use gpu';
      const it = state.$;
      const time = water.weather.$.seconds;
      const breath = std.sin(time * 2.1) * 0.02 + water.weather.$.rain * std.sin(time * 31) * 0.003;
      return instances.Placement({
        rotation: d.vec4f(0, 0, std.sin(it.lean / 2), std.cos(it.lean / 2)),
        position: it.at + d.vec3f(0, std.sin(time * 1.3) * 0.03, 0),
        scale: d.vec3f(1 + breath, 1 - breath, 1 + breath) * it.scale,
      });
    },
    material: (pixel, base) => {
      'use gpu';
      const made = shading.Material(base);
      const under = std.smoothstep(0.5, -0.7, pixel.point.normal.y);
      const dark = state.$.dark;
      const color = std.mix(WHITE, SOAKED, dark * (0.72 + 0.28 * under));
      made.color = d.vec3f(color);
      made.roughness = 0.95;
      // Light finds its way through the thin tops
      const away =
        1 -
        std.saturate(
          std.dot(
            pixel.point.normal,
            std.normalize(cameras.current.$.position - pixel.point.position),
          ),
        );
      const rim = std.pow(away, 2.5) * std.saturate(pixel.point.normal.y + 0.6);
      made.emission =
        color * (0.1 * (1 - dark * 0.7)) + d.vec3f(0.55, 0.7, 0.95) * (rim * 0.55 * dark);
      return made;
    },
  });
  const billows = instances.create(root, pool, { kind: Billow, capacity: 1 });
  billows.add(pool.add(cloudMesh(root)));

  const corners = tgpu.const(d.arrayOf(d.vec2f, 6), [
    d.vec2f(-1, 0),
    d.vec2f(1, 0),
    d.vec2f(-1, 1),
    d.vec2f(-1, 1),
    d.vec2f(1, 0),
    d.vec2f(1, 1),
  ]);
  const Streak = d.struct({ position: d.vec4f, local: d.vec2f, shine: d.f32 });
  const rain = passes.drawing({
    label: 'rain',
    Vertex: Streak,
    only: 'color',
    at: (vertex, instance) => {
      'use gpu';
      const now = water.weather.$;
      const high = state.$.at.y - 0.15;
      const life = (high + 0.4) / STREAK.speed;
      randf.seed(d.f32(instance) + 0.37);
      const phase = randf.sample();
      const beat = now.seconds / life + phase;
      const turn = std.floor(beat);
      randf.seed2(d.vec2f(d.f32(instance) + 0.11, (turn % 997) + 0.7));
      const angle = randf.sample() * Math.PI * 2;
      const away = std.sqrt(randf.sample()) * now.radius * 0.95;
      // The shower leaves the cloud narrower than it lands
      const t = (beat - turn) * life;
      const spread = std.mix(0.55, 1, t / life);
      const at = now.at + d.vec2f(std.cos(angle), std.sin(angle)) * (away * spread);
      const local = corners.$[vertex]!;
      const y = high - t * STREAK.speed - local.y * STREAK.speed * STREAK.seconds;
      const level = water.surfaceAt(at).x;
      const eye = cameras.current.$;
      const world = d.vec3f(at.x, std.max(y, level), at.y) + eye.right * (local.x * STREAK.width);
      const half = d.vec2f(PAGE.width, PAGE.depth) / 2;
      const inside = std.step(std.abs(at.x), half.x) * std.step(std.abs(at.y), half.y);
      const shown = std.step(d.f32(instance) / DROPS, now.rain / 2.6) * inside;
      return Streak({
        position: cameras.toClip(world) * shown,
        local,
        shine: 0.5 + 0.5 * randf.sample(),
      });
    },
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less' },
    pixelOf: ({ local, shine }) => {
      'use gpu';
      const alpha = (1 - std.abs(local.x)) * std.sin(local.y * Math.PI) * 0.55 * shine;
      return d.vec4f(d.vec3f(0.75, 0.86, 1) * alpha, alpha);
    },
    draw(pass) {
      pass.draw(6, DROPS);
    },
  });

  return { state, cloud: billows.renderer(), rain };
}

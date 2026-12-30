import { cameras, passes, skies, type targets } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Air } from './air.ts';
import { BASE, type createClouds } from './clouds.ts';
import type { createLand } from './land.ts';
import { toGround } from './medium.ts';
import type { createTown } from './town.ts';

type Shot = targets.Target<{ format: 'rgba16float'; sampled: true }>;

/** Sky radiance, exposed, that drowns the stars. */
const DAZZLE = 0.022;

const starAt = skies.stars({ cells: 74, chance: 0.2, size: 1.05 });

const directionAt = (uv: d.v2f) => {
  'use gpu';
  return cameras.rayOf(cameras.current.$, d.vec2f(uv.x, 1 - uv.y) * 2 - 1).direction;
};

/** The world behind the page: space, sky, clouds, land and town, each for the eye's height. */
export function createBackdrop(
  root: TgpuRoot,
  options: {
    air: Air;
    land: ReturnType<typeof createLand>;
    town: ReturnType<typeof createTown>;
    clouds: ReturnType<typeof createClouds>;
    /** Where the clouds are drawn first, at a fraction of the picture's size. */
    veil: Shot;
    /** Width of a pixel of the picture a metre away. */
    pixel: TgpuUniform<d.F32>;
  },
) {
  const { air, land, town, clouds, veil, pixel } = options;
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const overcast = passes.drawing({
    ...passes.fullScreen,
    label: 'clouds',
    pixelOf: ({ uv, position }) => {
      'use gpu';
      // Interleaved gradient noise: neighbours stagger their steps evenly, so a small blur hides them
      const offset = std.fract(
        52.982_918_9 *
          std.fract(std.dot(std.floor(position.xy), d.vec2f(0.067_110_56, 0.005_837_15))),
      );
      const seen = clouds.march(directionAt(uv), pixel.$, offset);
      return d.vec4f(seen.light * air.exposure(), seen.through);
    },
  });

  const world = passes.drawing({
    ...passes.fullScreen,
    label: 'world',
    pixelOf: ({ uv }) => {
      'use gpu';
      const direction = directionAt(uv);
      const star = starAt(direction);
      const h = air.eye();
      const exposure = air.exposure();
      const sky = air.sky(direction);
      const ground = toGround(h, direction.y);
      let color = d.vec3f(sky);
      let solid = false;
      let shine = d.vec3f();
      const height = h * 1000;
      const met = town.met(direction, height, pixel.$, sky);
      if (met.t > 0) {
        color = air.through(met.color, direction, met.t / 1000);
        solid = true;
      }
      if (ground > 0) {
        const blend = std.smoothstep(town.reach * 0.75, town.reach, met.t);
        if (!solid || blend > 0) {
          const far = air.through(land.seen(direction, ground, pixel.$), direction, ground);
          color = std.mix(far, color, std.select(d.f32(0), 1 - blend, solid));
        }
      } else if (!solid) {
        const dark = std.saturate(1 - std.dot(sky, d.vec3f(0.3, 0.6, 0.1)) * (exposure / DAZZLE));
        shine = (air.disc(direction) + air.glare(direction) * (0.15 + 0.85 * dark)) * exposure;
        const tint = std.mix(d.vec3f(1, 0.78, 0.6), d.vec3f(0.72, 0.84, 1), star.seed.y);
        color +=
          tint * ((star.disc * dark * dark * (0.12 + 2.6 * std.pow(star.seed.x, 5))) / exposure);
      }
      color *= exposure;

      // Clouds lie behind the houses and the land for an eye under them
      if (!((solid || ground > 0) && height < BASE)) {
        const texel = 1 / d.vec2f(std.textureDimensions(veil.$));
        // Nine texels hold every step of the noise about once
        let cloud = d.vec4f();
        for (const x of tgpu.unroll([-1, 0, 1])) {
          for (const y of tgpu.unroll([-1, 0, 1])) {
            cloud +=
              std.textureSampleLevel(veil.$, smooth.$, uv + texel * d.vec2f(x, y), 0) *
              ((2 - Math.abs(x)) * (2 - Math.abs(y)) * 0.0625);
          }
        }
        // The sun goes before the sky does, or it would burn a hole in the thinnest veil
        color = color * cloud.w + cloud.xyz;
        shine *= cloud.w * cloud.w * cloud.w;
      }
      color += shine;
      return d.vec4f(color, 1);
    },
  });

  return { overcast, world };
}

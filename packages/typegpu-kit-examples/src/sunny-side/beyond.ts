import { perlin3d } from '@typegpu/noise';
import { finish } from '@typegpu/kit';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { ALTITUDE, type Atmosphere } from './atmosphere.ts';
import { GRADUATED, type Light, NIGHT, SUNLIGHT } from './light.ts';
import { PAN, type Shot, sunSine } from './shot.ts';
import { type createSign, SIGN } from './sign.ts';
import type { White } from './white.ts';

/** Angles in the sky, in radians, of the sign's foot and of its height. */
const SIGN_AT = 0.012;
const SIGN_HIGH = 0.125;
/** Depth of the sea of cloud under the pan. */
const SEA = 1.5;

/** The world outside the pan: the sky with the minutes in it, and a sea of cloud. */
export function createBeyond(
  root: TgpuRoot,
  parts: {
    shot: TgpuUniform<typeof Shot>;
    air: Atmosphere;
    light: Light;
    white: White;
    ink: ReturnType<typeof createSign>['ink'];
  },
) {
  const { shot, air, light, white, ink } = parts;
  const sign = ink.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const seaAt = (place: d.v2f) => {
    'use gpu';
    const swell = perlin3d.sample(d.vec3f(place * 0.55, 4.5)) * 0.5 + 0.5;
    // Two scales turned apart, so that no tile's edge or mirror image shows
    const turned = d.vec2f(place.x * 0.8 - place.y * 0.6, place.x * 0.6 + place.y * 0.8);
    const near = white.puffsAt(turned * 0.16 + 0.37) * 2.6;
    const far = white.puffsAt(place.yx * 0.057 + 0.31) * 5;
    return swell * 0.35 + (near + far) * (0.35 + swell * 0.65);
  };

  /** The world below the pan: a sea of cloud under the same sky, lost in the air far off. */
  const seaBelow = (start: d.v3f, eye: d.v3f) => {
    'use gpu';
    const far = eye.z * std.sin(shot.$.tilt) - eye.y * std.cos(shot.$.tilt);
    const away = (start.y + SEA) / std.max(far, 1e-3);
    const place = start.xz + eye.xz * away + d.vec2f(shot.$.time * 0.03, 0);
    const cloud = seaAt(place);
    // Lit from ahead, by how the tops fall towards the sun, and lost in their own shade below
    const lee = seaAt(place + d.vec2f(0.02, -0.1));
    // The pan stands between its sun and the clouds under it
    const shade = std.smoothstep(0.6, 3.6, std.distance(place, PAN.middle));
    const mu = sunSine(shot.$.sun, d.f32(0), d.f32(0.45));
    const sun =
      air.sunlight(ALTITUDE, mu) *
      (std.saturate(0.5 + (cloud - lee) * 1.8) * (0.35 + 0.65 * shade));
    const deep = std.smoothstep(0.1, 0.85, cloud);
    const sky = air.skylight(mu, d.f32(1), d.f32(0)) * (0.35 + 0.65 * deep);
    const venus = d.f32(shot.$.venus);
    const lit =
      std.mix(d.vec3f(1), d.vec3f(0.95, 0.6, 0.2), venus) *
      (sun * (0.16 + 0.42 * deep) + sky * 1.1);
    return (
      std.mix(light.skyIn(eye, shot.$.tilt), lit * 2, std.exp(-away * 0.13)) *
        (SUNLIGHT * GRADUATED) +
      NIGHT * (deep * 0.6)
    );
  };

  /** The sky, with its stars and the minutes that stand on the horizon. */
  const heavens = (eye: d.v3f, risen: number, seed: d.v2f, disc: number) => {
    'use gpu';
    let color = light.skyIn(eye, shot.$.tilt) * (SUNLIGHT * GRADUATED);
    // Venus has a lid of cloud, combed out by its winds
    const venus = d.f32(shot.$.venus);
    if (venus > 0) {
      const wind = d.vec3f(eye.x * 1.6 + shot.$.time * 0.05, risen * 15 + eye.x * 1.5, 2.5);
      const bands = perlin3d.sample(wind) + perlin3d.sample(wind * d.vec3f(2.3, 2.7, 1)) * 0.5;
      color *= 1 + bands * 1.3 * venus;
    }
    color += NIGHT * std.mix(1.5, 0.45, std.smoothstep(0, 0.5, risen));
    // Stars drown in the light of the day
    const tint = std.mix(d.vec3f(1, 0.82, 0.66), d.vec3f(0.72, 0.84, 1), seed.y);
    color += tint * (seed.x ** 5 * disc * 0.05 * std.exp(color.y * -60));

    // As bright to the eye at any hour, on air a little dimmer than the rest
    const board = d.vec2f(
      std.atan2(eye.x, -eye.z) / (SIGN_HIGH * (SIGN.width / SIGN.height)) + 0.5,
      1 - (risen - SIGN_AT) / SIGN_HIGH,
    );
    const off = (board - 0.5) * d.vec2f(3, 1.5);
    color *= 1 - 0.5 * std.exp(-std.dot(off, off));
    const on = std.step(std.abs(board.x - 0.5), 0.5) * std.step(std.abs(board.y - 0.5), 0.5);
    const letters = std.textureSampleLevel(sign.$, smooth.$, board, 0).x * on;
    return std.mix(color, d.vec3f(1, 0.95, 0.85) * (1.6 / finish.current.$), letters);
  };

  return { seaBelow, heavens };
}

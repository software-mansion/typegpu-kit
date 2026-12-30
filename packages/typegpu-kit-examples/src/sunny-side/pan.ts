import { perlin3d, randf } from '@typegpu/noise';
import { cameras, type Exposure, skies } from '@typegpu/kit';
import {
  common,
  d,
  std,
  tgpu,
  type TgpuRenderCommands,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import type { Atmosphere } from './atmosphere.ts';
import { createBeyond } from './beyond.ts';
import { createEgg } from './egg.ts';
import type { Iron } from './iron.ts';
import { createLight, SUNLIGHT } from './light.ts';
import type { Run } from './run.ts';
import { CEILING, PAN, pitched, type Shot, sunSine, YOLK } from './shot.ts';
import type { createSign } from './sign.ts';
import { createSkillet } from './skillet.ts';
import type { White } from './white.ts';

const STEPS = { white: 110, refine: 6, iron: 56, haze: 18 };
const FAR = 16;
/** What a ray met. */
const MET = { sky: -1, iron: 0, floor: 1, yolk: 2, white: 3 };
/** The shortest step towards the white, in units of floor. */
const STRIDE = 0.0065;
/** Height in which the pan's haze thins by a factor of e. */
const HAZE_HEIGHT = 0.075;
/** How far the haze reaches from the pan's middle. */
const HAZE_WIDE = 1.12;

type SignInk = ReturnType<typeof createSign>['ink'];

interface Parts {
  readonly camera: cameras.View;
  readonly format: GPUTextureFormat;
  readonly shot: TgpuUniform<typeof Shot>;
  readonly air: Atmosphere;
  readonly white: White;
  readonly iron: Iron;
  readonly run: Run;
  /** The minutes, to stand in the sky. */
  readonly ink: SignInk;
  /** The eye's exposure, which the sign's light allows for. */
  readonly exposure: Pick<Exposure, 'inject'>;
}

/**
 * The picture, one ray a pixel: the sky behind, the skillet, the egg white as a height field, the
 * yolk that lights them all and the haze between. Every light comes from the air's tables, at the
 * height that the yolk stands at over that very spot.
 */
export function createPan(root: TgpuRoot, parts: Parts) {
  const { camera, format, shot, air, white, iron, run, ink, exposure } = parts;
  const noise = perlin3d.staticCache({ root, size: d.vec3u(32, 32, 32) });
  const light = createLight(shot, air);
  const { sunAt, yolkGlow, inEgg, home } = light;
  const { seaBelow, heavens } = createBeyond(root, { shot, air, light, white, ink });
  const { shadeWhite, shadeYolk, pourAt } = createEgg({ shot, light, white, run });
  const { shadeOil, shadeIron } = createSkillet({ shot, light, white, iron });
  const starAt = skies.stars({ cells: 90, chance: 0.16, size: 0.75 });

  const fragment = tgpu.fragmentFn({
    in: { uv: d.vec2f, pixel: d.builtin.position },
    out: d.vec4f,
  })(({ uv, pixel }) => {
    'use gpu';
    const ray = cameras.rayOf(cameras.current.$, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
    const eye = ray.direction;
    const start = ray.origin;
    const star = starAt(eye);
    randf.seed2(pixel.xy);
    const jitter = randf.sample();

    let reach = d.f32(FAR);
    let what = d.i32(MET.sky);
    let color = d.vec3f();

    let t = d.f32(0.2);
    for (let i = d.u32(0); i < STEPS.iron; i++) {
      const away = iron.field(start + eye * t);
      if (away < 0.0007 * t) {
        reach = t;
        what = MET.iron;
        break;
      }
      t += away;
      if (t > FAR) {
        break;
      }
    }

    const floorAt = start.y / std.max(-eye.y, 1e-4);
    const ground = start + eye * floorAt;
    if (eye.y < 0 && floorAt < reach && std.distance(ground.xz, PAN.middle) < PAN.floor + 0.02) {
      reach = floorAt;
      what = MET.floor;
    }

    // The yolk, half an ellipsoid as far as anyone can see
    const squash = d.vec3f(1 / YOLK.radius, 1 / YOLK.half, 1 / YOLK.radius);
    const eggEye = pitched(eye, shot.$.carried.w);
    const eggStart = inEgg(start);
    const from = (eggStart - d.vec3f(0, shot.$.yolk, 0)) * squash;
    const along = eggEye * squash;
    const a = std.dot(along, along);
    const b = std.dot(from, along);
    const inside = b * b - a * (std.dot(from, from) - 1);
    let yolkNormal = d.vec3f(0, 1, 0);
    if (inside > 0 && shot.$.whole > 0.02) {
      const at = (-b - std.sqrt(inside)) / a;
      if (at > 0 && at < reach) {
        reach = at;
        what = MET.yolk;
        yolkNormal = std.normalize((from + along * at) * squash);
      }
    }

    // The white, between its highest cloud and the floor
    const enter = std.max(0, (CEILING - eggStart.y) / std.min(eggEye.y, -1e-4));
    const leave = std.min(reach, eggStart.y / std.max(-eggEye.y, 1e-4));
    let map = d.vec4f();
    if (eggEye.y < 0 && enter < leave) {
      let before = enter;
      let next = enter;
      for (let i = d.u32(0); i < STEPS.white; i++) {
        const point = eggStart + eggEye * next;
        const here = white.at(point.xz);
        if (here.y > 0.5 && point.y < here.x) {
          let above = before;
          let below = next;
          for (let k = d.u32(0); k < STEPS.refine; k++) {
            const middle = (above + below) * 0.5;
            const probe = eggStart + eggEye * middle;
            const there = white.at(probe.xz);
            if (there.y > 0.5 && probe.y < there.x) {
              below = middle;
            } else {
              above = middle;
            }
          }
          reach = below;
          what = MET.white;
          map = white.at((eggStart + eggEye * below).xz);
          break;
        }
        if (next >= leave) {
          break;
        }
        before = next;
        // Longer strides high over the clouds
        next = std.min(leave, next + std.max(STRIDE, (point.y - here.x) * 0.55));
      }
    }

    const point = start + eye * reach;
    const onEgg = eggStart + eggEye * reach;
    if (what === MET.sky) {
      const risen = std.asin(-eye.z * std.sin(shot.$.tilt) + eye.y * std.cos(shot.$.tilt));
      if (risen < 0) {
        color = seaBelow(start, eye);
      } else {
        color = heavens(eye, risen, star.seed.xy, star.disc);
      }
    } else if (what === MET.iron) {
      color = shadeIron(point, eye);
    } else if (what === MET.floor) {
      color = shadeOil(point, eye);
      // What ran off the egg stays behind when that goes
      if (shot.$.heat > 0 && std.length(shot.$.carried.xyz) > 0.001) {
        const poured =
          run.smoothAt(point.xz) *
          (1 -
            std.smoothstep(
              -0.035,
              0.012,
              white.at(point.xz).w + perlin3d.sample(point * 14) * 0.03,
            ));
        // It bakes dry before the next egg
        const wet = std.smoothstep(0.001, 0.004, poured.x) * std.saturate(shot.$.heat * 5);
        color = std.mix(color, pourAt(point, eye, d.vec3f(0, 1, 0), poured), wet);
      }
    } else if (what === MET.yolk) {
      color = shadeYolk(onEgg, eggEye, yolkNormal);
    } else if (what === MET.white) {
      color = shadeWhite(onEgg, eggEye, map);
    }

    // The pan's own air, lit where the yolk clears the clouds
    const rim = d.f32(PAN.height + 0.12);
    const hazeFrom = std.max(0, (rim - start.y) / std.min(eye.y, -1e-4));
    const flat = std.max(std.dot(eye.xz, eye.xz), 1e-5);
    const nearest = -std.dot(start.xz - PAN.middle, eye.xz) / flat;
    const miss = std.distance(start.xz + eye.xz * nearest, PAN.middle);
    const half = std.sqrt(std.max(0, HAZE_WIDE * HAZE_WIDE - miss * miss) / flat);
    const first = std.max(hazeFrom, nearest - half);
    const to = std.min(std.min(reach, floorAt), nearest + half);
    if (eye.y < 0 && first < to && shot.$.haze > 0) {
      const step = (to - first) / STEPS.haze;
      const sky =
        air.skylight(sunSine(shot.$.sun, d.f32(0), d.f32(0.6)), d.f32(1), d.f32(0)) *
        (SUNLIGHT * 0.2);
      // The yolk lights the air round it before the sun is anyone else's
      const halo = yolkGlow(d.f32(1)) * (SUNLIGHT * 0.5 * shot.$.whole * home());
      let glow = d.vec3f();
      let left = d.f32(1);
      for (let i = d.u32(0); i < STEPS.haze; i++) {
        const here = start + eye * (first + (d.f32(i) + jitter) * step);
        const within = 1 - std.smoothstep(0.9, HAZE_WIDE, std.distance(here.xz, PAN.middle));
        const wisp = perlin3d.sample(
          d.vec3f(here.x * 3.4, here.y * 7 - shot.$.time * 0.12, here.z * 3.4),
        );
        const thick = std.exp(-here.y / HAZE_HEIGHT) * within * (1 + wisp * 0.9) * shot.$.haze;
        const toSun = std.normalize(d.vec3f(0, shot.$.lamp, 0) - here);
        const lobe = air.phase(std.dot(eye, toSun)) * 0.8 + 0.06;
        const lamp = std.distance(here, d.vec3f(0, shot.$.lamp, 0));
        const sun =
          sunAt(here) * (home() * white.clears(here) * lobe * std.smoothstep(0, 0.35, lamp));
        const kept = 1 - std.exp(-thick * step);
        glow += (sun + sky + halo * std.exp(lamp * -4.5)) * (left * kept);
        left *= 1 - kept;
      }
      color = color * left + glow;
    }
    return d.vec4f(std.min(color, d.vec3f(60)), 1);
  });

  const pipeline = root
    .pipe(camera.inject())
    .pipe(noise.inject())
    .pipe(exposure.inject())
    .createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment,
      targets: { format },
    });

  return {
    draw(pass: TgpuRenderCommands) {
      pass.setPipeline(pipeline);
      pass.draw(3);
    },
  };
}

import { perlin3d } from '@typegpu/noise';
import { cameras, finish, skies, type Exposure } from '@typegpu/kit';
import {
  common,
  d,
  std,
  tgpu,
  type TgpuRenderCommands,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import { ALTITUDE, type Atmosphere } from './atmosphere.ts';
import { RAW, SHELL, STEEL, type Iron } from './iron.ts';
import { CEILING, EGG, PAN, pitched, Shot, sunSine, YOLK } from './shot.ts';
import type { Run } from './run.ts';
import { SIGN, type createSign } from './sign.ts';
import type { White } from './white.ts';

/** Sunlight outside the air, in the units the exposure brings to the screen. */
const SUNLIGHT = 14;
const STEPS = { white: 110, refine: 6, iron: 56, haze: 18 };
const FAR = 16;
/** Places around a point that a run of yolk may light it from. */
const LAMPS = 16;
/** The shortest step towards the white, in units of floor. */
const STRIDE = 0.0065;
/** A photographer's graduated filter over the bright half of the picture. */
const GRADUATED = 0.17;
/** Starlight, in the units of `SUNLIGHT`. */
const NIGHT = d.vec3f(0.0008, 0.0013, 0.0027);
/** Angles in the sky, in radians, of the sign's foot and of its height. */
const SIGN_AT = 0.012;
const SIGN_HIGH = 0.125;
/** Depth of the sea of cloud under the pan. */
const SEA = 1.5;
/** Height in which the pan's haze thins by a factor of e. */
const HAZE_HEIGHT = 0.075;
/** How far the haze reaches from the pan's middle. */
const HAZE_WIDE = 1.12;
const WHITE = d.vec3f(0.94, 0.925, 0.88);
const TOAST = d.vec3f(0.66, 0.33, 0.085);
/** Light of the yolk that ran out. */
const EMBER = d.vec3f(0.9, 0.24, 0.02);
const CHAR = d.vec3f(0.035, 0.018, 0.01);
const YOLK_SKIN = d.vec3f(1, 0.25, 0.008);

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

const glint = (normal: d.v3f, half: d.v3f, sharp: number) => {
  'use gpu';
  const close = std.max(std.dot(normal, half), 0);
  return ((sharp + 8) / 25) * close ** sharp;
};

const fresnel = (cos: number, least: number) => {
  'use gpu';
  return least + (1 - least) * (1 - std.saturate(cos)) ** 5;
};

/**
 * The picture, one ray a pixel: the sky behind, the skillet, the egg white as a height field, the
 * yolk that lights them all and the haze between. Every light comes from the air's tables, at the
 * height that the yolk stands at over that very spot.
 */
export function createPan(root: TgpuRoot, parts: Parts) {
  const { camera, format, shot, air, white, iron, run, ink, exposure } = parts;
  const sign = ink.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const noise = perlin3d.staticCache({ root, size: d.vec3u(32, 32, 32) });
  const starAt = skies.stars({ cells: 90, chance: 0.16, size: 0.75 });

  const seaAt = (place: d.v2f) => {
    'use gpu';
    const swell = perlin3d.sample(d.vec3f(place * 0.55, 4.5)) * 0.5 + 0.5;
    // Two scales turned apart, so that no tile's edge or mirror image shows
    const turned = d.vec2f(place.x * 0.8 - place.y * 0.6, place.x * 0.6 + place.y * 0.8);
    const near = white.puffsAt(turned * 0.16 + 0.37) * 2.6;
    const far = white.puffsAt(place.yx * 0.057 + 0.31) * 5;
    return swell * 0.35 + (near + far) * (0.35 + swell * 0.65);
  };

  /** Sunlight at a place in the pan before anything shades it. */
  const sunAt = (point: d.v3f) => {
    'use gpu';
    const mu = sunSine(shot.$.sun, point.y, std.length(point.xz));
    return air.sunlight(ALTITUDE, mu) * SUNLIGHT;
  };

  /** The egg's own frame, which the spatula carries off. */
  const inEgg = (point: d.v3f) => {
    'use gpu';
    return pitched(point - EGG - shot.$.carried.xyz, shot.$.carried.w) + EGG;
  };

  /** How much of the egg's light the pan still gets. */
  const home = () => {
    'use gpu';
    return 1 - std.smoothstep(0.05, 0.9, std.length(shot.$.carried.xyz));
  };

  /** Light on the pan from yolk that ran out. */
  const embers = (point: d.v3f, normal: d.v3f) => {
    'use gpu';
    const from = d.vec3f(0, 0.12, 0.15) - point;
    const away = std.length(from);
    return (
      EMBER *
      ((shot.$.heat * home() * std.saturate((std.dot(normal, from) / away) * 0.7 + 0.3)) /
        (1 + away * away * 3))
    );
  };

  /** The yolk as a glossy thing mirrors it. */
  const yolkIn = (point: d.v3f, bounce: d.v3f, soft: number) => {
    'use gpu';
    const middle = d.vec3f(0, shot.$.yolk + YOLK.half * 0.6, 0) - point;
    const beam = std.max(std.dot(middle, bounce), 0);
    const miss = std.distance(middle, bounce * beam) / YOLK.radius;
    return (
      yolkGlow(1 - miss) * (SUNLIGHT * shot.$.whole * (1 - std.smoothstep(0.5, 1.1 + soft, miss)))
    );
  };

  /** Share of the sun that clears the clouds between. */
  const clear = (point: d.v3f) => {
    'use gpu';
    const shade = white.shadeAt(point.xz);
    return std.smoothstep(shade.x - shade.y, shade.x + shade.y, point.y);
  };

  const ambientAt = (point: d.v3f, normal: d.v3f, toSun: d.v3f) => {
    'use gpu';
    const mu = sunSine(shot.$.sun, d.f32(0), std.max(std.length(point.xz), 0.36));
    const sky = air.skylight(mu, normal.y, std.dot(normal, toSun)) * SUNLIGHT;
    // The eye takes most of the blue out of shade on something white
    return std.mix(sky, d.vec3f(std.dot(sky, d.vec3f(0.25, 0.6, 0.15))), 0.55) + NIGHT * 2;
  };

  /** The sky in a world direction, turned up by `tilt`. */
  const skyIn = (direction: d.v3f, tilt: number) => {
    'use gpu';
    const c = std.cos(tilt);
    const s = std.sin(tilt);
    const ahead = -direction.z;
    return air.skyAt(
      d.vec3f(ahead * c - direction.y * s, ahead * s + direction.y * c, direction.x),
    );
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
    const mu = sunSine(shot.$.sun, d.f32(0), d.f32(0.45));
    const sun = air.sunlight(ALTITUDE, mu) * std.saturate(0.5 + (cloud - lee) * 1.8);
    const deep = std.smoothstep(0.1, 0.85, cloud);
    const sky = air.skylight(mu, d.f32(1), d.f32(0)) * (0.35 + 0.65 * deep);
    const lit = sun * (0.16 + 0.42 * deep) + sky * 1.1;
    return (
      std.mix(skyIn(eye, shot.$.tilt), lit * 2, std.exp(-away * 0.13)) * (SUNLIGHT * GRADUATED) +
      NIGHT * (deep * 0.6)
    );
  };

  /** The sky, with its stars and the minutes that stand on the horizon. */
  const heavens = (eye: d.v3f, risen: number, seed: d.v2f, disc: number) => {
    'use gpu';
    let color = skyIn(eye, shot.$.tilt) * (SUNLIGHT * GRADUATED);
    // Venus has a lid of cloud, combed out by its winds
    const venus = std.smoothstep(0.42, 0.58, shot.$.sun);
    if (venus > 0) {
      const wind = d.vec3f(eye.x * 1.6 + shot.$.time * 0.05, risen * 15 + eye.x * 1.5, 2.5);
      const bands = perlin3d.sample(wind) + perlin3d.sample(wind * d.vec3f(2.3, 2.7, 1)) * 0.5;
      color *= 1 + bands * 0.75 * venus;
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
    color *= 1 - 0.38 * std.exp(-std.dot(off, off));
    const on = std.step(std.abs(board.x - 0.5), 0.5) * std.step(std.abs(board.y - 0.5), 0.5);
    const letters = std.textureSampleLevel(sign.$, smooth.$, board, 0).x * on;
    return std.mix(color, d.vec3f(1, 0.95, 0.85) * (1.6 / finish.current.$), letters);
  };

  const ironNormal = (point: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.0015;
    return std.normalize(
      e.xyy * iron.field(point + e.xyy) +
        e.yyx * iron.field(point + e.yyx) +
        e.yxy * iron.field(point + e.yxy) +
        e.xxx * iron.field(point + e.xxx),
    );
  };

  /** The yolk's own light where its surface faces the eye by `facing`. */
  const yolkGlow = (facing: number) => {
    'use gpu';
    const low = air.sunlight(ALTITUDE, sunSine(shot.$.sun, d.f32(0), 0.42));
    const limb = 0.22 + 0.78 * std.saturate(facing) ** 0.7;
    // Even before it rises its core is warm
    return (low * 0.2 + d.vec3f(0.018, 0.012, 0.008)) * YOLK_SKIN * limb;
  };

  const shadeWhite = (point: d.v3f, eye: d.v3f, map: d.v4f) => {
    'use gpu';
    const e = 0.0032;
    const right = white.at(point.xz + d.vec2f(e, 0)).x - white.at(point.xz - d.vec2f(e, 0)).x;
    const near = white.at(point.xz + d.vec2f(0, e)).x - white.at(point.xz - d.vec2f(0, e)).x;
    const normal = std.normalize(d.vec3f(-right, 2 * e, -near));
    const toSun = std.normalize(d.vec3f(0, shot.$.lamp, 0) - point);
    const shade = white.shadeAt(point.xz);
    const open = std.smoothstep(shade.x - shade.y, shade.x + shade.y, point.y);
    const stands = std.saturate((point.y - shade.z) * 14 + 0.62);
    const thin = 1 - std.smoothstep(0.02, 0.16, map.w);

    const brown = std.saturate(
      thin * shot.$.crisp * 1.25 - 0.18 + std.saturate(shot.$.crisp - 1) * 0.8,
    );
    let skin = std.mix(WHITE, TOAST, std.saturate(brown * 1.35));
    skin = std.mix(skin, CHAR, std.saturate(brown * shot.$.crisp * 1.1 - 0.75));

    // White that lies over the yolk is lit from under, not from the sky's side
    const r = std.length(point.xz);
    const under = 1 - std.smoothstep(YOLK.radius * 0.99, YOLK.radius * 1.09, r);
    // The eye takes some of the red out of low light on something white,
    // and closes a little to the day that stands beside a low yolk
    const day = sunSine(shot.$.sun, point.y, r) - shot.$.sun;
    const dawn = 1 - std.smoothstep(0.05, 0.3, shot.$.sun);
    const direct = sunAt(point) / (1 + std.max(day, 0) * dawn * 30);
    const sun =
      std.mix(direct, d.vec3f(1.12, 0.95, 0.7) * std.dot(direct, d.vec3f(0.4, 0.5, 0.1)), 0.5) *
      ((1 - under * 0.94) * std.mix(0.06, 1, std.smoothstep(0, 0.6, r - YOLK.radius)));
    const wrap = std.saturate((std.dot(normal, toSun) + 0.38) / 1.38);
    // Light that comes on through a puff towards the eye: the silver lining
    const through = std.saturate(std.dot(eye, toSun)) ** 3 * stands * stands;
    const lit = sun * (open * (wrap * 0.7 + through * 1.3) + 0.03 * stands);
    // The yolk is a broad lamp, so what it can't reach at a glance still warms
    const broad = YOLK.radius / std.max(std.length(point), YOLK.radius);
    const fill =
      std.mix(yolkGlow(d.f32(1)), d.vec3f(yolkGlow(d.f32(1)).x * 0.5), 0.3) *
      (SUNLIGHT * 0.09 * broad * broad * broad * (0.35 + 0.65 * wrap));
    const sky = ambientAt(point, normal, toSun) * (0.35 + 0.95 * stands);
    let color =
      skin * (lit * 0.6 + sky * (1 - under * 0.75) + fill * (1 - under) * (1 + thin * 2.5));

    // A wet skin
    const half = std.normalize(toSun - eye);
    const wet = std.mix(0.9, 0.35, stands) * (1 - brown * 0.6);
    const bounce = std.reflect(eye, normal);
    const shine = fresnel(-std.dot(eye, normal), 0.03) * wet;
    color += sun * open * glint(normal, half, d.f32(90)) * shine * 1.4;
    color +=
      skyIn(d.vec3f(bounce.x, std.abs(bounce.y), bounce.z), d.f32(0)) * SUNLIGHT * shine * 0.8;

    // The yolk shows through what little covers it, and warms the white that climbs it
    const cloaked = std.exp(-map.z * 1.1);
    const beside = std.exp(-std.max(r - YOLK.radius, 0) * 13) * 0.16;
    const glow = yolkGlow(std.sqrt(std.saturate(1 - (r / YOLK.radius) ** 2))) * SUNLIGHT * 0.5;
    // A veil about to tear is all but clear
    color *= 1 - under * (1 - std.saturate(map.z * 1.6)) * 0.9;
    color += glow * std.mix(beside, cloaked * 0.9 + 0.1, under) * shot.$.whole;

    // Yolk that ran out: hot where it is deep and fresh, and it lights the white it runs past
    if (shot.$.heat > 0) {
      const poured = run.at(point.xz);
      const wetness = std.smoothstep(0.0015, 0.006, poured.x);
      const hot = std.saturate(poured.x * 26) * poured.y;
      const core = std.mix(d.vec3f(0.3, 0.02, 0.001), d.vec3f(0.62, 0.135, 0.004), hot);
      const pour =
        core * (shot.$.heat * (0.5 + 0.5 * std.saturate(-std.dot(eye, normal)))) +
        sky * YOLK_SKIN * 0.5 +
        skyIn(d.vec3f(bounce.x, std.abs(bounce.y), bounce.z), d.f32(0)) * SUNLIGHT * shine +
        d.vec3f(1, 0.8, 0.5) *
          glint(normal, std.normalize(d.vec3f(-0.4, 0.8, 0.3) - eye), d.f32(120)) *
          0.04;
      let nearby = d.f32(0);
      for (const k of tgpu.unroll(std.range(LAMPS))) {
        // A sunflower's spiral, so that no direction repeats
        const turn = k * 2.39996;
        const ring = 0.15 * Math.sqrt((k + 0.5) / LAMPS);
        nearby += std.saturate(
          run.at(point.xz + d.vec2f(Math.cos(turn), Math.sin(turn)) * ring).x * 22,
        );
      }
      const lamp = EMBER * ((nearby / LAMPS) * 0.42 * shot.$.heat);
      color = std.mix(color + skin * lamp, pour, wetness);
    }
    return color;
  };

  const shadeYolk = (point: d.v3f, eye: d.v3f, normal: d.v3f) => {
    'use gpu';
    const ripple = perlin3d.sample(d.vec3f(point.xz * 4, shot.$.time * 0.35)) * 0.012;
    const n = std.normalize(normal + d.vec3f(ripple, 0, ripple));
    const facing = std.saturate(-std.dot(eye, n));
    const bounce = std.reflect(eye, n);
    const mirror = skyIn(d.vec3f(bounce.x, std.abs(bounce.y), bounce.z), d.f32(0)) * SUNLIGHT;
    let color = yolkGlow(facing) * SUNLIGHT * 0.5;
    color += YOLK_SKIN * ambientAt(point, n, d.vec3f(0, 0, -1)) * 0.6;
    // A window's light on a taut membrane, whatever the hour
    const pane = std.normalize(d.vec3f(-0.5, 0.75, -0.42));
    const across = std.normalize(std.cross(d.vec3f(0, 1, 0), pane));
    const along = std.cross(pane, across);
    const at = d.vec2f(std.dot(bounce, across), std.dot(bounce, along));
    // A soft box, bent by the round of the yolk
    const bent = std.abs(at + d.vec2f(0, at.x * at.x * 0.9)) - d.vec2f(0.3, 0.075) + 0.06;
    const edge = std.length(std.max(bent, d.vec2f())) - 0.06;
    const window = (1 - std.smoothstep(-0.035, 0.02, edge)) * std.step(0, std.dot(bounce, pane));
    const light = std.max(std.dot(color, d.vec3f(0.3, 0.6, 0.1)), 0.02);
    color += mirror * fresnel(facing, 0.05) * 0.8;
    color += d.vec3f(1, 0.93, 0.82) * window * light * 1.6;
    return color;
  };

  const shadeOil = (point: d.v3f, eye: d.v3f) => {
    'use gpu';
    const time = shot.$.time;
    const wave = d.vec3f(point.xz * 21, time * 0.6);
    const fine = d.vec3f(point.xz * 64, time * 1.1);
    const slope =
      d.vec2f(perlin3d.sample(wave), perlin3d.sample(wave + 17)) * 0.05 +
      d.vec2f(perlin3d.sample(fine), perlin3d.sample(fine + 9)) * 0.045;
    const normal = std.normalize(d.vec3f(slope.x, 1, slope.y));
    const toSun = std.normalize(d.vec3f(0, shot.$.lamp, 0) - point);
    const sun = sunAt(point) * (home() * clear(point + d.vec3f(0, 0.012, 0)));
    const bounce = std.reflect(eye, normal);
    const shine = fresnel(-std.dot(eye, normal), 0.045);
    let color = d.vec3f(0.012, 0.0115, 0.012) * (sun * 0.3 + ambientAt(point, normal, toSun));
    color +=
      skyIn(d.vec3f(bounce.x, std.abs(bounce.y), bounce.z), d.f32(0)) * SUNLIGHT * shine * 0.75;
    color += sun * glint(normal, std.normalize(toSun - eye), d.f32(240)) * shine * 2.2;
    // The yolk in the oil, as a low sun in the sea
    color +=
      yolkIn(point, bounce, d.f32(0)) * (1.6 * shine * home()) + embers(point, bounce) * 0.03;
    return color;
  };

  const shadeIron = (point: d.v3f, eye: d.v3f) => {
    'use gpu';
    const normal = ironNormal(point);
    const kind = iron.kindAt(point);
    const toSun = std.normalize(d.vec3f(0, shot.$.lamp, 0) - point);
    const sun = sunAt(point) * home();
    const facing = -std.dot(eye, normal);
    const bounce = std.reflect(eye, normal);
    const mirror = skyIn(bounce, shot.$.tilt * 0.6) * SUNLIGHT + NIGHT * 4;
    const ambient = ambientAt(point, normal, toSun);
    const lit = std.saturate(std.dot(normal, toSun));
    const half = std.normalize(toSun - eye);
    if (kind === STEEL) {
      const held = inEgg(point);
      // Brushed along its length, and so far off that the air lies over it
      const brushed = perlin3d.sample(d.vec3f(point.x * 70, point.yz * 1.2)) * 0.13;
      const n = std.normalize(normal + d.vec3f(brushed, brushed * 0.4, 0));
      const back = std.reflect(eye, n);
      const open = std.mix(0.22, 1, std.smoothstep(-0.25, 0.35, back.y));
      const above =
        skyIn(d.vec3f(back.x, std.abs(back.y) * 0.8 + 0.12, back.z), d.f32(0)) * (SUNLIGHT * open);
      const steel =
        std.mix(above, d.vec3f(std.dot(above, d.vec3f(0.3, 0.55, 0.15))), 0.7) *
          (0.8 + brushed * 1.6) *
          (0.45 + 0.55 * std.saturate(n.y + 0.4)) +
        sun * d.vec3f(0.5, 0.49, 0.47) * (glint(n, half, d.f32(22)) * 0.6 + lit * 0.05) +
        yolkIn(held, pitched(back, shot.$.carried.w), d.f32(1.6)) * 0.3 +
        NIGHT * 3;
      const veil =
        1 - std.exp(std.max(std.distance(point, cameras.current.$.position) - 2.6, 0) * -0.13);
      return std.mix(steel, skyIn(eye, shot.$.tilt) * (SUNLIGHT * GRADUATED), veil);
    }
    if (kind === SHELL) {
      const speck = perlin3d.sample(point * 60) * 0.06;
      // The yolk shines through its shell, as a lamp through paper
      const inner = std.exp(
        std.distance(point, d.vec3f(0, std.min(shot.$.drop.x, shot.$.shells.y), 0)) * -4,
      );
      const lantern = d.vec3f(1, 0.4, 0.13) * (inner * 0.05 * (0.4 + 0.6 * std.saturate(facing)));
      return (
        d.vec3f(0.86, 0.6, 0.42) * (1 + speck) * (sun * lit * 0.3 + ambient * 1.6) +
        lantern * (1 + speck * 2)
      );
    }
    if (kind === RAW) {
      const wet = glint(normal, std.normalize(d.vec3f(-0.5, 0.75, 0.3) - eye), d.f32(60));
      return (
        d.vec3f(0.075, 0.024, 0.0012) * std.saturate(facing) +
        mirror * fresnel(facing, 0.05) +
        wet * 0.02
      );
    }
    const grain = perlin3d.sample(point * 90) * 0.5 + 0.5;
    return (
      d.vec3f(0.022, 0.021, 0.022) * (0.7 + grain * 0.6) * (sun * lit + ambient * 1.4) +
      mirror * fresnel(facing, 0.04) * 0.32 +
      yolkIn(point, bounce, d.f32(0.9)) * (0.07 * home()) +
      embers(point, normal) * 0.012 +
      sun * glint(normal, half, d.f32(26)) * fresnel(facing, 0.04) * 0.9
    );
  };

  const fragment = tgpu.fragmentFn({
    in: { uv: d.vec2f, pixel: d.builtin.position },
    out: d.vec4f,
  })(({ uv, pixel }) => {
    'use gpu';
    const ray = cameras.rayOf(cameras.current.$, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
    const eye = ray.direction;
    const start = ray.origin;
    const star = starAt(eye);
    // Interleaved gradient noise
    const jitter = std.fract(52.9829189 * std.fract(0.06711056 * pixel.x + 0.00583715 * pixel.y));

    let reach = d.f32(FAR);
    let what = d.i32(-1);
    let color = d.vec3f();

    // The skillet, the spatula and the shells
    let t = d.f32(0.2);
    for (let i = d.u32(0); i < STEPS.iron; i++) {
      const away = iron.field(start + eye * t);
      if (away < 0.0007 * t) {
        reach = t;
        what = 0;
        break;
      }
      t += away;
      if (t > FAR) {
        break;
      }
    }

    // The floor
    const floorAt = start.y / std.max(-eye.y, 1e-4);
    const ground = start + eye * floorAt;
    if (eye.y < 0 && floorAt < reach && std.distance(ground.xz, PAN.middle) < PAN.floor + 0.02) {
      reach = floorAt;
      what = 1;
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
        what = 2;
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
          what = 3;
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
    if (what < 0) {
      const risen = std.asin(-eye.z * std.sin(shot.$.tilt) + eye.y * std.cos(shot.$.tilt));
      if (risen < 0) {
        color = seaBelow(start, eye);
      } else {
        color = heavens(eye, risen, star.seed.xy, star.disc);
      }
    } else if (what === 0) {
      color = shadeIron(point, eye);
    } else if (what === 1) {
      color = shadeOil(point, eye);
    } else if (what === 2) {
      color = shadeYolk(onEgg, eggEye, yolkNormal);
    } else if (what === 3) {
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
      let light = d.vec3f();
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
        const sun = sunAt(here) * (home() * clear(here) * lobe * std.smoothstep(0, 0.35, lamp));
        const kept = 1 - std.exp(-thick * step);
        light += (sun + sky) * (left * kept);
        left *= 1 - kept;
      }
      color = color * left + light;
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

import { bindings, cameras, skies } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { common, d, std, tgpu, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import { CRUISE, EARTH, toSphere, type Atmosphere } from './atmosphere.ts';
import { type Room } from './cabin.ts';
import { opening, PANE } from './shape.ts';
import type { Fittings } from './fittings.ts';
import { createGlass } from './glass.ts';
import { AURORA, outOf, STORM, type Light, type Meter, type View } from './views.ts';
import type { Weather } from './weather.ts';

const EYE = EARTH + CRUISE;
/** Radius of the sun's disc in radians: three and a half times life, as a long lens shows it. */
const DISC = 0.0165;
/** How much of its height the air's bending leaves a sun on the horizon. */
const SQUASH = 0.78;
const PI = Math.PI;

const rayAt = (uv: d.v2f) => {
  'use gpu';
  return cameras.rayOf(cameras.current.$, d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2));
};

export interface PictureOptions {
  readonly air: Atmosphere;
  readonly meter: Meter;
  readonly weather: Weather;
  readonly room: Room;
  readonly fittings: Fittings;
  readonly camera: cameras.CustomCamera;
  readonly format: GPUTextureFormat;
  /** `'use gpu'`: the weather's own picture, drawn smaller, at 0 to 1 over the screen. */
  readonly clouds: (uv: d.v2f) => d.v4f;
  /** The targets `clouds` and the room's signs read. */
  readonly shared: readonly bindings.Shareable[];
}

/** Draws the clouds at their own size, then the cabin and everything through its windows. */
export function createPicture(root: TgpuRoot, options: PictureOptions) {
  const { air, meter, weather, room, fittings, camera, format, clouds } = options;
  const { views, lights } = meter;
  const glass = createGlass({ sample: weather.sample });
  const starAt = skies.stars({ cells: 150, chance: 0.2, size: 0.62 });

  const drawClouds = tgpu.fragmentFn({
    in: { uv: d.vec2f, at: d.builtin.position },
    out: d.vec4f,
  })(({ uv, at }) => {
    'use gpu';
    const ray = rayAt(uv);
    const p = ray.origin + ray.direction * ((PANE - ray.origin.z) / ray.direction.z);
    const place = room.placeOf(p.xy);
    const index = place.index;
    if (index < 0 || ray.direction.z > -0.01) return d.vec4f(0, 0, 0, 1);
    const q = place.local;
    const view = views.$[index];
    if (opening(q) > 0.03 || q.y > view.edge + 0.03) return d.vec4f(0, 0, 0, 1);
    // Each pixel of four marches its own quarter step, and the taps that read them add them up
    const jitter = (d.f32((d.u32(at.x) & 1) * 2 + (d.u32(at.y) & 1)) + 0.5) / 4;
    const dir = std.normalize(outOf(view, ray.direction));
    return weather.seen(index, view, lights.$[index], dir, room.cabin.$.time, jitter);
  });

  /** The sea under the haze, with the sun's path on it, or a country's lamps at night. */
  const ground = (
    index: number,
    view: d.Infer<typeof View>,
    light: d.Infer<typeof Light>,
    dir: d.v3f,
    t: number,
  ) => {
    'use gpu';
    const at = d.vec3f(0, EYE, 0) + dir * t;
    const up = std.normalize(at);
    const flat = at.xz + view.travel;
    const slant = std.saturate(std.dot(up, dir * -1));
    const through = air.transmittance(d.f32(EARTH), std.max(slant, 0.002));
    const beyond = air.transmittance(d.f32(EYE), std.max(-dir.y, 0.0));
    const clear = std.saturate(through / std.max(beyond, d.vec3f(1e-3)));
    if (index === AURORA) {
      const towns = std.smoothstep(0.48, 0.78, weather.sample(d.vec3f(flat.x, 5, flat.y) / 110).z);
      const far = std.exp(-t * 0.0062);
      // Lamps on a grid that coarsens with distance and slant, so each stays a round pixel or two
      const wide = t * 0.0046;
      const size = std.exp2(std.floor(std.log2(d.vec2f(wide, wide / std.max(slant, 0.02)))));
      const cell = std.floor(flat / size);
      randf.seed2(cell + size * 3.7);
      const spots = randf.sample();
      const lit = d.vec2f(randf.sample(), randf.sample()) * 0.6 + 0.2;
      // Many faint lamps, a few bright ones
      const power = std.pow(randf.sample(), 3);
      const off = ((flat - (cell + lit) * size) * d.vec2f(1, slant)) / t;
      const dot = std.smoothstep(0.0006 + 0.0008 * power, 0.0002, std.length(off));
      const road = std.abs(weather.sample(d.vec3f(flat.x, 31, flat.y) / 160).z - 0.5);
      const lined = std.smoothstep(0.03, 0, road) * 0.5;
      const lamps =
        dot * std.step(1 - towns * towns * 0.85 - lined * 0.5 - 0.01, spots) * (0.7 + 6 * power);
      const warm = std.mix(d.vec3f(1, 0.5, 0.16), d.vec3f(1, 0.82, 0.55), spots);
      return (warm * lamps + d.vec3f(0.12, 0.05, 0.016) * (towns * towns + lined * 0.4)) * far;
    }
    const chop = weather.sample(d.vec3f(flat.x, 3, flat.y) / 7).w - 0.5;
    const half = std.normalize(view.sun - dir);
    const tilt = std.max(std.dot(half, up), 1e-3);
    const slope = (1 - tilt * tilt) / (tilt * tilt);
    const rough = 0.012 + chop * 0.012;
    const spread = std.exp(-slope / std.max(rough, 0.002)) / (PI * 0.012);
    const fresnel = 0.02 + 0.98 * std.pow(1 - std.saturate(std.dot(half, dir * -1)), 5);
    const mu = std.dot(up, view.sun);
    const sun = air.sunlight(d.f32(EARTH) + 0.05, mu) * light.exposure;
    const path = sun * std.min((spread * fresnel) / (4 * std.max(slant, 0.05)), 5) * 0.6;
    const mirrored = std.normalize(std.reflect(dir, up) + d.vec3f(0, 0.12, 0));
    const sky = air.skyAt(index, mirrored, view.sun) * light.exposure;
    const sheen = 0.02 + 0.6 * std.pow(1 - slant, 5);
    const deep = d.vec3f(0.006, 0.026, 0.045) * (sun * std.max(mu, 0) + light.top * 1.2);
    return (path + sky * sheen + deep * (1 + chop * 0.3)) * clear;
  };

  /** How far a bolt strays at height `y`. */
  const bend = (y: number, seed: number, lane: number) => {
    'use gpu';
    const wide = weather.sample(d.vec3f(y * 2.2, seed, lane)).z - 0.5;
    const fine = weather.sample(d.vec3f(y * 5.1, seed, lane + 0.3)).w - 0.5;
    return wide * 0.07 + fine * 0.011;
  };

  /** A forked bolt in front of the storm, standing at `which.x`, and its flash in the air. */
  const bolt = (dir: d.v3f, which: d.v2f) => {
    'use gpu';
    const at = dir.xy / std.max(-dir.z, 0.2);
    const x = at.x - which.x;
    const seed = which.y * 0.21;
    const trunk = std.abs(x - bend(at.y, seed, 0.1));
    const fork = std.max(-0.012 - at.y, 0);
    const arm = std.abs(
      x - bend(at.y, seed, 0.1) - fork * 0.75 - bend(at.y, seed, 0.6) * std.min(fork * 20, 1),
    );
    const reach = std.smoothstep(0.05, 0.02, at.y) * std.smoothstep(-0.13, -0.1, at.y);
    const split = std.step(at.y, -0.012) * std.smoothstep(-0.085, -0.05, at.y) * 0.6;
    const core =
      std.smoothstep(0.0021, 0.0006, trunk) + std.smoothstep(0.0015, 0.0004, arm) * split;
    const halo = std.exp(-trunk * 70) * 0.3 + std.exp(-trunk * 14) * 0.08;
    return d.vec3f(0.72, 0.74, 1) * ((core * 5 + halo) * reach + 0.02);
  };

  /** Everything beyond the glass of window `index` along the cabin direction `ray`. */
  const outside = (index: number, uv: d.v2f, from: d.v3f, ray: d.v3f, star: d.v4f) => {
    'use gpu';
    const view = views.$[index];
    const light = lights.$[index];
    const dir = std.normalize(outOf(view, ray));
    let color = air.skyAt(index, dir, view.sun) * light.exposure;
    const t = toSphere(d.f32(EYE), dir.y, d.f32(EARTH));
    if (t > 0) {
      color += ground(index, view, light, dir, t);
    } else {
      const dark = std.saturate(1 - std.dot(color, d.vec3f(1.4)));
      color += star.xyz * (star.w * dark * dark * std.smoothstep(-0.03, 0.12, dir.y) * 1.3);
      const side = std.normalize(std.cross(view.sun, d.vec3f(0, 1, 0)));
      const lift = std.cross(side, view.sun);
      const low = std.smoothstep(0.1, -0.02, view.sun.y);
      const off = d.vec2f(std.dot(dir, side), std.dot(dir, lift) / std.mix(1, SQUASH, low));
      const r = std.length(off) / DISC;
      if (std.dot(dir, view.sun) > 0 && r < 1.1) {
        const limb = std.sqrt(std.max(1 - r * r, 0));
        const shown = air.transmittance(d.f32(EYE), dir.y) * light.exposure;
        color += shown * ((0.45 + 0.55 * limb) * 9 * std.smoothstep(1.03, 0.97, r));
      }
    }
    // Airglow: a thin green shell over the night's horizon, and the haze that hides the line
    const shell = 0.25 + 1.1 * std.exp(-std.abs(dir.y - 0.02) * 24);
    color += view.glow * (light.exposure * shell * std.smoothstep(-0.13, -0.05, dir.y));
    // Forward haze round the sun, wider than the tables resolve
    const near = std.saturate(std.dot(dir, view.sun));
    color +=
      light.sun *
      (0.05 * std.pow(near, 180) + 0.012 * std.pow(near, 24)) *
      std.smoothstep(-0.09, -0.04, dir.y);
    const cloud = clouds(uv);
    color = color * cloud.w + cloud.xyz;
    if (index === STORM) {
      // Under its towers the day has no colour left
      const grey = std.dot(color, d.vec3f(0.3, 0.55, 0.15));
      color = std.mix(d.vec3f(grey), color, 0.55) * d.vec3f(0.6, 0.7, 0.84);
      if (view.flash > 0.01) color += bolt(dir, view.bolt) * view.flash;
    }
    const bolted = fittings.seen(index, view, light, from, ray);
    return std.mix(color, bolted.xyz, bolted.w);
  };

  const drawCabin = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
    'use gpu';
    const ray = rayAt(uv);
    const p = ray.origin + ray.direction * ((PANE - ray.origin.z) / ray.direction.z);
    const index = std.max(room.placeOf(p.xy).index, 0);
    // Stars read derivatives, so find them before any branch
    const star = starAt(std.normalize(outOf(views.$[AURORA], ray.direction)));
    const tint = std.mix(d.vec3f(1, 0.78, 0.58), d.vec3f(0.7, 0.82, 1), star.seed.y);
    const starlight = d.vec4f(tint * (0.1 + 2.4 * std.pow(star.seed.x, 7)), star.disc);

    const hit = room.trace(ray.origin, ray.direction);
    let color = d.vec3f();
    if (hit.y > 0.5) {
      color = room.shade(d.u32(hit.y), ray.origin + ray.direction * hit.x, ray.direction);
    } else {
      const view = views.$[index];
      const light = lights.$[index];
      const q = d.vec2f(p.x - view.x, p.y);
      const spot = std.select(
        d.vec2f(9),
        ray.origin.xy - view.sunIn.xy * ((ray.origin.z - PANE) / view.sunIn.z) - d.vec2f(view.x, 0),
        view.sunIn.z < -0.03,
      );
      const pane = glass(
        d.f32(index),
        q,
        spot,
        light.sun,
        light.sky,
        room.cabin.$.frost,
        opening(q),
      );
      color = outside(index, uv, d.vec3f(q, PANE), ray.direction, starlight) * pane.w + pane.xyz;
      // The gap between the sheets darkens the view at its edge
      color *= std.mix(
        0.35,
        1,
        std.smoothstep(0.002, -0.022, std.max(opening(q), q.y - view.edge)),
      );
    }
    color += room.shafts(ray.origin, ray.direction, hit.x);
    return d.vec4f(color, 1);
  });

  const fill = root.pipe(camera.inject());
  const cloudPipeline = fill.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: drawClouds,
    targets: { format },
  });
  const shared = bindings.share(root, options.shared);
  const cabinPipeline = fill.pipe(shared.inject()).createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: drawCabin,
    targets: { format },
  });

  return {
    drawClouds(pass: TgpuRenderCommands) {
      pass.setPipeline(cloudPipeline);
      pass.draw(3);
    },
    drawCabin(pass: TgpuRenderCommands) {
      pass.setPipeline(cabinPipeline);
      shared.bind(pass);
      pass.draw(3);
    },
  };
}

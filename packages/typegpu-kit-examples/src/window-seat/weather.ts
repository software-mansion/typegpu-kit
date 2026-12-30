import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { EARTH, CRUISE, type Atmosphere } from './atmosphere.ts';
import { AURORA, STORM, type Light, type View } from './views.ts';

const PI = Math.PI;
const FORMAT = 'rgba8unorm';
/** Texels along each edge of the noise, which tiles. */
const SIZE = 64;

/** Kilometres clouds are drawn to. */
const FAR = 190;
const STEPS = 44;
const SUN_STEPS = 4;
/** Extinction a kilometre inside a full cloud. */
const THICK = 5.5;

/** The storm front: how far off its towers stand, how far apart, their feet's radius and height. */
const TOWER = { ahead: 78, apart: 23, radius: 5.6, base: 3, top: 14.6 };

/** Where the aurora's curtains hang, in kilometres, and how many samples cross them. */
const CURTAIN = { low: 96, high: 210, steps: 26 };
const LOWER = d.vec3f(0.08, 1, 0.42);
const UPPER = d.vec3f(0.62, 0.12, 0.75);

const phase = (mu: number, g: number) => {
  'use gpu';
  const g2 = g * g;
  return (1 - g2) / (4 * PI * std.pow(std.max(1 + g2 - 2 * g * mu, 1e-4), 1.5));
};

export type Weather = ReturnType<typeof createWeather>;

/** Clouds, a storm and an aurora, marched through a small tiling noise baked once. */
export function createWeather(root: TgpuRoot, air: Atmosphere) {
  const noise = root
    .createTexture({ size: [SIZE, SIZE, SIZE], format: FORMAT, dimension: '3d' })
    .$usage('sampled', 'storage');
  const noiseOut = noise.createView(d.textureStorage3d(FORMAT));
  const noiseView = noise.createView(d.texture3d(d.f32));
  const tiled = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    addressModeW: 'repeat',
  });

  /** One minus the distance to the nearest of a point a cell, over `cells` cells that wrap. */
  const billow = (p: d.v3f, cells: number) => {
    'use gpu';
    const at = p * cells;
    const cell = std.floor(at);
    let near = d.f32(1);
    for (let k = d.u32(0); k < 27; k++) {
      const step = d.vec3f(d.f32(k % 3), d.f32(std.intdiv(k, 3) % 3), d.f32(std.intdiv(k, 9))) - 1;
      const home = cell + step;
      const wrapped = home - std.floor(home / cells) * cells;
      randf.seed3(wrapped + cells * 7.31);
      const point = d.vec3f(randf.sample(), randf.sample(), randf.sample());
      near = std.min(near, std.length(home + point - at));
    }
    return 1 - near;
  };

  /** Smooth noise between random values at the corners of `cells` cells that wrap. */
  const swell = (p: d.v3f, cells: number) => {
    'use gpu';
    const at = p * cells;
    const cell = std.floor(at);
    const f = at - cell;
    const w = f * f * (3 - f * 2);
    let sum = d.f32(0);
    for (let k = d.u32(0); k < 8; k++) {
      const corner = d.vec3f(d.f32(k & 1), d.f32((k >>> 1) & 1), d.f32((k >>> 2) & 1));
      const home = cell + corner;
      randf.seed3(home - std.floor(home / cells) * cells + cells * 3.17);
      const near = std.mix(1 - w, w, corner);
      sum += randf.sample() * near.x * near.y * near.z;
    }
    return sum;
  };

  const ripple = (p: d.v3f, cells: number) => {
    'use gpu';
    return (swell(p, cells) * 4 + swell(p, cells * 2) * 2 + swell(p, cells * 4)) / 7;
  };

  const bakeNoise = tgpu.computeFn({
    workgroupSize: [4, 4, 4],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const p = (d.vec3f(gid) + 0.5) / SIZE;
    const coarse =
      billow(p, d.f32(4)) * 0.6 + billow(p, d.f32(8)) * 0.28 + billow(p, d.f32(16)) * 0.12;
    const fine = billow(p, d.f32(8)) * 0.6 + billow(p, d.f32(16)) * 0.4;
    const smooth = ripple(p, d.f32(4));
    const grain = swell(p, d.f32(32));
    std.textureStore(noiseOut.$, gid, d.vec4f(coarse, fine, smooth, grain));
  });
  const bakePipeline = root.createComputePipeline({ compute: bakeNoise });

  const sample = (p: d.v3f) => {
    'use gpu';
    return std.textureSampleLevel(noiseView.$, tiled.$, p, 0);
  };

  /** Cloud at `flat` kilometres across and `h` kilometres up, 0 to 1. */
  const cloudAt = (kind: number, deck: d.v4f, flat: d.v2f, travel: d.v2f, h: number) => {
    'use gpu';
    const here = flat + travel;
    let density = d.f32(0);
    const level = (h - deck.x) / (deck.y - deck.x);
    if (level > 0 && level < 1.05) {
      const broad = sample(d.vec3f(here.x, 11, here.y) / (deck.w * 4.7)).z;
      const shape = sample(d.vec3f(here.x, h * 1.25, here.y) / (deck.w * 1.9));
      const detail = sample(d.vec3f(here.y, h * 1.5, here.x) / (deck.w * 0.52));
      const crown = shape.x * 0.72 + (broad - 0.5) * 1.05 + deck.z - 0.28;
      density = (crown - level) * 3.2 - (1 - detail.y) * 0.95 * std.saturate(level * 1.6);
      density = std.saturate(density) * std.smoothstep(0, 0.08, level);
    }
    if (kind === STORM) {
      const slot = std.round((flat.x + travel.x) / TOWER.apart);
      // Every other tower stands farther back and lower
      const odd = std.abs(slot % 2);
      const off = d.vec2f(flat.x + travel.x - slot * TOWER.apart, flat.y + TOWER.ahead + odd * 13);
      const rise = (h - TOWER.base) / (TOWER.top - odd * 2.3 - TOWER.base);
      if (rise > 0 && rise < 1.1) {
        const lump = sample(d.vec3f(here.x, h * 0.9, off.y) / 17);
        const small = sample(d.vec3f(off.y, h, here.x) / 6.4);
        // A waist, then an anvil where the air stops rising
        const anvil = std.smoothstep(0.72, 0.98, rise) * 7;
        const wide = TOWER.radius * (1.18 - rise * 0.5) + anvil;
        const edge = wide + (lump.x - 0.45) * 9.5 - std.length(off * d.vec2f(0.8, 1));
        const body = edge * 0.6 - (1 - small.y) * 1.35;
        const lid = std.smoothstep(1.06, 0.92, rise + (lump.z - 0.5) * 0.16);
        density = std.max(density, std.saturate(body) * lid);
      }
    }
    return density;
  };

  /** Height over the sea `t` kilometres along `dir`, which the planet curves away under. */
  const heightAt = (dir: d.v3f, t: number) => {
    'use gpu';
    return CRUISE + dir.y * t + (t * t * (1 - dir.y * dir.y)) / (2 * EARTH);
  };

  const clouds = (
    index: number,
    kind: number,
    view: d.Infer<typeof View>,
    light: d.Infer<typeof Light>,
    dir: d.v3f,
    jitter: number,
  ) => {
    'use gpu';
    const deck = view.deck;
    let start = d.f32(0);
    let stop = d.f32(FAR);
    // Where the ray sinks into the deck
    const drop = CRUISE - deck.y;
    const a = (1 - dir.y * dir.y) / (2 * EARTH);
    const disc = dir.y * dir.y - 4 * a * drop;
    let meets = dir.y < 0 && disc > 0;
    if (meets) {
      const root1 = (-dir.y - std.sqrt(disc)) / (2 * a);
      start = root1;
      stop = std.min(FAR, start + (deck.y - deck.x) / std.max(-dir.y, 0.02));
    }
    if (kind === STORM) {
      const across = std.max(-dir.z, 0.3);
      if (!meets) stop = (TOWER.ahead + 28) / across;
      start = std.min(std.select(d.f32(1e3), start, meets), (TOWER.ahead - 13) / across);
      meets = true;
    }
    if (!meets || start > FAR) return d.vec4f(0, 0, 0, 1);

    const mu = std.dot(dir, view.sun);
    const forward = phase(mu, d.f32(0.72)) * 0.7 + phase(mu, d.f32(-0.2)) * 0.45;
    const haze = air.skyAt(index, dir, view.sun) * light.exposure;
    const ratio = stop / std.max(start, 0.5);
    let color = d.vec3f();
    let left = d.f32(1);
    let before = start;
    for (let i = d.u32(0); i < STEPS; i++) {
      const t = std.max(start, 0.5) * std.pow(ratio, (d.f32(i) + jitter) / STEPS);
      const step = std.max(t - before, 0.02);
      before = t;
      const h = heightAt(dir, t);
      const flat = dir.xz * t;
      const density = cloudAt(kind, deck, flat, view.travel, h);
      if (density > 0.01) {
        let depth = d.f32(0);
        let reach = d.f32(0.16);
        for (let k = d.u32(0); k < SUN_STEPS; k++) {
          const at = flat + view.sun.xz * reach;
          depth += cloudAt(kind, deck, at, view.travel, h + view.sun.y * reach) * reach * 0.8;
          reach *= 2.1;
        }
        const level = std.saturate((h - deck.x) / (deck.y - deck.x));
        // Two octaves of scattering: the light that went straight in, and what wandered
        const direct = std.exp(-depth * THICK) * forward + std.exp(-depth * THICK * 0.22) * 0.055;
        const powder = 1 - std.exp(-density * 3.5);
        const sun = air.sunlight(d.f32(EARTH) + h, view.sun.y - 0.0001) * light.exposure;
        let lit = sun * (direct * (0.45 + powder * 0.75) * 1.5);
        lit += light.top * (0.3 + 0.85 * level) + light.sky * 0.2;
        if (kind === STORM) {
          // Its own anvils keep most of the sun off
          lit *= d.vec3f(0.36, 0.41, 0.52);
          const slot = std.round((flat.x + view.travel.x) / TOWER.apart);
          const off = d.vec3f(
            flat.x + view.travel.x - slot * TOWER.apart - 1.2,
            h - 8.6,
            flat.y + TOWER.ahead + std.abs(slot % 2) * 13 - 3,
          );
          lit += d.vec3f(0.55, 0.62, 1) * (view.flash * 5 * std.exp(-std.dot(off, off) * 0.07));
        }
        const kept = std.exp(-density * THICK * step);
        // Air between here and there turns the far clouds the colour of the horizon
        const clear = std.exp(d.vec3f(1.8e-3, 3.9e-3, 8.6e-3) * -t);
        color += (lit * clear + haze * (1 - clear)) * ((1 - kept) * left);
        left *= kept;
        if (left < 0.012) break;
      }
    }
    return d.vec4f(color, left);
  };

  /** Curtains of light over the night side, as long rays that ripple along the horizon. */
  const aurora = (dir: d.v3f, travel: d.v2f, time: number, jitter: number) => {
    'use gpu';
    if (dir.y < -0.03) return d.vec4f(0, 0, 0, 1);
    let color = d.vec3f();
    for (let i = d.u32(0); i < CURTAIN.steps; i++) {
      const up = (d.f32(i) + jitter) / CURTAIN.steps;
      const h = CURTAIN.low + (CURTAIN.high - CURTAIN.low) * up * up;
      // Curvature brings the low rays down to it sooner
      const a = (1 - dir.y * dir.y) / (2 * EARTH);
      const t = (-dir.y + std.sqrt(dir.y * dir.y + 4 * a * (h - CRUISE))) / (2 * a);
      const at = dir.xz * t + d.vec2f(travel.x * 1.5, 0);
      const bend = sample(d.vec3f(at / 1900, time * 0.012)).z - 0.5;
      const fold = sample(d.vec3f(at.yx / 640, time * 0.02 + 0.4)).z - 0.5;
      const line = at.y / 340 + bend * 2.6 + fold * 0.7;
      const sheet = std.pow(1 - std.abs(std.fract(line) * 2 - 1), 14);
      const rays = sample(d.vec3f(at.x / 330 + fold * 0.4, 0.3, time * 0.03)).x;
      const fade = std.exp(-up * 3.1) * std.smoothstep(0, 0.05, up);
      const tint = std.mix(LOWER, UPPER, std.smoothstep(0.18, 0.75, up));
      color += tint * (sheet * fade * (0.25 + 1.6 * rays * rays));
    }
    const veil = std.smoothstep(-0.02, 0.04, dir.y) * std.smoothstep(1.2, 0.3, dir.y);
    return d.vec4f((color * (veil * 11)) / CURTAIN.steps, 1);
  };

  return {
    sample,
    bake(pass: TgpuComputePass) {
      bakePipeline.with(pass).dispatchWorkgroups(SIZE / 4, SIZE / 4, SIZE / 4);
    },

    /** Light the weather adds in front of the sky along `dir`, and the share of sky it lets by. */
    seen: (
      index: number,
      view: d.Infer<typeof View>,
      light: d.Infer<typeof Light>,
      dir: d.v3f,
      time: number,
      jitter: number,
    ) => {
      'use gpu';
      if (index === AURORA) return aurora(dir, view.travel, time, jitter);
      return clouds(index, index, view, light, dir, jitter);
    },
  };
}

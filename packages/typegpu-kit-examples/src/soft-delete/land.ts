import { cameras, passes } from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Fleet } from './canopy.ts';
import { windAt } from './air.ts';
import { BIN, heightAt, slopeAt } from './ground.ts';
import { hazed, SKYLIGHT, SUN, SUNLIGHT } from './light.ts';
import { sunOn } from './shade.ts';

/** Rings and spokes of the mesh, which fans out from below the camera. */
const RINGS = 180;
const SPOKES = 200;
const HUB = [0, 150] as const;
const NEAR = 20;
const FAR = 2600;
const SPREAD = 1.5;

const rgb = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const GRASS = rgb(0.3, 0.43, 0.17);
const MOWN = rgb(0.38, 0.5, 0.2);
const WHEAT = rgb(0.72, 0.53, 0.25);
const PLOUGHED = rgb(0.36, 0.25, 0.21);
const CLOVER = rgb(0.2, 0.36, 0.2);
const LAVENDER = rgb(0.42, 0.31, 0.53);
const HEDGE = rgb(0.09, 0.17, 0.1);
const CHALK = rgb(1, 0.97, 0.88);
const TARGET = rgb(0.95, 0.27, 0.14);

const Ground = d.struct({ position: d.vec4f, world: d.vec3f });

/** The nearest two field centres to a place: distance to their border, and the field's number. */
const fieldAt = (p: d.v2f) => {
  'use gpu';
  const cell = std.floor(p);
  let least = d.f32(9);
  let centre = d.vec2f(0);
  let id = d.vec2f(0);
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      const at = cell + d.vec2f(d.f32(x), d.f32(y));
      randf.seed2(at);
      const c = at + 0.5 + (d.vec2f(randf.sample(), randf.sample()) - 0.5) * 0.75;
      const off = p - c;
      const far = std.max(
        std.abs(off.x) * 0.9 + std.abs(off.y) * 0.25,
        std.abs(off.y) + std.abs(off.x) * 0.15,
      );
      if (far < least) {
        least = far;
        centre = d.vec2f(c);
        id = d.vec2f(at);
      }
    }
  }
  let border = d.f32(9);
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      const at = cell + d.vec2f(d.f32(x), d.f32(y));
      if (std.length(at - id) < 0.5) continue;
      randf.seed2(at);
      const c = at + 0.5 + (d.vec2f(randf.sample(), randf.sample()) - 0.5) * 0.75;
      const off = p - c;
      const far = std.max(
        std.abs(off.x) * 0.9 + std.abs(off.y) * 0.25,
        std.abs(off.y) + std.abs(off.x) * 0.15,
      );
      border = std.min(border, far - least);
    }
  }
  randf.seed2(id + 31);
  return d.vec4f(border, randf.sample(), centre);
};

/** Coverage of a line `half` units to each side, at `off` units from its middle. */
const painted = (off: number, half: number, blur: number) => {
  'use gpu';
  return 1 - std.smoothstep(half - blur, half + blur, std.abs(off));
};

/** The meadow with its landing target, the fields round it, and the hills behind. */
export function createLand(root: TgpuRoot, { air }: Fleet) {
  const corners: number[] = [];
  for (let r = 0; r < RINGS; r++) {
    for (let s = 0; s < SPOKES; s++) {
      const a = r * (SPOKES + 1) + s;
      const b = a + SPOKES + 1;
      corners.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  const indices = root.createBuffer(d.arrayOf(d.u32, corners.length), corners).$usage('index');

  return passes.drawing({
    label: 'land',
    Vertex: Ground,
    indices,
    draw: (pass) => pass.drawIndexed(corners.length),
    at: (vertexIndex) => {
      'use gpu';
      const spoke = d.f32(vertexIndex % (SPOKES + 1)) / SPOKES;
      const ring = d.f32(std.intdiv(vertexIndex, d.u32(SPOKES + 1))) / RINGS;
      const angle = (spoke * 2 - 1) * SPREAD;
      const reach = NEAR * std.pow(FAR / NEAR, ring);
      const x = HUB[0] + std.sin(angle) * reach;
      const z = HUB[1] - std.cos(angle) * reach;
      const world = d.vec3f(x, heightAt(x, z), z);
      return Ground({ position: cameras.toClip(world), world });
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const eye = cameras.current.$.position;
      const p = world.xz;
      const wide = std.length(std.fwidth(p));
      const fromBin = p - d.vec2f(BIN.x, BIN.z);
      const away = std.length(fromBin);
      const patch = perlin2d.sample(p * 0.11);
      const blades = perlin2d.sample(p * 1.7) * std.saturate(1.2 - wide * 1.5);
      const tufts = perlin2d.sample(p * 0.55) * std.saturate(1.4 - wide * 0.5);

      // The mown meadow in stripes, then fields behind hedges
      const stripe = std.sin((p.x * 0.8 + p.y * 0.28) * 0.95);
      const mown = std.mix(MOWN * 0.86, MOWN * 1.12, std.smoothstep(-0.12, 0.12, stripe));
      const field = fieldAt((p + patch * 2) * 0.021 + 40.3);
      const kind = field.y;
      let crop = std.mix(GRASS, CLOVER, std.saturate(patch + 0.5));
      if (kind > 0.8) {
        crop = d.vec3f(WHEAT);
      } else if (kind > 0.62) {
        crop = d.vec3f(PLOUGHED);
      } else if (kind > 0.5) {
        crop = d.vec3f(LAVENDER);
      } else if (kind > 0.3) {
        crop = std.mix(WHEAT, GRASS, 0.5);
      }
      const lean = kind * 40;
      const rows = std.sin((p.x * std.cos(lean) + p.y * std.sin(lean)) * 2.1);
      crop *= 1 + rows * 0.16 * std.saturate(1.3 - wide * 1.1);
      crop = std.mix(crop, HEDGE, 1 - std.smoothstep(0.018, 0.03 + wide * 0.02, field.x));
      const meadow = std.smoothstep(47, 49, away + tufts * 3 + patch * 9);
      let albedo = std.mix(mown, crop, meadow);
      albedo *= 1 + blades * 0.35 + tufts * 0.2;

      // Rings painted on the grass, as skydivers land on
      const blur = wide * 0.7 + 0.04;
      const worn = 0.86 + 0.3 * tufts;
      albedo = std.mix(albedo, CHALK, painted(away - 19.5, 0.9, blur) * worn);
      albedo = std.mix(albedo, TARGET, painted(away - 13, 1.5, blur) * worn);
      albedo = std.mix(albedo, CHALK, painted(away - 6.8, 1.3, blur) * worn);

      // Gusts run over the grass and lay it down, which shows its pale side
      const time = air.$.time;
      const swell = perlin2d.sample((p + d.vec2f(time * 5.2, time * 3)) * d.vec2f(0.045, 0.07));
      const puff = std.length(windAt(air.$, d.vec3f(p.x, world.y + 2, p.y)) - air.$.wind);
      const bent =
        std.smoothstep(0.05, 0.45, swell) * 0.32 * std.min(std.length(air.$.wind) * 1.6, 1.6);
      const laid = bent + std.smoothstep(1.4, 9, puff) * 0.75;
      albedo *= 1 + laid * (0.75 + blades);

      let n = slopeAt(p.x, p.y);
      n = std.normalize(n + d.vec3f(tufts, 0, blades) * 0.22);
      // Grass stands up, so a low sun lights its sides more than a floor's
      const low = std.saturate(std.dot(n, SUN) * 1.5 + 0.12);
      const sun = SUNLIGHT * sunOn.$(world) * low * 1.25;
      const toward = std.normalize(world - eye);
      const glow = std.pow(std.saturate(std.dot(toward, SUN)), 5) * 1.1;
      const color = albedo * (sun * (1 + glow) + SKYLIGHT * (0.55 + 0.35 * n.y));
      return d.vec4f(hazed(color, world, eye), 1);
    },
  });
}

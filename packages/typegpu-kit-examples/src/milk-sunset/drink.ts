// The drink along a ray: the sky the milk makes, what floats in it and the liqueur under it

import { d, std, type TgpuUniform } from 'typegpu';
import { fresnel, type Counter } from './counter.ts';
import { BASE, INNER, LENS, SEA, TOP, toWall, type Noise, type World } from './glass.ts';
import { Bands, FATTY, FINE, INKY, mie, rayleigh, seen, through, type Light } from './light.ts';
import { SETTLED, type Milk } from './milk.ts';
import { ICE, NOTHING, OLIVE, SAIL, type Things } from './things.ts';

/**
 * The drink's own index as the picture draws what floats in it. A true 1.36 would stretch the sun
 * and the boat to twice their width, as a full glass does.
 */
export const EASED = 1.09;
/** Steps through the drink, and the longest of them. */
const MARCH = 60;
const STRIDE = 0.078;
/** Steps after which a dense plume no longer shortens them, so a ray still gets across. */
const CLOSER = 32;
/** Radiance of the sun, seen through the drink. */
const SUN = 48;

export function createDrink(options: {
  readonly world: TgpuUniform<typeof World>;
  readonly noise: Noise;
  readonly milk: Milk;
  readonly light: Light;
  readonly things: Things;
  readonly counter: Counter;
}) {
  const { world, noise, milk, light, things, counter } = options;

  /** What the liqueur itself sends up: the sky's light, dimmed by the ink above a depth. */
  const sunken = (p: d.v3f) => {
    'use gpu';
    const depth = std.max(SEA - p.y, 0);
    const sky = light.glowAt(d.vec3f(p.x, SEA + 0.05, p.z));
    const sun = light.sunAt(d.vec3f(p.x, SEA + 0.03, p.z));
    return Bands({
      low: (sky.low * 0.36 + sun.low * 0.008) * std.exp(-INKY[0] * (depth * 2.8 + 0.1)),
      high: (sky.high * 0.3 + sun.high * 0.008) * std.exp(-INKY[1] * (depth * 2.8 + 0.1)),
    });
  };

  /** Light off something in the drink, by its kind. */
  const lit = (p: d.v3f, dir: d.v3f, kind: number) => {
    'use gpu';
    const n = things.normalAt(p);
    const toSun = std.normalize(world.$.torch - p);
    const sun = light.sunAt(p + n * 0.05);
    const open = light.glowAt(p + n * 0.12);
    const facing = std.dot(n, toSun);
    const edge = std.pow(1 - std.saturate(-std.dot(n, dir)), 3);
    if (kind === d.f32(ICE)) {
      // Ice passes most of the light on: the side away from the sun glows
      const inner = light.sunAt(p + toSun * 0.16);
      const cloudy = noise.at(p * 1.7).w;
      const lets = 0.008 + 0.03 * std.saturate(facing) + 0.02 * cloudy;
      const glint = std.pow(std.saturate(std.dot(std.reflect(dir, n), toSun)), 90) * 2.6;
      const far = light.glowAt(p + std.reflect(dir, n) * 0.4);
      const above = light.glowAt(d.vec3f(p.x, TOP - 0.7, p.z));
      const ice = Bands({
        low:
          sun.low * (lets + glint) +
          inner.low * d.vec4f(0.03, 0.03, 0.028, 0.026) +
          open.low * 0.5 +
          above.low * (std.saturate(n.y) * 0.7) +
          far.low * edge * 1.9 +
          0.004 +
          edge * 0.02,
        high:
          sun.high * (lets + glint) +
          inner.high * d.vec4f(0.024, 0.02, 0.018, 0.016) +
          open.high * 0.42 +
          above.high * (std.saturate(n.y) * 0.5) +
          far.high * edge * 1.9 +
          0.003 +
          edge * 0.014,
      });
      // Cubes too keep to the dark until the boat shows
      const seenBy = 0.3 + 0.7 * world.$.shown;
      return Bands({ low: ice.low * seenBy, high: ice.high * seenBy });
    }
    if (kind === d.f32(SAIL)) {
      // Canvas lets some of the sun through
      const cloth = (0.1 * std.abs(facing) + 0.02) * world.$.shown;
      const air = world.$.shown;
      return Bands({
        low: sun.low * cloth * 0.8 + (open.low * 0.6 + 0.004) * air,
        high: sun.high * cloth + (open.high * 0.7 + 0.005) * air,
      });
    }
    if (kind === d.f32(OLIVE)) {
      const day = std.smoothstep(-0.05, 0.25, facing) * 0.34;
      // A green olive, stuffed: the pimento looks out of its near side
      const red = std.smoothstep(0.95, 0.97, std.dot(n, std.normalize(d.vec3f(0.42, -0.3, 0.85))));
      const skinLow = std.mix(d.vec4f(0.3, 0.42, 0.85, 1.15), d.vec4f(0.12, 0.1, 0.1, 0.14), red);
      const skinHigh = std.mix(d.vec4f(1.1, 0.8, 0.5, 0.42), d.vec4f(0.35, 1, 1.5, 1.6), red);
      const sea = 0.75 + 0.5 * (noise.at(p * 2.2).w - 0.5);
      // After sunset the bar's own lamp makes a crescent of it
      const side = std.dot(n, d.vec3f(-0.72, 0.42, 0.55));
      const lamp = std.smoothstep(0.1, 0.6, side) * sea * 0.45;
      return Bands({
        low: (sun.low * (day * sea) + open.low * 0.9 + lamp) * skinLow,
        high: (sun.high * (day * sea) + open.high * 0.9 + lamp) * skinHigh,
      });
    }
    const wood = (std.saturate(facing) * 0.05 + 0.004) * world.$.shown;
    return Bands({
      low: sun.low * wood * 0.5 + open.low * (0.12 * world.$.shown),
      high: sun.high * wood + open.high * (0.2 * world.$.shown),
    });
  };

  /**
   * Follows a ray through the drink: scattering toward the eye at every step, off the liqueur and
   * the surface above, to whatever floats there or out through the far wall.
   */
  const drink = (from: d.v3f, along: d.v3f, jitter: number) => {
    'use gpu';
    let p = d.vec3f(from);
    let dir = d.vec3f(along);
    let left = toWall(p, dir, INNER);
    let passed = Bands({ low: d.vec4f(1), high: d.vec4f(1) });
    let low = d.vec4f();
    let high = d.vec4f();
    let start = jitter;
    // A fresh plume has edges that settled milk has not
    const longest = std.select(d.f32(STRIDE), d.f32(STRIDE * 0.5), world.$.ripple < 3.2);
    let stride = longest;
    let met = d.f32(NOTHING);
    // 1 once the surface above has turned the ray, 2 once the liqueur has
    let mirrored = d.f32(0);
    let out = false;

    for (let i = 0; i < MARCH; i++) {
      const near = things.nearest(p);
      if (near.x < 0.0022) {
        met = near.y;
        break;
      }
      let len = std.min(std.min(near.x, stride) * start, left);
      start = 1;
      // The liqueur below and the surface above end a step
      let surface = d.f32(0);
      if (dir.y < 0 && p.y + dir.y * len < SEA) {
        len = std.max((SEA - p.y) / dir.y, 0);
        surface = -1;
      }
      if (dir.y > 0 && p.y + dir.y * len > TOP) {
        len = std.max((TOP - p.y) / dir.y, 0);
        surface = 1;
      }

      const q = p + dir * (len * 0.5);
      const density = milk.at(q);
      stride = std.select(longest, d.f32(STRIDE * 0.36), density > 1.2 && i < CLOSER);
      if (density > 0.0015) {
        const cosine = std.dot(std.normalize(world.$.torch - q), dir);
        const sun = light.sunAt(q);
        const glow = light.glowAt(q);
        // A fresh plume is finer than the glow's cells: where the milk is denser than it will settle,
        // light scattered again inside it counts as sunlight that met less milk, as film clouds do
        // after Wrenninge's octaves
        const calm = world.$.milk * SETTLED.depth * 1.3 * std.exp((SEA - q.y) / SETTLED.height);
        const fresh = std.saturate((density - calm) * 0.4);
        const again = light.softAt(q);
        glow.low += again.low * fresh;
        glow.high += again.high * fresh;
        const small = rayleigh(cosine);
        const large = mie(cosine) * world.$.fat;
        const fineLow = FINE[0] * density;
        const fineHigh = FINE[1] * density;
        const fatLow = FATTY[0] * (density * world.$.fat);
        const fatHigh = FATTY[1] * (density * world.$.fat);
        const lostLow = std.exp(-(fineLow + fatLow) * len);
        const lostHigh = std.exp(-(fineHigh + fatHigh) * len);
        const lastLow = (1 - lostLow) / (FINE[0] + FATTY[0] * world.$.fat);
        const lastHigh = (1 - lostHigh) / (FINE[1] + FATTY[1] * world.$.fat);
        low +=
          passed.low *
          lastLow *
          (sun.low * (FINE[0] * small + FATTY[0] * large) +
            glow.low * (FINE[0] + FATTY[0] * world.$.fat));
        high +=
          passed.high *
          lastHigh *
          (sun.high * (FINE[1] * small + FATTY[1] * large) +
            glow.high * (FINE[1] + FATTY[1] * world.$.fat));
        passed = Bands({ low: passed.low * lostLow, high: passed.high * lostHigh });
      }
      const kept = through(d.f32(0), d.f32(0), world.$.violet * len, d.f32(0));
      passed = Bands({ low: passed.low * kept.low, high: passed.high * kept.high });
      p += dir * len;
      left -= len;

      if (surface < 0) {
        const n = things.seaNormal(p.xz);
        const back = fresnel(-std.dot(n, dir), 0.035);
        const ink = sunken(p);
        low += passed.low * ink.low * (1 - back);
        high += passed.high * ink.high * (1 - back);
        passed = Bands({ low: passed.low * back, high: passed.high * back });
        dir = std.reflect(dir, n);
        dir.y = std.max(dir.y, 0.004);
        dir = std.normalize(dir);
        p.y = SEA + 0.002;
        left = toWall(p, dir, INNER);
        mirrored = 2;
      }
      if (surface > 0) {
        // Seen from below at this slant the surface is a mirror
        const round = p.xz - world.$.drop.xz;
        const ring = std.length(round) - world.$.ripple * 0.9;
        const wave = std.sin(ring * 26) * std.exp(-ring * ring * 26 - world.$.ripple * 1.6) * 0.3;
        const outward = round / std.max(std.length(round), 0.05);
        // The first ring catches the torch
        const crest = std.exp(-((ring * 13) ** 2) - world.$.ripple * 5) * 1.6;
        low += passed.low * crest;
        high += passed.high * crest;
        dir = std.reflect(dir, std.normalize(d.vec3f(outward.x * wave, -1, outward.y * wave)));
        p.y = TOP - 0.002;
        left = toWall(p, dir, INNER);
        mirrored = std.max(mirrored, 1);
      }
      if (left < 0.0015) {
        out = true;
        break;
      }
      if (std.max(passed.low.w, passed.high.w) < 0.004) {
        break;
      }
    }

    let color = d.vec3f();
    if (met > 0) {
      const body = lit(p, dir, met);
      low += passed.low * body.low;
      high += passed.high * body.high;
    } else if (out) {
      const clear = seen(passed);
      // The torch's lens is the sun. It keeps its place, whatever the glass bends
      const to = world.$.torch - p;
      const away = std.length(to.xz);
      const at = p + dir * (away / std.max(std.length(dir.xz), 0.05));
      // Even eased, the drink widens what is behind it: narrow the lens to a round sun again
      const off = at - world.$.torch;
      const across = std.dot(off, world.$.right);
      const miss = std.length(off - world.$.right * (across * -0.27));
      const wide = std.dot(p.xz, world.$.right.xz) / INNER;
      const facing =
        std.step(0, std.dot(dir, to)) *
        std.smoothstep(0.94, 0.72, std.length(from.xz * world.$.right.xz) / INNER);
      const disc = std.smoothstep(LENS * 1.05, LENS * 0.76, miss) * std.step(mirrored, 0.5);
      const glitter = std.exp(-((miss / (LENS * 2.2)) ** 2)) * std.step(1.5, mirrored) * 1.5;
      color += clear * (SUN * facing * (disc + glitter));
      if (disc < 0.5) {
        const bent = std.normalize(dir - world.$.right * (wide * 1.3));
        color +=
          clear *
          counter.beyond(p + dir * 0.08, bent, d.f32(0)) *
          std.select(d.f32(1), d.f32(0.6), mirrored > 0);
      }
    }
    return color + seen(Bands({ low, high }));
  };

  /** Below the horizon from the side: ink, the ice under it and the light that sinks in. */
  const depths = (from: d.v3f, dir: d.v3f) => {
    'use gpu';
    const all = std.min(toWall(from, dir, INNER), (BASE - from.y) / std.min(dir.y, -1e-3));
    let far = d.f32(0);
    for (let i = 0; i < 26; i++) {
      const gap = things.ice(from + dir * far);
      if (gap < 0.004 || far > 0.9) {
        break;
      }
      far += std.max(gap, 0.006);
    }
    const ink = sunken(from + dir * 0.06);
    let low = ink.low * 0.75;
    let high = ink.high * 0.75;
    const p = from + dir * far;
    if (far < std.min(all, 0.9)) {
      const n = things.normalAt(p);
      const sky = light.glowAt(d.vec3f(p.x, SEA + 0.06, p.z));
      const depth = (SEA - p.y) * 1.6 + far * 1.5;
      const top = 0.16 + 0.2 * std.saturate(n.y + 0.4);
      low += sky.low * std.exp(-INKY[0] * depth) * top;
      high += sky.high * std.exp(-INKY[1] * depth) * top;
    }
    return seen(Bands({ low, high }));
  };

  return { drink, depths };
}
export type InDrink = ReturnType<typeof createDrink>;

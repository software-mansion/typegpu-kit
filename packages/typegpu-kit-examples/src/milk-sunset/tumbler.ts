// The picture: a ray from each pixel through the glass, the milk and the bar

import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import type { Bar } from './bar.ts';
import type { Caustics } from './caustics.ts';
import {
  BASE,
  INNER,
  LENS,
  OUTER,
  RIM,
  SEA,
  TOP,
  toWall,
  type Noise,
  type World,
} from './glass.ts';
import { Bands, FATTY, FINE, INKY, mie, rayleigh, seen, through, type Light } from './light.ts';
import type { Milk } from './milk.ts';
import { HULL, ICE, NOTHING, OLIVE, SAIL, type Things } from './things.ts';

/** Refractive index of the glass, and of the drink as its wall bends what is behind it. */
const GLASS = 1.5;
/**
 * The drink's own index as the picture draws what floats in it. A true 1.36 would stretch the sun
 * and the boat to twice their width, as a full glass does.
 */
const EASED = 1.09;
/** Steps through the drink, and the longest of them. */
const MARCH = 66;
const STRIDE = 0.055;
/** Radiance of the sun, seen through the drink. */
const SUN = 21;

const Hit = d.struct({ color: d.vec3f, far: d.f32 });

export function createTumbler(options: {
  readonly world: TgpuUniform<typeof World>;
  readonly noise: Noise;
  readonly milk: Milk;
  readonly light: Light;
  readonly things: Things;
  readonly bar: Bar;
  readonly caustics: Caustics;
}) {
  const { world, noise, milk, light, things, bar, caustics } = options;

  const fresnel = (cosine: number, head: number) => {
    'use gpu';
    return head + (1 - head) * std.pow(1 - std.saturate(cosine), 5);
  };

  /** The counter as it looks from above: stone, the torch's light on it and what the glass casts. */
  const counter = (p: d.v3f) => {
    'use gpu';
    const stone = bar.stone(p.xz);
    const to = world.$.torch - p;
    const away = std.length(to);
    const slant = std.saturate(to.y / away);
    const spill = light.beamAt(p) * slant * bar.pastGlass(p) * 0.16;
    const cast = caustics.at(p.xz);
    // The drink glows on the stone round its foot
    const radius = std.length(p.xz);
    const near = d.vec3f(p.x / std.max(radius, 1), SEA + 0.35, p.z / std.max(radius, 1)) * d.vec3f(0.8, 1, 0.8);
    const glow = seen(light.glowAt(near)) * (1.6 / (1 + (radius - 0.6) ** 2 * 5));
    const foot = std.smoothstep(0.96, 1.5, radius) * 0.75 + 0.25;
    return stone * (d.vec3f(0.05, 0.06, 0.085) + d.vec3f(spill) + glow + cast) * foot + cast * 0.012;
  };

  /** Light from the counter and the room, with `sharp` of the lights on the shelves. */
  const beyond = (from: d.v3f, dir: d.v3f, sharp: number) => {
    'use gpu';
    if (dir.y < -0.001) {
      const far = -from.y / dir.y;
      const p = from + dir * far;
      if (p.z > -7.5) {
        return counter(p);
      }
    }
    return bar.room(from, dir, sharp);
  };

  /** Light arriving along a ray outside the glass that misses it. */
  const around = (from: d.v3f, dir: d.v3f) => {
    'use gpu';
    const torch = bar.torchAlong(from, dir);
    if (torch.w >= 0) {
      return torch.xyz;
    }
    return beyond(from, dir, d.f32(1));
  };

  /** What the liqueur itself sends up: the sky's light, dimmed by the ink above a depth. */
  const sunken = (p: d.v3f) => {
    'use gpu';
    const depth = std.max(SEA - p.y, 0);
    const sky = light.glowAt(d.vec3f(p.x, SEA + 0.05, p.z));
    const sun = light.sunAt(d.vec3f(p.x, SEA + 0.03, p.z));
    return Bands({
      low: (sky.low * 0.6 + sun.low * 0.008) * std.exp(-INKY[0] * (depth * 2.8 + 0.1)),
      high: (sky.high * 0.34 + sun.high * 0.008) * std.exp(-INKY[1] * (depth * 2.8 + 0.1)),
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
      const glint = std.pow(std.saturate(std.dot(std.reflect(dir, n), toSun)), 60) * 1.4;
      const far = light.glowAt(p + std.reflect(dir, n) * 0.4);
      return Bands({
        low:
          sun.low * (lets + glint) +
          inner.low * d.vec4f(0.03, 0.03, 0.028, 0.026) +
          open.low * 1.15 +
          far.low * edge * 1.2 +
          0.004 + edge * 0.02,
        high:
          sun.high * (lets + glint) +
          inner.high * d.vec4f(0.024, 0.02, 0.018, 0.016) +
          open.high * 0.95 +
          far.high * edge * 1.2 +
          0.003 + edge * 0.014,
      });
    }
    if (kind === d.f32(SAIL)) {
      // Canvas lets some of the sun through
      const cloth = 0.1 * std.abs(facing) + 0.02;
      return Bands({
        low: sun.low * cloth * 0.8 + open.low * 0.6 + 0.004,
        high: sun.high * cloth + open.high * 0.7 + 0.005,
      });
    }
    if (kind === d.f32(OLIVE)) {
      const day = std.smoothstep(-0.05, 0.25, facing) * 0.3;
      const sea = 0.75 + 0.5 * (noise.at(p * 2.2).w - 0.5);
      return Bands({
        low: sun.low * (day * sea) + open.low * 0.9,
        high: sun.high * (day * sea) + open.high * 0.9,
      });
    }
    const wood = std.saturate(facing) * 0.05 + 0.004;
    return Bands({
      low: sun.low * wood * 0.5 + open.low * 0.12,
      high: sun.high * wood + open.high * 0.2,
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
    let met = d.f32(NOTHING);
    // 1 once the surface above has turned the ray, 2 once the liqueur has
    let mirrored = d.f32(0);

    for (let i = 0; i < MARCH; i++) {
      const near = things.nearest(p);
      if (near.x < 0.0022) {
        met = near.y;
        break;
      }
      let len = std.min(std.min(near.x, STRIDE) * start, left);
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
      if (density > 0.0015) {
        const cosine = std.dot(std.normalize(world.$.torch - q), dir);
        const sun = light.sunAt(q);
        const glow = light.glowAt(q);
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
        const ring = std.length(p.xz) - world.$.ripple * 0.9;
        const wave = std.sin(ring * 26) * std.exp(-ring * ring * 26 - world.$.ripple * 1.6) * 0.16;
        const outward = p.xz / std.max(std.length(p.xz), 0.05);
        dir = std.reflect(dir, std.normalize(d.vec3f(outward.x * wave, -1, outward.y * wave)));
        p.y = TOP - 0.002;
        left = toWall(p, dir, INNER);
        mirrored = std.max(mirrored, 1);
      }
      if (left < 0.0015 || std.max(passed.low.w, passed.high.w) < 0.004) {
        break;
      }
    }

    let color = d.vec3f();
    if (met > 0) {
      const body = lit(p, dir, met);
      low += passed.low * body.low;
      high += passed.high * body.high;
    } else {
      const clear = seen(passed);
      // The torch's lens is the sun. It keeps its place, whatever the glass bends
      const to = world.$.torch - p;
      const away = std.length(to.xz);
      const at = p + dir * (away / std.max(std.length(dir.xz), 0.05));
      // Even eased, the drink widens what is behind it: narrow the lens to a round sun again
      const off = at - world.$.torch;
      const across = std.dot(off, world.$.right);
      const miss = std.length(off - world.$.right * (across * -0.34));
      const wide = std.dot(p.xz, world.$.right.xz) / INNER;
      const facing = std.step(0, std.dot(dir, to)) * std.smoothstep(0.97, 0.85, std.abs(wide));
      const disc = std.smoothstep(LENS * 1.03, LENS * 0.9, miss) * std.step(mirrored, 0.5);
      const glitter = std.exp(-((miss / (LENS * 1.5)) ** 2)) * std.step(1.5, mirrored) * 0.6;
      color += clear * (SUN * facing * (disc + glitter));
      if (disc < 0.5) {
        const bent = std.normalize(dir - world.$.right * (wide * 1.3));
        color += clear * beyond(p + dir * 0.08, bent, 0.12) * std.select(d.f32(1), d.f32(0.2), mirrored > 0);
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
      const top = 0.35 + 0.3 * std.saturate(n.y + 0.4);
      low += sky.low * std.exp(-INKY[0] * depth) * top;
      high += sky.high * std.exp(-INKY[1] * depth) * top;
    }
    return seen(Bands({ low, high }));
  };

  /** Beads of condensation on the outer wall: how far each tilts it, and how much is under one. */
  const beads = (turn: number, height: number) => {
    'use gpu';
    let tilt = d.vec3f();
    for (const layer of tgpu.unroll([0, 1])) {
      const cells = d.f32(layer === 0 ? 17 : 34);
      const at = d.vec2f(turn, height) * cells;
      const cell = std.floor(at);
      const seed = noise.at(d.vec3f(cell * 0.137 + layer * 0.31, 0.37)).xyz;
      const spread = std.fract(seed * 17.3);
      const size = (0.1 + 0.3 * spread.z) * std.step(0.42 + layer * 0.1, spread.x);
      const middle = 0.5 + (spread.xy - 0.5) * 0.35;
      const local = (at - cell - middle) / std.max(size, 0.01);
      const r = std.length(local * d.vec2f(1, 0.88));
      if (r < 1 && size > 0) {
        tilt = d.vec3f(local * (r * 0.9), 1);
      }
    }
    return tilt;
  };

  /** The tumbler along a ray that enters its outer wall at `p`. */
  const glass = (p: d.v3f, dir: d.v3f, jitter: number) => {
    'use gpu';
    const outward = d.vec3f(p.x, 0, p.z) / OUTER;
    const sideways = d.vec3f(outward.z, 0, -outward.x);
    const turn = std.atan2(p.x, p.z);
    let n = d.vec3f(outward);
    // The rim is rounded over, and the heavy base is cut in flutes
    const over = std.saturate((p.y - (RIM - 0.05)) / 0.05);
    n = std.normalize(n + d.vec3f(0, over * over * 2.2, 0));
    const cut = std.smoothstep(BASE + 0.02, BASE - 0.05, p.y) * std.smoothstep(0.03, 0.08, p.y);
    const flute = std.fract((turn / 6.28318) * 26) - 0.5;
    n = std.normalize(n + sideways * (flute * -1.15 * cut));

    // Cold drink, warm room: beads gather low on the wall and leave the horizon clear
    const wet = std.smoothstep(SEA - 0.02, SEA - 0.3, p.y);
    const bead = beads(turn, p.y);
    const under = bead.z * std.step(0.12, wet) * (1 - cut) * std.step(p.y, TOP + 0.05);
    n = std.normalize(n + (sideways * bead.x + d.vec3f(0, bead.y, 0)) * (under * 0.75));

    const facing = std.saturate(-std.dot(n, dir));
    const shine = fresnel(facing, 0.04);
    const mirrored = std.reflect(dir, n);
    let color = (bar.lamps(mirrored) + bar.room(p, mirrored, d.f32(1))) * shine * 1.3;
    const passes = 1 - shine;

    const slow = std.refract(dir, n, 1 / GLASS);
    const b = std.dot(p.xz, slow.xz);
    const a = std.dot(slow.xz, slow.xz);
    const c = std.dot(p.xz, p.xz) - INNER * INNER;
    const inside = b * b - a * c;
    const reach = (-b - std.sqrt(std.max(inside, 0))) / a;
    const q = p + slow * reach;

    if (inside > 0 && q.y > BASE && q.y < RIM) {
      const wall = d.vec3f(q.x, 0, q.z) / INNER;
      if (q.y < SEA + 0.0) {
        const into = std.normalize(std.refract(dir, d.vec3f(outward), 1 / EASED));
        color += depths(d.vec3f(q), into) * passes;
        // The liqueur climbs the wall a little, and the line catches light
        const line = std.exp(-(((q.y - SEA) / 0.012) ** 2));
        color += seen(light.glowAt(d.vec3f(q.x * 0.95, SEA + 0.05, q.z * 0.95))) * (line * 0.5);
      } else if (q.y < TOP) {
        const bent = n * (under * 0.4) + outward * (1 - under * 0.4);
        const into = std.normalize(std.refract(dir, std.normalize(bent), 1 / EASED));
        color += drink(d.vec3f(q) - wall * 0.002, into, jitter) * passes;
        const line = std.exp(-(((q.y - TOP) / 0.014) ** 2));
        color += seen(light.glowAt(d.vec3f(q.x * 0.9, TOP - 0.1, q.z * 0.9))) * (line * 0.8) + line * 0.02;
      } else {
        // Above the drink: air, and the far wall behind it
        const far = q + dir * toWall(q, dir, INNER);
        const back = std.normalize(d.vec3f(-far.x, 0, -far.z));
        const glance = fresnel(std.abs(std.dot(back, dir)), 0.05);
        color += around(far + dir * 0.09, dir) * (passes * (1 - glance));
        color += bar.lamps(std.reflect(dir, back)) * (glance * 1.6);
        const rim = std.exp(-(((far.y - RIM + 0.015) / 0.02) ** 2));
        color += (seen(light.glowAt(d.vec3f(0, TOP - 0.1, 0))) * 0.35 + 0.05) * rim;
      }
    } else {
      // Through the wall alone, or the solid base, which gathers what falls into it
      const out = std.normalize(std.reflect(dir, outward) * d.vec3f(-0.55, 1, -0.55) + dir * 0.5);
      color += bar.room(p, out, d.f32(1)) * passes * 0.8;
      const level = std.clamp(p.y, SEA + 0.04, TOP - 0.05);
      const beside = light.glowAt(d.vec3f(p.x * 0.88, level, p.z * 0.88));
      const spread = std.exp(-std.max(SEA - p.y, 0) * 2.2) * std.exp(-std.max(p.y - TOP, 0) * 9);
      color += seen(beside) * (0.55 * spread * passes);
      if (p.y < BASE + 0.4) {
        const under = std.normalize(std.refract(dir, n, 1 / GLASS));
        const land = p + under * (p.y / std.max(-under.y, 0.12));
        const glow = caustics.at(d.vec2f(land.x, -land.z) * 0.9);
        color += glow * d.vec3f(0.1, 0.11, 0.115) * (0.5 + std.abs(flute) * 1.3);
        color += bar.lamps(std.normalize(under + d.vec3f(n.x * 1.4, 0.35, 1))) * 0.05;
      }
    }
    // The rim's bright line
    color += (seen(light.glowAt(d.vec3f(p.x * 0.8, TOP - 0.1, p.z * 0.8))) * 0.4 + 0.07) * (over * over);
    return color;
  };

  /** Distance to the glass's outer wall along a ray from outside it, or -1. */
  const reachGlass = (from: d.v3f, dir: d.v3f) => {
    'use gpu';
    const a = std.dot(dir.xz, dir.xz);
    const b = std.dot(from.xz, dir.xz);
    const c = std.dot(from.xz, from.xz) - OUTER * OUTER;
    const inside = b * b - a * c;
    if (inside < 0 || b > 0) {
      return d.f32(-1);
    }
    const far = (-b - std.sqrt(inside)) / a;
    const y = from.y + dir.y * far;
    return std.select(d.f32(-1), far, y > 0 && y < RIM);
  };

  /** The drop on its way down: a bead of milk, bright against the dark. */
  const falling = (from: d.v3f, dir: d.v3f) => {
    'use gpu';
    const drop = world.$.drop;
    const to = drop.xyz - from;
    const along = std.dot(to, dir);
    const off = (from + dir * along - drop.xyz) * d.vec3f(1, 0.78, 1);
    const r = std.length(off) / std.max(drop.w, 1e-3);
    if (r > 1 || drop.w <= 0 || drop.y < TOP) {
      return d.vec4f(0, 0, 0, 0);
    }
    const up = std.sqrt(1 - r * r);
    const n = std.normalize(world.$.right * (std.dot(off, world.$.right) / drop.w) + world.$.up * (off.y / drop.w) - dir * up);
    const sun = std.normalize(world.$.torch - drop.xyz);
    const soft = std.saturate(std.dot(n, sun) * 0.6 + 0.4);
    const key = std.saturate(std.dot(n, std.normalize(d.vec3f(-0.7, 0.4, 0.6))));
    const color = d.vec3f(1, 0.97, 0.93) * (0.5 + soft * 1.1 + key * 0.7);
    return d.vec4f(color, std.smoothstep(1, 0.9, r));
  };

  const pixel = (clip: d.v2f, place: d.v2f) => {
    'use gpu';
    const at = clip - world.$.shift;
    let from = d.vec3f(world.$.eye);
    let dir = std.normalize(
      world.$.forward +
        world.$.right * ((at.x * world.$.tan) / world.$.aspect) +
        world.$.up * (at.y * world.$.tan),
    );
    const jitter = std.fract(52.9829189 * std.fract(std.dot(place, d.vec2f(0.06711056, 0.00583715))));

    let hit = Hit({ color: d.vec3f(), far: d.f32(0) });
    let share = d.f32(1);
    const drop = falling(from, dir);
    let wall = reachGlass(from, dir);
    if (wall < 0 && dir.y < -0.001) {
      // Polished stone: what it shows itself, and then the ray it sends on
      const torch = bar.torchAlong(from, dir);
      const p = from + dir * (-from.y / dir.y);
      if (torch.w < 0 && p.z > -7.5) {
        const polish = noise.at(d.vec3f(p.x * 0.24, 0.1, p.z * 0.24)).xy - 0.5;
        const n = std.normalize(d.vec3f(polish.x * 0.012, 1, polish.y * 0.012));
        hit.color = counter(p);
        share = fresnel(-dir.y, 0.05) * 0.9;
        from = p + d.vec3f(0, 0.001, 0);
        dir = std.reflect(dir, n);
        wall = reachGlass(from, dir);
      }
    }
    if (wall >= 0) {
      hit.color += glass(from + dir * wall, dir, jitter) * share;
    } else {
      hit.color += around(from, dir) * share;
    }
    const color = std.mix(hit.color, drop.xyz, drop.w);
    return std.max(color, d.vec3f()) * world.$.gain;
  };

  return { pixel, HULL };
}

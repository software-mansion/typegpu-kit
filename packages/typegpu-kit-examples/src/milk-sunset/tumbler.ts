// The picture: a ray from each pixel through the glass, the milk and the bar

import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import type { Bar } from './bar.ts';
import type { Caustics } from './caustics.ts';
import { createCounter, fresnel } from './counter.ts';
import { createDrink, EASED } from './drink.ts';
import { BASE, INNER, OUTER, RIM, SEA, TOP, toWall, type Noise, type World } from './glass.ts';
import { seen, type Light } from './light.ts';
import type { Milk } from './milk.ts';
import type { Things } from './things.ts';

/** Refractive index of the glass, and of the drink as its wall bends what is behind it. */
const GLASS = 1.5;
const Hit = d.struct({ color: d.vec3f, far: d.f32 });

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

export function createTumbler(options: {
  readonly world: TgpuUniform<typeof World>;
  readonly noise: Noise;
  readonly milk: Milk;
  readonly light: Light;
  readonly things: Things;
  readonly bar: Bar;
  readonly caustics: Caustics;
}) {
  const { world, noise, light, bar, caustics } = options;
  const outside = createCounter({ world, light, bar, caustics });
  const { drink, depths } = createDrink({ ...options, counter: outside });

  /** Beads of condensation on the outer wall: where in one a point lies, from -1 to 1, and whether it is. */
  const beads = (turn: number, height: number) => {
    'use gpu';
    let found = d.vec3f();
    for (const layer of tgpu.unroll([0, 1])) {
      const cells = d.f32(layer === 0 ? 8 : 15);
      const row = std.floor(height * cells);
      const at = d.vec2f(turn * cells + std.fract(row * 0.618) * 2, height * cells);
      const cell = std.floor(at);
      const seed = noise.at(d.vec3f(cell * 0.137 + layer * 0.31, 0.37)).xyz;
      const spread = std.fract(seed * 17.3);
      const size = (0.1 + 0.3 * spread.z) * std.step(0.82 + layer * 0.05, spread.x);
      const middle = 0.5 + (spread.xy - 0.5) * 0.35;
      const local = (at - cell - middle) / std.max(size, 0.01);
      const r = std.length(local * d.vec2f(1, 0.88));
      if (r < 1 && size > 0) {
        found = d.vec3f(local, 1);
      }
    }
    return found;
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
    const cut = std.smoothstep(BASE - 0.01, BASE - 0.07, p.y) * std.smoothstep(0.03, 0.08, p.y);
    const flute = std.fract((turn / 6.28318) * 26) - 0.5;
    n = std.normalize(n + sideways * (flute * -1.15 * cut));

    // Cold drink, warm room: beads gather low on the wall and leave the horizon clear
    const wet = std.smoothstep(SEA - 0.02, SEA - 0.3, p.y) * std.step(BASE + 0.14, p.y);
    const bead = beads(turn, p.y);
    const under = bead.z * std.step(0.12, wet) * (1 - cut) * std.step(p.y, TOP + 0.05);
    n = std.normalize(
      n + (sideways * bead.x + d.vec3f(0, bead.y, 0)) * (under * std.length(bead.xy) * 0.68),
    );

    const facing = std.saturate(-std.dot(n, dir));
    const shine = fresnel(facing, 0.04);
    const mirrored = std.reflect(dir, n);
    let color = (bar.lamps(mirrored) + bar.room(p, mirrored, d.f32(1))) * shine * 1.3;
    const passes = 1 - shine;
    if (under > 0) {
      // A bead shows the lamp near its top and, upside down, the sky near its foot
      const lamp = std.smoothstep(0.45, 0, std.length(bead.xy - d.vec2f(-0.32, 0.4)));
      const foot = std.smoothstep(0.1, 0.8, bead.y * -1);
      const sky = seen(light.glowAt(d.vec3f(p.x * 0.9, SEA + 0.3, p.z * 0.9)));
      color += d.vec3f(0.42, 0.5, 0.62) * (lamp * 0.1) + sky * (foot * 0.22);
    }

    const slow = std.refract(dir, n, 1 / GLASS);
    const b = std.dot(p.xz, slow.xz);
    const a = std.dot(slow.xz, slow.xz);
    const c = std.dot(p.xz, p.xz) - INNER * INNER;
    const inside = b * b - a * c;
    const reach = (-b - std.sqrt(std.max(inside, 0))) / a;
    const q = p + slow * reach;

    if (inside > 0 && q.y > BASE && q.y < RIM) {
      const wall = d.vec3f(q.x, 0, q.z) / INNER;
      if (q.y < SEA) {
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
        color +=
          seen(light.glowAt(d.vec3f(q.x * 0.9, TOP - 0.1, q.z * 0.9))) * (line * 0.8) + line * 0.02;
      } else {
        // Above the drink: air, and the far wall behind it
        const far = q + dir * toWall(q, dir, INNER);
        const back = std.normalize(d.vec3f(-far.x, 0, -far.z));
        const glance = fresnel(std.abs(std.dot(back, dir)), 0.05);
        color += outside.around(far + dir * 0.09, dir, d.f32(1)) * (passes * (1 - glance));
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
        const below = std.normalize(std.refract(dir, n, 1 / GLASS));
        const land = p + below * (p.y / std.max(-below.y, 0.12));
        const glow = caustics.at(d.vec2f(land.x, -land.z) * 0.9);
        color += glow * d.vec3f(0.1, 0.11, 0.115) * (0.5 + std.abs(flute) * 1.3);
        color += bar.lamps(std.normalize(below + d.vec3f(n.x * 1.4, 0.35, 1))) * 0.05;
      }
    }
    // Thick glass at the edges takes light away
    color *= 0.45 + 0.55 * std.smoothstep(0, 0.36, std.saturate(-std.dot(outward, dir)));
    // The rim's bright line
    color +=
      (seen(light.glowAt(d.vec3f(p.x * 0.8, TOP - 0.1, p.z * 0.8))) * 0.4 + 0.07) * (over * over);
    return color;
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
    const n = std.normalize(
      world.$.right * (std.dot(off, world.$.right) / drop.w) +
        world.$.up * (off.y / drop.w) -
        dir * up,
    );
    const sun = std.normalize(world.$.torch - drop.xyz);
    const soft = std.saturate(std.dot(n, sun) * 0.6 + 0.4);
    const key = std.saturate(std.dot(n, std.normalize(d.vec3f(-0.7, 0.4, 0.6))));
    const color = d.vec3f(1, 0.97, 0.93) * (0.12 + soft * 0.75 + key * 0.3);
    // Wet milk: a glint towards the torch, bright enough to bloom
    const glint = std.pow(std.saturate(std.dot(std.reflect(dir, n), sun)), 40) * 5;
    return d.vec4f(color + glint, std.smoothstep(1, 0.9, r));
  };

  /** Direction of the ray through a point of the picture. */
  const through = (clip: d.v2f) => {
    'use gpu';
    const at = clip - world.$.shift;
    return std.normalize(
      world.$.forward +
        world.$.right * ((at.x * world.$.tan) / world.$.aspect) +
        world.$.up * (at.y * world.$.tan),
    );
  };

  /** Whether something with edges is in sight there: the glass, the torch or the falling drop. */
  const detailed = (clip: d.v2f) => {
    'use gpu';
    const dir = through(clip);
    return (
      reachGlass(world.$.eye, dir) >= 0 ||
      bar.nearTorch(world.$.eye, dir) ||
      falling(world.$.eye, dir).w > 0
    );
  };

  /** Light along the ray through a point of the picture, its march begun `jitter` of a step in. */
  const pixel = (clip: d.v2f, jitter: number) => {
    'use gpu';
    let from = d.vec3f(world.$.eye);
    let dir = through(clip);

    let hit = Hit({ color: d.vec3f(), far: d.f32(0) });
    let share = d.f32(1);
    // Polish is not a mirror: lights in it are dimmer and their edges softer
    let mirror = d.f32(1);
    const drop = falling(from, dir);
    let wall = reachGlass(from, dir);
    if (wall < 0 && dir.y < -0.001) {
      // Polished stone: what it shows itself, and then the ray it sends on
      const torch = bar.torchAlong(from, dir);
      const p = from + dir * (-from.y / dir.y);
      if (torch.w < 0 && p.z > -7.5) {
        const polish = noise.at(d.vec3f(p.x * 0.24, 0.1, p.z * 0.24)).xy - 0.5;
        const n = std.normalize(d.vec3f(polish.x * 0.006, 1, polish.y * 0.006));
        hit.color = outside.counter(p);
        mirror = 0.35;
        share = fresnel(-dir.y, 0.05) * 0.9;
        from = p + d.vec3f(0, 0.001, 0);
        dir = std.reflect(dir, n);
        wall = reachGlass(from, dir);
      }
    }
    if (wall >= 0) {
      hit.color += glass(from + dir * wall, dir, jitter) * share;
    } else {
      hit.color += outside.around(from, dir, mirror) * share;
    }
    const color = std.mix(hit.color, drop.xyz, drop.w);
    return std.max(color, d.vec3f()) * world.$.gain;
  };

  return { pixel, detailed };
}

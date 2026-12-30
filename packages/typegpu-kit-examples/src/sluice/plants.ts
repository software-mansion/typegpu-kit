// The garden's plants, drawn from their rows: tufts of grass, flowers on stalks and small trees

import { materials, passes, shading, cameras, type Inject } from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { FLOWERS, GRASS, Plant, TREES, type Garden } from './garden.ts';
import type { Growth } from './growth.ts';
import type { Stone } from './stone.ts';
import { sunlit } from './sunlight.ts';

const TAU = Math.PI * 2;

const srgb = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));

const BLADES = 5;
/** Corners of a blade, as its side and height: a long quad and a tip. */
const BLADE = tgpu.const(d.arrayOf(d.vec2f, 9), [
  d.vec2f(-1, 0),
  d.vec2f(1, 0),
  d.vec2f(-0.75, 0.55),
  d.vec2f(-0.75, 0.55),
  d.vec2f(1, 0),
  d.vec2f(0.75, 0.55),
  d.vec2f(-0.75, 0.55),
  d.vec2f(0.75, 0.55),
  d.vec2f(0, 1),
]);
const QUAD = tgpu.const(d.arrayOf(d.vec2f, 6), [
  d.vec2f(-1, -1),
  d.vec2f(1, -1),
  d.vec2f(-1, 1),
  d.vec2f(-1, 1),
  d.vec2f(1, -1),
  d.vec2f(1, 1),
]);
/** Petals of each row, in its tile's glaze, and the white ones between. */
const PETALS = tgpu.const(d.arrayOf(d.vec3f, 6), [
  srgb(0.26, 0.5, 1),
  srgb(0.96, 0.17, 0.12),
  srgb(1, 0.46, 0.68),
  srgb(0.6, 0.42, 1),
  srgb(1, 0.76, 0.12),
  srgb(1, 0.98, 0.94),
]);
/** Crowns: cherry in bloom, two greens and an early gold. */
const CROWNS = tgpu.const(d.arrayOf(d.vec3f, 4), [
  srgb(0.98, 0.66, 0.74),
  srgb(0.36, 0.56, 0.2),
  srgb(0.47, 0.6, 0.2),
  srgb(0.96, 0.72, 0.3),
]);
const BARK = srgb(0.36, 0.25, 0.19);
/** Tips of the grass, from shoot to shoot. */
const TIP = srgb(0.6, 0.72, 0.24);
const SUNNY = srgb(0.76, 0.8, 0.34);
const STALK = srgb(0.36, 0.5, 0.16);

const LEAVES = 420;
const LIMBS = 5;
const SIDES = 5;
const JOINTS = 3;
const WOOD = LIMBS * SIDES * JOINTS * 6;

/** Size of a plant as it springs up, a little past its full size and back. */
const springing = (grown: number) => {
  'use gpu';
  const t = grown * std.sqrt(grown) - 1;
  return std.max(0, 1 + 2.4 * t * t * t + 1.4 * t * t) * std.step(0.001, grown);
};

/** Petals around a heart, for `uv` from -1 to 1 across a flower. */
const petalAt = (uv: d.v2f) => {
  'use gpu';
  const angle = std.atan2(uv.y, uv.x);
  return 0.74 + 0.24 * std.abs(std.cos(angle * 2.5));
};

/** Middle of a crown's clump `k` and its radius, in tree heights. */
const clumpOf = (k: number, seed: number) => {
  'use gpu';
  if (k === 0) {
    return d.vec4f(0, 0.86, 0, 0.27);
  }
  randf.seed2(d.vec2f(d.f32(k) + 0.5, seed));
  const angle = (d.f32(k) + 0.6 * randf.sample()) * (TAU / (LIMBS - 1)) + seed;
  const out = 0.22 + 0.1 * randf.sample();
  return d.vec4f(
    std.cos(angle) * out,
    0.58 + 0.2 * randf.sample(),
    std.sin(angle) * out,
    0.17 + 0.07 * randf.sample(),
  );
};

/** The grass, the flowers and the trees of a garden. */
export function drawPlants(
  stone: Stone,
  garden: Garden,
  growth: Growth,
  seconds: TgpuUniform<d.F32>,
  fill: Inject,
) {
  const { plants } = garden;
  const { page } = stone;

  const breeze = (at: d.v2f, seed: number) => {
    'use gpu';
    const wave = std.sin(at.x * 1.1 + at.y * 0.7 + seconds.$ * 1.7);
    const wind = d.vec2f(0.7, 0.35) * (wave * 0.6 + 0.4 * std.sin(seconds.$ * 3.1 + seed));
    // A flood bends them its way
    const current = growth.drift(at).xy * 0.9;
    return wind + current * (std.min(std.length(current), 5) / std.max(std.length(current), 0.001));
  };

  const worldOf = (plant: d.InferGPU<typeof Plant>) => {
    'use gpu';
    const middle = plant.place - page.$.size / 2;
    return d.vec3f(middle.x, plant.ground, middle.y);
  };

  const PlantVertex = d.struct({
    position: d.vec4f,
    world: d.vec3f,
    normal: d.vec3f,
    color: d.vec3f,
    /** Place on a petal or a leaf, and how far light passes through it. */
    uv: d.vec2f,
    kind: d.f32,
  });

  const lit = (vertex: d.InferGPU<typeof PlantVertex>, color: d.v3f, through: number) => {
    'use gpu';
    // Samples past a thin triangle's edge would read colours beyond its corners
    const material = materials.matte(std.saturate(color));
    const point = shading.pointAt(vertex.world, std.normalize(vertex.normal));
    const share = shading.sunShare(point);
    return d.vec4f(
      sunlit(material, point, share) + material.color * (share * std.saturate(through)),
      1,
    );
  };

  const grass = passes
    .drawing({
      Vertex: PlantVertex,
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        const plant = Plant(plants.$[instanceIndex]);
        const corner = BLADE.$[vertexIndex % 9]!;
        randf.seed2(d.vec2f(d.f32(std.intdiv(vertexIndex, 9)), plant.seed));
        const angle = randf.sample() * TAU;
        const way = d.vec2f(std.cos(angle), std.sin(angle));
        const size = plant.size * springing(plant.grown);
        const height = (0.075 + 0.1 * randf.sample()) * size;
        const lean = way * (0.35 + 0.5 * randf.sample());
        const sway = breeze(plant.place, plant.seed) * 0.25;
        const root = way * 0.03 * randf.sample();
        const bend = corner.y * corner.y * height;
        const flat =
          root + (lean + sway) * bend + d.vec2f(-way.y, way.x) * corner.x * 0.0085 * size;
        const world = worldOf(plant) + d.vec3f(flat.x, corner.y * height, flat.y);
        const low = srgbToLinear(d.vec3f(0.2, 0.34, 0.1));
        const high = std.mix(TIP, SUNNY, plant.hue);
        return PlantVertex({
          position: cameras.toClip(world),
          world,
          normal: d.vec3f(way.x * 0.35, 1, way.y * 0.35),
          color: std.mix(low, high, corner.y),
          uv: corner,
          kind: 0,
        });
      },
      pixelOf: (vertex) => {
        'use gpu';
        return lit(vertex, vertex.color, 0.35 * vertex.uv.y);
      },
      draw(pass) {
        pass.draw(BLADES * 9, GRASS);
      },
      label: 'grass',
    })
    .pipe(fill);

  const flowers = passes
    .drawing({
      Vertex: PlantVertex,
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        const plant = Plant(plants.$[GRASS + instanceIndex]);
        const size = plant.size * springing(plant.grown);
        const height = 0.2 * size;
        const sway = breeze(plant.place, plant.seed) * 0.03 * size;
        const way = d.vec2f(std.cos(plant.turn), std.sin(plant.turn));
        const foot = worldOf(plant);
        const top = foot + d.vec3f(sway.x + way.x * 0.03, height, sway.y + way.y * 0.03);
        const corner = QUAD.$[vertexIndex % 6]!;
        let world = std.mix(foot, top, corner.y * 0.5 + 0.5) + d.vec3f(corner.x * 0.008, 0, 0);
        let normal = d.vec3f(0, 1, 0);
        let color = d.vec3f(STALK);
        let kind = d.f32();
        if (vertexIndex >= 6) {
          // A head tilted a little to the sun
          const reach = 0.112 * size * std.smoothstep(0.35, 1, plant.grown);
          const turned = d.vec2f(
            corner.x * way.x - corner.y * way.y,
            corner.x * way.y + corner.y * way.x,
          );
          const tilt = d.vec2f(way.x * 0.25 - 0.12, way.y * 0.25 + 0.22);
          world =
            top +
            d.vec3f(turned.x, -(turned.x * tilt.x + turned.y * tilt.y) + 0.05, turned.y) * reach;
          normal = std.normalize(d.vec3f(tilt.x, 1, tilt.y));
          color = d.vec3f(PETALS.$[d.u32(plant.hue)]!);
          kind = 1;
        }
        return PlantVertex({
          position: cameras.toClip(world),
          world,
          normal,
          color,
          uv: corner,
          kind,
        });
      },
      cutout: (vertex) => {
        'use gpu';
        return vertex.kind > 0.5 && std.length(vertex.uv) > petalAt(vertex.uv);
      },
      pixelOf: (vertex) => {
        'use gpu';
        const away = std.length(vertex.uv);
        const heart = std.smoothstep(0.3, 0.22, away) * vertex.kind;
        const angle = std.atan2(vertex.uv.y, vertex.uv.x);
        const fold = 0.72 + 0.28 * std.abs(std.cos(angle * 2.5));
        const shade = std.mix(d.f32(1), fold * (0.62 + 0.42 * away), vertex.kind);
        const center = srgbToLinear(d.vec3f(0.95, 0.72, 0.15));
        return lit(vertex, std.mix(vertex.color * shade, center, heart), 0.3);
      },
      draw(pass) {
        pass.draw(12, FLOWERS);
      },
      label: 'flowers',
    })
    .pipe(fill);

  const trees = passes
    .drawing({
      Vertex: PlantVertex,
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        const plant = Plant(plants.$[GRASS + FLOWERS + instanceIndex]);
        const size = plant.size * springing(plant.grown);
        const foot = worldOf(plant);
        const sway = breeze(plant.place, plant.seed);
        let local = d.vec3f();
        let normal = d.vec3f(0, 1, 0);
        let color = d.vec3f(BARK);
        let kind = d.f32();
        let corner = d.vec2f(QUAD.$[vertexIndex % 6]!);
        if (vertexIndex < WOOD) {
          // Limbs: a trunk that leans, and a branch to each clump
          const quad = std.intdiv(vertexIndex, 6);
          const limb = std.intdiv(quad, SIDES * JOINTS);
          const side = d.f32(quad % SIDES) + corner.x * 0.5 + 0.5;
          const joint = (d.f32(std.intdiv(quad, SIDES) % JOINTS) + corner.y * 0.5 + 0.5) / JOINTS;
          const clump = clumpOf(limb, plant.seed);
          let from = d.vec3f(0, 0.32, 0);
          let thick = 0.026 * (1 - joint * 0.6);
          if (limb === 0) {
            from = d.vec3f();
            thick = 0.05 * (1 - joint * 0.7) + 0.03 * (1 - joint) ** 4;
          }
          const along = std.mix(from, clump.xyz, joint);
          const angle = side * (TAU / SIDES);
          normal = d.vec3f(std.cos(angle), 0, std.sin(angle));
          local = along + normal * thick + d.vec3f(0.05, 0, 0.02) * std.sin(joint * Math.PI);
        } else {
          // Leaves over the clumps, shaded as the clump
          const leaf = std.intdiv(vertexIndex - WOOD, 6);
          const clump = clumpOf(leaf % LIMBS, plant.seed);
          randf.seed2(d.vec2f(d.f32(leaf), plant.seed + 11.3));
          const out = randf.onUnitSphere();
          const reach = clump.w * (0.72 + 0.34 * randf.sample());
          const flat = std.normalize(out + randf.inUnitSphere() * 0.9);
          const across = std.normalize(std.cross(flat, d.vec3f(0.31, 0.2, 0.93)));
          const up = std.cross(flat, across);
          const scale = 0.034 + 0.022 * randf.sample();
          local =
            clump.xyz +
            out * d.vec3f(1, 0.82, 1) * reach +
            (across * corner.x + up * corner.y) * scale;
          normal = std.normalize(out + d.vec3f(0, 0.35, 0));
          const own = CROWNS.$[d.u32(plant.hue * 3.999)]!;
          const inner = std.smoothstep(-0.9, 0.7, out.y + randf.sample() * 0.5 - 0.25);
          color = own * (0.42 + 0.68 * inner);
          kind = 1;
        }
        const wave = sway * 0.028 * local.y * local.y;
        const world = foot + (local + d.vec3f(wave.x, 0, wave.y)) * size;
        return PlantVertex({
          position: cameras.toClip(world),
          world,
          normal,
          color,
          uv: corner,
          kind,
        });
      },
      cutout: (vertex) => {
        'use gpu';
        return vertex.kind > 0.5 && std.dot(vertex.uv, vertex.uv) > 1;
      },
      pixelOf: (vertex) => {
        'use gpu';
        return lit(vertex, vertex.color, 0.3 * vertex.kind);
      },
      draw(pass) {
        pass.draw(WOOD + LEAVES * 6, TREES);
      },
      label: 'trees',
    })
    .pipe(fill);

  return [grass, flowers, trees];
}

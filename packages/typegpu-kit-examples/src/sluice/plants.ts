// The garden: grass, flowers and small trees sown once over the bare stone, clear of the water
// and the words. Each grows by how damp its own ground has become, and withers when it dries

import { materials, passes, shading, cameras, type Inject } from '@typegpu/kit';
import { byStage } from '@typegpu/kit/inject';
import { srgbToLinear } from '@typegpu/color';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { FILM, type Growth } from './growth.ts';
import { ROWS } from './layout.ts';
import { outlineOf, type Stone } from './stone.ts';
import { TICK, type Water } from './water.ts';

const GRASS = 15_000;
const FLOWERS = 1500;
const TREES = 30;
const ALL = GRASS + FLOWERS + TREES;
const TAU = Math.PI * 2;

const Plant = d.struct({
  place: d.vec2f,
  /** Height of its ground. */
  ground: d.f32,
  /** Its full size, 0 where it found no room. */
  size: d.f32,
  seed: d.f32,
  hue: d.f32,
  turn: d.f32,
  /** From 0, a seed, to 1. */
  grown: d.f32,
});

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
/** Petals: poppies, daisies, cornflowers, marigolds. */
const PETALS = tgpu.const(d.arrayOf(d.vec3f, 5), [
  srgb(0.93, 0.2, 0.14),
  srgb(0.99, 0.97, 0.93),
  srgb(0.42, 0.4, 0.93),
  srgb(1, 0.72, 0.13),
  srgb(0.98, 0.5, 0.66),
]);
/** Crowns: cherry in bloom, two greens and an early gold. */
const CROWNS = tgpu.const(d.arrayOf(d.vec3f, 4), [
  srgb(0.98, 0.66, 0.74),
  srgb(0.32, 0.52, 0.2),
  srgb(0.47, 0.6, 0.2),
  srgb(0.96, 0.72, 0.3),
]);
const BARK = srgb(0.36, 0.25, 0.19);
const STALK = srgb(0.36, 0.5, 0.16);

const LEAVES = 420;
const LIMBS = 5;
const SIDES = 5;
const JOINTS = 3;
const WOOD = LIMBS * SIDES * JOINTS * 6;

export function createPlants(
  root: TgpuRoot,
  options: {
    readonly stone: Stone;
    readonly water: Water;
    readonly growth: Growth;
    readonly seconds: TgpuUniform<d.F32>;
    readonly fill: Inject;
  },
) {
  const { stone, water, growth, seconds, fill } = options;
  const { page } = stone;
  const List = d.arrayOf(Plant, ALL);
  const buffer = root.createBuffer(List).$usage('storage');
  const writable = buffer.as('mutable');
  const plants = tgpu.accessor(List, byStage(buffer));

  /** Whether something can root at `p`: on level bare stone, off the words. */
  const roomAt = (p: d.v2f, tall: number) => {
    'use gpu';
    if (outlineOf(p, page.$.size) > -0.09 - tall * 0.12) {
      return false;
    }
    const slack = 0.02 + tall * 0.07;
    let taken = d.f32();
    for (let i = 0; i < 4; i++) {
      const way = d.vec2f(std.cos(d.f32(i) * (TAU / 4)), std.sin(d.f32(i) * (TAU / 4)));
      const marks = stone.marks(p + way * slack, 0);
      const slope = stone.form(p + way * slack, 0).xy;
      taken = std.max(taken, std.max(marks.x, marks.z));
      taken = std.max(taken, std.step(0.75, std.length(slope)));
    }
    const plaque = std.abs(p - page.$.plaque.xy) - page.$.plaque.zw - 0.04 - tall * 0.2;
    if (taken > 0.05 || std.max(plaque.x, plaque.y) < 0) {
      return false;
    }
    const inRow = (p.y - page.$.header) - std.floor((p.y - page.$.header) / page.$.row) * page.$.row;
    const clear = page.$.clear;
    const named =
      p.y < page.$.header ||
      (p.x > clear.x && p.x < clear.y && inRow > clear.z - tall * 0.1 && inRow < clear.w + tall * 0.7);
    return !(named && randf.sample() > 0.12 * (1 - tall));
  };

  const sow = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= ALL) {
      return;
    }
    randf.seed2(d.vec2f(d.f32(i), 4.31));
    const tree = i >= GRASS + FLOWERS;
    const flower = i >= GRASS && !tree;
    let tall = d.f32();
    if (tree) {
      tall = 1;
    }
    const size = page.$.size;
    let place = d.vec2f();
    let found = false;
    for (let k = 0; k < 24; k++) {
      let p = d.vec2f(randf.sample(), randf.sample()) * size;
      if (tree) {
        // One tree after the other along the rows, right of the words or by the left edge
        const slot = i - GRASS - FLOWERS;
        const row = d.f32(slot % ROWS);
        const share = (d.f32(std.intdiv(slot, ROWS)) + randf.sample()) / (TREES / ROWS);
        p.x = std.mix(page.$.clear.y - 0.3, size.x, share);
        p.y = page.$.header + (row + randf.sample()) * page.$.row;
      }
      if (roomAt(p, tall)) {
        place = d.vec2f(p);
        found = true;
        break;
      }
    }

    let full = 0.6 + 0.7 * randf.sample();
    if (tree) {
      full = 0.62 + 0.5 * randf.sample();
    }
    let hue = randf.sample();
    if (flower) {
      // The row of notifications blooms in badge red
      const row = stone.rowAt(place.y);
      const kind = std.floor(randf.sample() * 5);
      hue = std.select(kind, d.f32(0), row === 1 || randf.sample() < 0.25);
    }
    if (!found) {
      full = 0;
    }
    writable.$[i] = Plant({
      place,
      ground: stone.form(place, 0).w - 0.004,
      size: full,
      seed: randf.sample() * 100,
      hue,
      turn: randf.sample() * TAU,
      grown: 0,
    });
  });

  const grow = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= ALL) {
      return;
    }
    const plant = writable.$[i];
    const cell = water.indexOf(d.vec2i(plant.place * page.$.cells));
    const damp = growth.life.$[cell].x;
    const drowned = std.step(FILM * 5, water.depth.$[cell]);
    const own = std.fract(plant.seed);
    const wants = 0.22 + 0.4 * own;
    let pace = 0.55 + 0.6 * own;
    if (i >= GRASS + FLOWERS) {
      pace = 0.34 + 0.2 * own;
    }
    const goal = std.smoothstep(wants - 0.1, wants + 0.16, damp) * (1 - drowned);
    if (goal > plant.grown) {
      plant.grown = std.min(goal, plant.grown + pace * growth.pace.$.x * TICK);
    } else {
      plant.grown = std.max(goal, plant.grown - 0.45 * growth.pace.$.y * TICK);
    }
  });

  const [sowing, growing] = [sow, grow].map((compute) => root.createComputePipeline({ compute }));
  const groups = Math.ceil(ALL / 64);

  /** Size of a plant as it springs up, a little past its full size and back. */
  const springing = (grown: number) => {
    'use gpu';
    const t = grown - 1;
    return std.max(0, 1 + 2.4 * t * t * t + 1.4 * t * t) * std.step(0.001, grown);
  };

  const breeze = (at: d.v2f, seed: number) => {
    'use gpu';
    const wave = std.sin(at.x * 1.1 + at.y * 0.7 + seconds.$ * 1.7);
    return d.vec2f(0.7, 0.35) * (wave * 0.6 + 0.4 * std.sin(seconds.$ * 3.1 + seed));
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
    const material = materials.matte(color);
    const point = shading.pointAt(vertex.world, std.normalize(vertex.normal));
    const sun = shading.sunShare(point);
    return d.vec4f(shading.shade(material, point) + color * (sun * through), 1);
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
        const flat = root + (lean + sway) * bend + d.vec2f(-way.y, way.x) * corner.x * 0.0085 * size;
        const world = worldOf(plant) + d.vec3f(flat.x, corner.y * height, flat.y);
        const low = srgbToLinear(d.vec3f(0.2, 0.34, 0.1));
        const high = std.mix(d.vec3f(0.36, 0.5, 0.07), d.vec3f(0.55, 0.62, 0.12), plant.hue);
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

  /** Petals around a heart, for `uv` from -1 to 1 across a flower. */
  const petalAt = (uv: d.v2f) => {
    'use gpu';
    const angle = std.atan2(uv.y, uv.x);
    return 0.74 + 0.24 * std.abs(std.cos(angle * 2.5));
  };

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
          const reach = 0.088 * size * std.smoothstep(0.35, 1, plant.grown);
          const turned = d.vec2f(
            corner.x * way.x - corner.y * way.y,
            corner.x * way.y + corner.y * way.x,
          );
          const tilt = d.vec2f(way.x * 0.25 - 0.12, way.y * 0.25 + 0.22);
          world =
            top + d.vec3f(turned.x, -(turned.x * tilt.x + turned.y * tilt.y) + 0.05, turned.y) * reach;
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

  return {
    drawings: [grass, flowers, trees],
    /** Sows the garden over a newly carved page. */
    sow(pass: TgpuComputePass) {
      sowing!.with(pass).dispatchWorkgroups(groups);
    },
    /** Grows one tick, after the ground's. */
    step(pass: TgpuComputePass) {
      growing!.with(pass).dispatchWorkgroups(groups);
    },
  };
}

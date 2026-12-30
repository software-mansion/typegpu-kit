// The garden: grass, flowers and small trees sown once over the bare stone, clear of the water
// and the words. Each grows by how damp its own ground has become, and withers when it dries

import { byStage } from '@typegpu/kit/inject';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { FILM, type Growth } from './growth.ts';
import { APPEARANCE, ROWS } from './layout.ts';
import { outlineOf, type Stone } from './stone.ts';
import { TICK, type Water } from './water.ts';

export const GRASS = 15_000;
export const FLOWERS = 1100;
/** Trees of the rows above the orchard, and of the rows it blossoms in. */
const WILD = 14;
const ORCHARD = 26;
export const TREES = WILD + ORCHARD;
const ALL = GRASS + FLOWERS + TREES;
const TAU = Math.PI * 2;

export const Plant = d.struct({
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

export function createGarden(root: TgpuRoot, stone: Stone, water: Water, growth: Growth) {
  const { page } = stone;
  const List = d.arrayOf(Plant, ALL);
  const buffer = root.createBuffer(List).$usage('storage');
  const writable = buffer.as('mutable');
  /** From a meadow, 0, to an orchard, 1. */
  const orchard = root.createUniform(d.f32);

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
    // Nothing grows in front of a control, nor under the plane
    for (let k = 0; k < ROWS; k++) {
      const control = page.$.controls[k]!;
      const aside = std.max(control.x - p.x, p.x - control.y) - 0.04 - tall * 0.3;
      const below = p.y - control.z - control.w - 0.04 - tall * 0.75;
      const above = control.z - control.w - 0.04 - p.y;
      if (tall > 0 && std.max(aside, std.max(below, above)) < 0) {
        return false;
      }
    }
    if (tall > 0 && std.distance(p, page.$.stand) < 0.75 * page.$.unit + tall * 0.2) {
      return false;
    }
    const inRow = p.y - page.$.header - std.floor((p.y - page.$.header) / page.$.row) * page.$.row;
    const clear = page.$.clear;
    const named =
      p.y < page.$.header ||
      (p.x > clear.x &&
        p.x < clear.y &&
        inRow > clear.z - tall * 0.1 &&
        inRow < clear.w + tall * 0.7);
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
    if (flower) {
      tall = 0.18;
    }
    const size = page.$.size;
    let place = d.vec2f();
    let found = false;
    for (let k = 0; k < 24; k++) {
      let p = d.vec2f(randf.sample(), randf.sample()) * size;
      if (tree) {
        // One tree after the other along the rows
        const slot = i - GRASS - FLOWERS;
        const wild = slot < WILD;
        const row = std.select(d.f32(APPEARANCE + (slot % 2)), d.f32(slot % APPEARANCE), wild);
        p.y = page.$.header + (row + randf.sample()) * page.$.row;
      }
      // Flowers stand in drifts
      if (flower && perlin2d.sample(p * 0.85 + 53) + 0.3 * randf.sample() < 0.1) {
        continue;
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
    if (tree) {
      hue = std.select(hue * 0.24, 0.26 + 0.73 * hue, i - GRASS - FLOWERS < WILD);
    }
    if (flower) {
      // Each row blooms in the glaze of its icon, with some white in between
      hue = std.select(stone.rowAt(place.y), d.f32(ROWS), randf.sample() < 0.2);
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
    // Appearance decides between a meadow and an orchard, from its own row down
    let season = d.f32(1);
    if (i >= GRASS + FLOWERS) {
      pace = 0.3 + 0.16 * own;
      season = std.select(d.f32(1), orchard.$, i >= GRASS + FLOWERS + WILD);
    } else if (i >= GRASS && plant.place.y > page.$.header + APPEARANCE * page.$.row) {
      season = 1 - orchard.$;
    }
    const goal = std.smoothstep(wants - 0.1, wants + 0.16, damp) * (1 - drowned) * season;
    if (goal > plant.grown) {
      plant.grown = std.min(goal, plant.grown + pace * growth.pace.$.x * TICK);
    } else {
      plant.grown = std.max(goal, plant.grown - 0.45 * growth.pace.$.y * TICK);
    }
  });

  const noisy = root.pipe(stone.noise.inject());
  const [sowing, growing] = [sow, grow].map((compute) => noisy.createComputePipeline({ compute }));
  const groups = Math.ceil(ALL / 64);

  return {
    /** Every plant: the grass, then the flowers, then the trees. */
    plants: tgpu.accessor(List, byStage(buffer)),
    orchard,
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

export type Garden = ReturnType<typeof createGarden>;

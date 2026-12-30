// The garden: grass, flowers and small trees sown once over the bare stone, clear of the water
// and the words. Each grows by how damp its own ground has become, and withers when it dries

import { byStage } from '@typegpu/kit/inject';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { FILM, type Growth } from './growth.ts';
import { ROWS } from './layout.ts';
import { outlineOf, type Stone } from './stone.ts';
import { TICK, type Water } from './water.ts';

export const GRASS = 15_000;
export const FLOWERS = 1500;
export const TREES = 30;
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

  return {
    /** Every plant: the grass, then the flowers, then the trees. */
    plants: tgpu.accessor(List, byStage(buffer)),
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

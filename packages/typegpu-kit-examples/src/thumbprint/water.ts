// The ground cut from the ridges, and the water that runs through it: discharges between
// neighbouring cells under gravity and bed friction, limited so that no cell gives more than it has

import { perlin2d, randf } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  CELLS,
  CORE,
  floorAt,
  GRID,
  indexOf,
  insideOval,
  PERIOD,
  perCell,
  pointOf,
  sweep,
} from './grid.ts';
import type { Print } from './print.ts';

/** Seconds a step takes, in two halves, and the gravity that suits them, in world units. */
export const STEP = 1 / 480;
const HALF = STEP / 2;
const GRAVITY = 70;
/** Bed friction, as the square of Manning's roughness. */
const ROUGHNESS = 0.00006;
/** The least water that moves. */
const FILM = 0.0006;
/** The share of a discharge taken from its neighbours, and what is left of it, each half step. */
const BLEND = 0.12;
const CALM = 0.9992;
/** The share of its water a cell may send through one side in a step, so four never overdraw it. */
const SHARE = 0.25;
/** The crests above the glass, how far they wander, and how deep a saddle dips. */
const CREST = { height: 0.035, wander: 0.05, saddle: 0.24 };
/** Notches cut through each ridge in front of the core, by turns to its left and right. */
const NOTCH = { sides: d.vec2f(0.62, -0.75), half: 0.2, dip: 0.24 };
/** The level the gate fills to, under the glass. */
const GATE = -0.105;
/**
 * The dam that holds the last ring dry: its angle and half width in radians, the radii in ridge
 * periods it is built between, and the blocks that fill a world unit up it and a radian along it.
 */
export const DAM = { angle: Math.PI / 2 - 0.35, half: 0.42, radii: d.vec2f(0.76, 1.6) };
export const BLOCKS = { rows: 24, along: 11 };
/** The radii, in ridge periods, that the lighthouse's rock falls away between. */
const ROCK = d.vec2f(0.13, 0.34);
/** How fast running water cuts a lip, once it runs faster than `from`. */
const CUT = { rate: 0.12, from: 0.7 };

const Flow = d.struct({
  /** World units of water the gate lets in per second, and how far the gate has opened. */
  gate: d.f32,
  open: d.f32,
  /** World units drained per second, everywhere and down the core. */
  drain: d.f32,
  plug: d.f32,
  /** The finger's last stroke along the ground, from x, y to z, w. */
  stroke: d.vec4f,
  /** The width it digs, 0 for none. */
  dig: d.f32,
  /** The breach in the dam, as the stroke is given, and its width. */
  breach: d.vec4f,
  gap: d.f32,
  seed: d.f32,
  /** How far from the finger new ground is laid, and whether its valleys start full. */
  laid: d.f32,
  fill: d.f32,
  touch: d.vec2f,
});

/** The discharge across a face between two cells, towards the second when positive. */
const across = (here: d.v2f, there: d.v2f, before: number) => {
  'use gpu';
  const fall = here.x + here.y - there.x - there.y;
  const depth = std.max(here.x + here.y, there.x + there.y) - std.max(here.x, there.x);
  if (depth < FILM) {
    return d.f32(0);
  }
  const pushed = before + GRAVITY * depth * fall * CELLS * HALF;
  // Friction taken implicitly, so a thin film stops instead of turning round
  const rough = std.pow(depth, 7 / 3);
  const slowed = pushed / (1 + (GRAVITY * HALF * ROUGHNESS * std.abs(pushed)) / rough);
  const most = (SHARE / (CELLS * HALF)) as number;
  return std.clamp(slowed, -there.y * most, here.y * most);
};

/** Whether the dam is built at a point, from 0 to 1. */
export const builtAt = (p: d.v2f) => {
  'use gpu';
  const to = p - CORE;
  const radius = std.length(to) / PERIOD;
  const turn = std.atan2(to.y, to.x + 1e-4) - DAM.angle;
  return (
    std.smoothstep(DAM.half + 0.004, DAM.half - 0.004, std.abs(turn)) *
    std.smoothstep(DAM.radii.x - 0.02, DAM.radii.x, radius) *
    std.smoothstep(DAM.radii.y + 0.02, DAM.radii.y, radius)
  );
};

/** How near a point lies to a stroke, 1 at the edge of its width. */
const nearTo = (p: d.v2f, stroke: d.v4f, width: number) => {
  'use gpu';
  const along = stroke.zw - stroke.xy;
  const t = std.saturate(std.dot(p - stroke.xy, along) / std.max(std.dot(along, along), 1e-6));
  return std.distance(p, stroke.xy + along * t) / std.max(width, 1e-3);
};

export function createWater(root: TgpuRoot, print: Print) {
  const count = GRID.x * GRID.z;
  /** Ground height in x and water depth in y. */
  const cells = root.createMutable(d.arrayOf(d.vec2f, count));
  /** Water sent to the cell on the right in x and to the one below in y, in depth per second. */
  const discharges = [
    root.createMutable(d.arrayOf(d.vec2f, count)),
    root.createMutable(d.arrayOf(d.vec2f, count)),
  ] as const;
  const [discharge] = discharges;
  const flow = root.createUniform(Flow);
  const lattice = perlin2d.staticCache({ root, size: d.vec2u(64, 64) });

  /** Lays the ground: gravel floors, a cliff, then terraces up to a crest with a few saddles. */
  const lay = root.pipe(lattice.inject()).createComputePipeline({
    compute: perCell(({ gid }) => {
      'use gpu';
      const p = pointOf(gid.xy);
      const inside = insideOval(p);
      const index = indexOf(gid.x, gid.y);
      if (std.distance(p, flow.$.touch) > flow.$.laid) {
        return;
      }
      discharge.$[index] = d.vec2f();
      if (inside <= 0) {
        cells.$[index] = d.vec2f();
        return;
      }
      const at = p + 16 + d.vec2f(flow.$.seed * 7, flow.$.seed * 3);
      // A river round the wrist's end feeds every valley that opens there
      const river = std.smoothstep(0.34, 0.16, inside) * std.smoothstep(1.1, 2, p.y);
      const to = p - CORE;
      const radius = std.length(to) / PERIOD;
      // The lighthouse's rock stands narrow, to leave the last ring room for its water
      const moat = std.smoothstep(ROCK.x, ROCK.y, radius) * std.smoothstep(0.62, 0.5, radius);
      const ridge = std.mix(std.textureLoad(print.ridges.$, gid.xy, 0).x, -1, std.max(river, moat));
      const saddle =
        std.smoothstep(0.12, 0.4, perlin2d.sample(at * 1.05)) * std.smoothstep(1.7, 2.2, radius);
      // By turns to the left and the right, so the way in winds before the eye
      const side = std.select(NOTCH.sides.x, NOTCH.sides.y, std.fract(radius * 0.43) > 0.5);
      const off = (std.atan2(to.y, to.x) - Math.PI / 2 - side) * std.length(to);
      const notch = std.exp(-((off / NOTCH.half) ** 2)) * std.smoothstep(1.75, 2.1, radius);
      const wild =
        CREST.height +
        perlin2d.sample(at * 0.55 + 9) * CREST.wander -
        std.max(saddle * CREST.saddle, notch * NOTCH.dip);
      const crest = std.mix(wild, CREST.height, builtAt(p));
      const cliff = std.smoothstep(-0.72, -0.26, ridge) * 0.5;
      const slope = std.saturate((ridge + 0.32) / 1.2) * 3;
      const terrace = (std.floor(slope) + std.smoothstep(0.5, 0.95, std.fract(slope))) / 3;
      const bed = floorAt(p) + perlin2d.sample(at * 3.1) * 0.012;
      const rise = cliff + std.min(terrace, 1) * 0.5;
      // The wall the glass was cut to leans a little, so the grid draws it clean
      const wall = std.smoothstep(0, 0.075, inside);
      const height = std.mix(bed, crest, rise) * wall;
      cells.$[index] = d.vec2f(height, std.max(0, GATE - height) * flow.$.fill);
    }),
  });

  /** Pushes water from cell to cell, reading the discharges of `from` and writing `to`. */
  const pushing = (from: typeof discharge, to: typeof discharge) =>
    root.createComputePipeline({
      compute: perCell(({ gid }) => {
        'use gpu';
        const index = indexOf(gid.x, gid.y);
        if (gid.x === 0 || gid.y === 0 || gid.x + 1 >= GRID.x || gid.y + 1 >= GRID.z) {
          to.$[index] = d.vec2f();
          return;
        }
        const here = d.vec2f(cells.$[index]);
        const mine = d.vec2f(from.$[index]);
        // A share of the neighbours' discharge along each axis keeps cells from ringing
        const beside = d.vec2f(
          from.$[index - 1].x + from.$[index + 1].x,
          from.$[index - GRID.x].y + from.$[index + GRID.x].y,
        );
        const before = std.mix(mine, beside * 0.5, BLEND) * CALM;
        to.$[index] = d.vec2f(
          across(here, cells.$[index + 1], before.x),
          across(here, cells.$[index + GRID.x], before.y),
        );
      }),
    });

  /** Moves the water the discharges of `sent` carry, and lets it in and out. */
  const settling = (sent: typeof discharge) =>
    root.createComputePipeline({
      compute: perCell(({ gid }) => {
        'use gpu';
        const index = indexOf(gid.x, gid.y);
        const cell = d.vec2f(cells.$[index]);
        const out = d.vec2f(sent.$[index]);
        let left = d.f32(0);
        let up = d.f32(0);
        if (gid.x > 0) {
          left = sent.$[index - 1].x;
        }
        if (gid.y > 0) {
          up = sent.$[index - GRID.x].y;
        }
        const its = Flow(flow.$);
        let depth = std.max(0, cell.y + (left - out.x + up - out.y) * CELLS * HALF);
        const p = pointOf(gid.xy);
        if (its.gate > 0 && p.y > 2) {
          const inside = insideOval(p);
          if (inside > 0.02 && inside < 0.2 && std.abs(p.x) < its.open) {
            const room = std.max(0, GATE - cell.x - depth);
            depth += std.min(its.gate * HALF, room);
          }
        }
        if (its.drain + its.plug > 0) {
          const core = std.smoothstep(1.1, 0.4, std.distance(p, CORE));
          const rim = std.max(std.abs(p.x) - 3.9, std.abs(p.y) - 4.9);
          const leak = its.drain + its.plug * core + std.select(d.f32(0), 4, rim > 0);
          depth = std.max(0, depth - leak * HALF);
        }
        // A lip the water runs over fast wears down, so a saddle that spills breaks through
        const speed = (std.length(d.vec2f(left + out.x, up + out.y)) * 0.5) / std.max(depth, 0.01);
        const lip = std.saturate((cell.x - floorAt(p) - 0.08) * 8);
        const worn =
          CUT.rate *
          std.min(std.max(0, speed - CUT.from), 2) *
          lip *
          HALF *
          std.step(0.004, depth) *
          std.step(0, insideOval(p)) *
          (1 - builtAt(p));
        cells.$[index] = d.vec2f(cell.x - worn, depth);
      }),
    });

  /** Presses the finger's stroke and the breach into the ground, down to the valley floor. */
  const press = root.createComputePipeline({
    compute: perCell(({ gid }) => {
      'use gpu';
      const p = pointOf(gid.xy);
      const near = nearTo(p, flow.$.stroke, flow.$.dig);
      // The dam breaks block by block, and leaves steps
      randf.seed2(d.vec2f(std.floor(std.distance(p, CORE) * 14), 7.7));
      const course = randf.sample();
      const torn =
        nearTo(p, flow.$.breach, flow.$.gap) +
        course * std.smoothstep(0.08, 0.2, flow.$.gap) * 0.22;
      const index = indexOf(gid.x, gid.y);
      const cell = d.vec2f(cells.$[index]);
      const islet = std.distance(p, CORE) / PERIOD;
      // A bed that is as low as it gets keeps its gravel, for a stroke to leave no line on it
      const low = cell.x - floorAt(p) < 0.03;
      if (std.min(near, torn) > 1 || insideOval(p) <= 0.05 || islet < 0.4 || low) {
        return;
      }
      const steps = std.floor(std.smoothstep(0.6, 1, torn) * 5) / 5;
      const rise = std.min(std.smoothstep(0.55, 1, near), steps);
      const cut = std.mix(floorAt(p), 0.1, rise);
      cells.$[index] = d.vec2f(std.min(cell.x, cut), cell.y);
    }),
  });

  const [even, odd] = discharges;
  const halves = [pushing(even, odd), settling(odd), pushing(odd, even), settling(even)];
  return {
    cells,
    discharge,
    flow,
    /** Lays dry ground from the print as it is now. */
    lay(pass: TgpuComputePass) {
      sweep(pass, lay);
    },
    dig(pass: TgpuComputePass) {
      sweep(pass, press);
    },
    step(pass: TgpuComputePass, steps: number) {
      for (let i = 0; i < steps; i++) {
        for (const pipeline of halves) sweep(pass, pipeline);
      }
    },
  };
}
export type Water = ReturnType<typeof createWater>;

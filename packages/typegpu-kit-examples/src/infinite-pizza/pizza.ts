// The picture, in one fullscreen draw: a tablecloth, the disk of slices in its crust, the cheese
// across the cuts, and the slices in the air

import { srgbToLinear } from '@typegpu/color';
import { opSmoothUnion } from '@typegpu/sdf';
import { perlin2d } from '@typegpu/noise';
import { passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { infinity, SIGNS } from './bill.ts';
import { CIRCLE, home, identity, PRIME } from './plane.ts';
import { PULLS, STRINGS } from './pulls.ts';
import { Chart, chartOf, foldAt, inSlice, place, sides } from './tiling.ts';
import { Look, sideName, slice } from './toppings.ts';

const color = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const CLOTH = color(0.045, 0.34, 0.27);
const CLOTH_DARK = color(0.025, 0.255, 0.21);
const CREAM = color(1, 0.95, 0.83);
const STRING = color(1, 0.74, 0.31);
/** Down a cut: the baked edge of the dough, out of the light. */
const CRUMB = color(0.42, 0.17, 0.05);
const DOUGH = color(0.98, 0.8, 0.53);
const BAKED = color(0.84, 0.5, 0.19);
const BURNT = color(0.24, 0.09, 0.03);
const LIGHT = color(1, 0.96, 0.88);

/** Toward the lamp, up and to the left, and how high it stands. */
const LAMP = d.vec2f(-0.46, -0.52);
const LAMP_HEIGHT = 0.72;
/** Disk radii: where the slices end, the crust's middle and half width. */
const RIM = 0.985;
const CRUST = 1.022;
const PUFF = 0.06;
/** The pizza's outer radius over the disk's. */
export const OUTER = CRUST + PUFF;
/** Hole marks kept, the oldest baked over first. */
export const HOLES = 32;
/** How deep a hole is in hyperbolic length once empty: past the slice's middle. */
const EMPTY = 0.42;

export const Frame = d.struct({
  /** The disk's middle and radius, in pixels. */
  centre: d.vec2f,
  radius: d.f32,
  /** Half the width of a cut, in hyperbolic length. */
  cut: d.f32,
  view: Chart,
  /** `∞` signs: middle, half width and opacity, in pixels. */
  signs: d.arrayOf(d.vec4f, SIGNS),
  pulls: d.u32,
});

const Pulled = d.struct({
  chart: Chart,
  anchor: d.vec2f,
  shift: d.vec2f,
  /** Cosine and sine of its turn. */
  turn: d.vec2f,
  scale: d.f32,
  height: d.f32,
  /** Its reach from `anchor` before scaling. */
  size: d.f32,
});
export const nowhere = {
  chart: chartOf(identity, home),
  anchor: d.vec2f(),
  shift: d.vec2f(),
  turn: d.vec2f(1, 0),
  scale: 1,
  height: 0,
  size: 0,
};

/** Which slice is missing, and how much of it, from 0 to 1. */
const Hole = d.struct({ name: d.vec3u, depth: d.f32 });

/** A cheese string's ends in the disk, how far its middle swings, and how much holds. */
const Strand = d.struct({ root: d.vec2f, end: d.vec2f, bend: d.vec2f, holds: d.f32 });

const lit = (look: d.Infer<typeof Look>, lamp: d.v2f) => {
  'use gpu';
  const n = std.normalize(d.vec3f(look.slope * -1, 1));
  const l = std.normalize(d.vec3f(lamp, LAMP_HEIGHT));
  const h = std.normalize(l + d.vec3f(0, 0, 1));
  const facing = std.saturate(std.dot(n, l));
  const shine = std.saturate(std.dot(n, h));
  const glint = std.pow(shine, 90) * 1.1 + std.pow(shine, 18) * 0.13;
  return (
    look.color * (LIGHT * (facing * 1.12) + d.vec3f(0.2, 0.19, 0.2)) + LIGHT * (glint * look.gloss)
  );
};

/** Gingham, with a weave that shows up close. */
const cloth = (z: d.v2f) => {
  'use gpu';
  const wave = std.sin(z * 11);
  const checks = std.smoothstep(d.vec2f(-0.06), d.vec2f(0.06), wave);
  const weave = perlin2d.sample(z * d.vec2f(90, 12)) + perlin2d.sample(z * d.vec2f(12, 90));
  const fold = perlin2d.sample(z * 1.3 + 4);
  return std.mix(CLOTH_DARK, CLOTH, (checks.x + checks.y) * 0.5) * (1 + weave * 0.12 + fold * 0.3);
};

const crust = (z: d.v2f, r: number) => {
  'use gpu';
  const across = (r - CRUST) / PUFF;
  const out = z / r;
  const big = perlin2d.sampleWithGradient(z * 5);
  const small = perlin2d.sampleWithGradient(z * 23 + 3);
  const round = std.sqrt(std.max(1 - across * across, 0.05));
  let tint = std.mix(DOUGH, BAKED, std.saturate(round * 0.9 + big.x * 0.9 - 0.1));
  // Leopard spots, where a bubble touched the oven's roof
  tint = std.mix(tint, BURNT, std.smoothstep(0.2, 0.62, small.x + big.x * 0.8) * 0.9);
  return Look({
    color: tint,
    slope: out * ((-across / round) * 0.95) + big.yz * 0.16 + small.yz * 0.14,
    gloss: 0.16,
  });
};

export function createPizza(root: TgpuRoot) {
  const frame = root.createUniform(Frame);
  const pulled = root.createUniform(d.arrayOf(Pulled, PULLS));
  const holes = root.createUniform(d.arrayOf(Hole, HOLES));
  const strands = root.createUniform(d.arrayOf(Strand, PULLS * STRINGS));

  const missing = (name: d.v3u) => {
    'use gpu';
    let depth = d.f32(0);
    for (const hole of holes.$) {
      if (std.all(std.eq(hole.name, name))) {
        depth = std.max(depth, hole.depth);
      }
    }
    return depth;
  };

  /** The slices, from the origin to the crust. */
  const tiles = (z: d.v2f, r: number, pixel: number, table: d.v3f) => {
    'use gpu';
    const spot = foldAt(frame.$.view, z);
    const foot = (2 * pixel) / (1 - r * r);
    const lamp = inSlice(spot, LAMP);
    const s = sides(spot.at);
    const inner = std.min(s.x, s.y, s.z);
    const depth = missing((spot.c0 + spot.c1 + spot.c2) % PRIME);
    const gap = frame.$.cut + depth * EMPTY;

    // The nearest side: its inward normal, and how far along it this is
    let side = 0;
    let normal = d.vec2f(0, 1);
    let along = spot.at.x;
    if (s.y <= inner) {
      side = 1;
      normal = d.vec2f(Math.SQRT1_2, -Math.SQRT1_2);
      along = (spot.at.x + spot.at.y) * Math.SQRT1_2;
    } else if (s.z <= inner) {
      side = 2;
      const out = std.normalize(spot.at - d.vec2f(CIRCLE[0], CIRCLE[1]));
      normal = d.vec2f(out);
      along = std.atan2(out.y, out.x) * 0.6;
    }

    const look = slice(spot, foot, inner - gap * 0.7);
    const far = std.smoothstep(0.3, 0.06, foot);
    look.slope += normal * (std.smoothstep(0.045, 0, inner - gap) * 1.3 * far);
    const top = lit(look, lamp);

    // Down in the cut: the cloth, shaded by the wall toward the lamp, and the dough of the wall
    // that faces the eye
    const reach = 0.05 + 0.2 * std.saturate(0.2 - std.dot(normal, lamp) * 1.6);
    const bright = std.smoothstep(0, reach, inner) * std.saturate(depth * 3);
    const facing = std.saturate(std.dot(normal, inSlice(spot, d.vec2f(0, 1))) * 1.5);
    const wall = std.smoothstep(foot, -foot, inner - 0.05 * facing) * std.saturate(depth * 4 - 1);
    const floor = std.mix(
      CRUMB,
      table * std.mix(0.24, 0.9, bright),
      std.smoothstep(0.05, 0.25, depth),
    );
    const below = std.mix(floor, DOUGH * 0.42, wall * facing);
    const cover = std.smoothstep(-foot, foot, inner - gap) * far + (1 - far);
    let out = std.mix(below, top, cover);

    // Cheese across the cut: thick at the slices, thin at the middle, a mirror image beyond it
    const stretch = std.smoothstep(0.026, 0.05, gap) * (1 - std.smoothstep(0.02, 0.2, depth));
    if (stretch > 0) {
      const name = d.vec2f(sideName(spot, d.u32(side)).xy) * 0.013;
      const drift = perlin2d.sample(d.vec2f(along * 6, 0) + name);
      const cell = along * 6.5 + drift * 2.6;
      const t = std.saturate(inner / gap);
      const hold = 0.09 + drift * 0.16 + 0.4 * t * t * t * t - std.abs(std.fract(cell) - 0.5);
      const thin = std.smoothstep(-0.02 - foot * 8, 0.02 + foot * 8, hold) * stretch * far;
      const gooey =
        STRING * (0.62 + 0.5 * std.smoothstep(0, 0.12, hold)) +
        std.smoothstep(0.04, 0.07, hold) * 0.08;
      out = std.mix(out, gooey, thin * (1 - cover));
    }
    return out;
  };

  /** From the screen's disk to where the pulled slice was cut. */
  const unposed = (pull: d.Infer<typeof Pulled>, z: d.v2f) => {
    'use gpu';
    const p = (z - pull.anchor - pull.shift) / pull.scale;
    return (
      pull.anchor +
      d.vec2f(p.x * pull.turn.x + p.y * pull.turn.y, p.y * pull.turn.x - p.x * pull.turn.y)
    );
  };

  /** Distance into a pulled slice, in disk radii on the screen, negative outside. */
  const into = (pull: d.Infer<typeof Pulled>, z: d.v2f) => {
    'use gpu';
    const p = unposed(pull, z);
    const past = pull.size - std.length(p - pull.anchor);
    const room = 1 - std.dot(p, p);
    if (past < 0 || room < 1e-4) return std.min(past, -0.3) * pull.scale;
    const s = sides(place(pull.chart, p).at);
    const inner = std.min(s.x, s.y, s.z);
    // Outside the slice the disk's edge must not count as near, though every length shrinks there
    const edge = std.select(d.f32(0), std.smoothstep(0.25, 0, room) * 0.3, inner < 0);
    return (std.min(inner * room * 0.5, past) - edge) * pull.scale;
  };

  const cheese = (under: d.v3f, z: d.v2f, pixel: number, first: number) => {
    'use gpu';
    let near = d.f32(1);
    let slope = d.vec2f();
    let best = d.f32(1);
    for (let i = first; i < first + STRINGS; i++) {
      const strand = strands.$[i];
      if (strand.holds <= 0) continue;
      const run = strand.end - strand.root;
      const size = std.length(run);
      const p = z - strand.root;
      const t = std.saturate(std.dot(p, run) / std.max(size * size, 1e-6));
      const middle = 4 * t * (1 - t);
      const sag = strand.bend * middle;
      const off = p - run * t - sag;
      const thin = 1 - 0.8 * middle * std.smoothstep(0, 0.3, size);
      const left = std.saturate(strand.holds - middle * (1 - strand.holds));
      const width = 0.032 * thin * left;
      // Where it has snapped it casts no shadow either
      const away = std.length(off) - width + std.smoothstep(0.3, 0, left) * 0.06;
      if (away < best) {
        best = away;
        slope = off / std.max(width, 1e-4);
      }
      near = opSmoothUnion(near, away, 0.034);
    }
    const cover = std.smoothstep(pixel, -pixel, near);
    const shadow = std.smoothstep(0.03, 0, near) * 0.35;
    const look = Look({
      color: STRING,
      slope: std.clamp(slope, d.vec2f(-1.6), d.vec2f(1.6)) * 0.8,
      gloss: 0.4,
    });
    return std.mix(under * (1 - shadow), lit(look, LAMP), cover);
  };

  const airborne = (under: d.v3f, z: d.v2f, pixel: number, i: number) => {
    'use gpu';
    const pull = pulled.$[i];
    // Most of the screen is far from its way out
    const way = pull.shift;
    const along = std.saturate(std.dot(z - pull.anchor, way) / std.max(std.dot(way, way), 1e-6));
    if (std.length(z - pull.anchor - way * along) > pull.size * pull.scale + 0.2) {
      return d.vec3f(under);
    }
    let out = d.vec3f(under);
    const fall = d.vec2f(0.05, 0.085) * pull.height;
    const dark = std.smoothstep(-0.02 - 0.06 * pull.height, 0.03, into(pull, z - fall));
    out *= 1 - 0.55 * dark;
    out = cheese(out, z, pixel, i * STRINGS);

    // Its thickness, seen from a little below
    const thick = d.vec2f(0.004, 0.022) * std.saturate(pull.height);
    const deep = std.max(into(pull, z - thick), into(pull, z - thick * 0.5));
    const edge = std.mix(BAKED, DOUGH, 0.5 + perlin2d.sample(z * 40)) * 0.55;
    out = std.mix(out, edge, std.smoothstep(-pixel, pixel, deep));

    const depth = into(pull, z);
    if (depth > -pixel) {
      const p = unposed(pull, z);
      const spot = place(pull.chart, p);
      const s = sides(spot.at);
      const inner = std.min(s.x, s.y, s.z);
      const foot = (2 * pixel) / pull.scale / std.max(1 - std.dot(p, p), 0.002);
      const look = slice(spot, foot, inner);
      const lamp = d.vec2f(
        LAMP.x * pull.turn.x + LAMP.y * pull.turn.y,
        LAMP.y * pull.turn.x - LAMP.x * pull.turn.y,
      );
      out = std.mix(
        out,
        lit(look, inSlice(spot, lamp)) * 1.05,
        std.smoothstep(-pixel, pixel, depth),
      );
    }
    return out;
  };

  const pixelOf = ({ uv }: d.Infer<typeof passes.fullScreen.Vertex>) => {
    'use gpu';
    const at = uv * passes.viewport.$.size;
    const z = (at - frame.$.centre) / frame.$.radius;
    const pixel = 0.75 / frame.$.radius;
    const r = std.length(z);

    const table = cloth(z);
    let out = d.vec3f(table);
    for (const sign of frame.$.signs) {
      const ink = infinity((at - sign.xy) / sign.z) * sign.z;
      out = std.mix(out, CREAM, std.saturate(0.5 - ink) * sign.w);
    }
    const cast = std.length(z - d.vec2f(0.045, 0.075)) - OUTER;
    out *= 1 - 0.7 * std.smoothstep(0.1, -0.05, cast);

    if (r < RIM) {
      out = tiles(z, r, pixel, table);
      // The crust shades the slices' edge
      out *= std.mix(0.45, 1, std.smoothstep(RIM, 0.93, r + 0.02 * std.dot(z, LAMP)));
    }
    const ring = std.abs(r - CRUST) - PUFF * (1 + 0.16 * perlin2d.sample(z * 4 + 9));
    if (ring < pixel) {
      out = std.mix(out, lit(crust(z, r), LAMP), std.smoothstep(pixel, -pixel, ring));
    }
    for (let i = 0; i < d.i32(frame.$.pulls); i++) {
      out = airborne(out, z, pixel, i);
    }
    return d.vec4f(out, 1);
  };

  const drawing = passes.drawing({ ...passes.fullScreen, pixelOf, label: 'pizza' });

  return { frame, pulled, holes, strands, drawing };
}

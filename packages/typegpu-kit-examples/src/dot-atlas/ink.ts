// Draws a world in one ink, and its light in round dots of the other. The dots are fixed to the
// ground, and split as it nears so that they keep their size on screen. The finest are worlds

import { linearToSrgb } from '@typegpu/color';
import { passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { DOT } from './dive.ts';
import { EDGE, FINEST, INRADIUS, lattice } from './geodesic.ts';
import type { Terrain } from './terrain.ts';

/** Area of a lattice cell whose sides are 1. */
const CELL = Math.sqrt(3) / 2;
/** Least cosine between the ground and the view that dots make up for by growing. */
const GRAZING = 0.12;
/** Most a dot may reach, in sides of its lattice's cells: the next nearest are not looked at. */
const REACH = 0.8;
/** The radius of a dot that prints full light, in the spacing between dots. */
const MERGED = 0.835;
/** Radians between dots of the finest lattice. */
const FINE = EDGE / 2 ** FINEST;
/** Doublings of a small world's dots over which its light comes up from nothing. */
const DAWN = d.vec2f(0.8, 1.9);
/** Doublings by which the world dived to dawns late, before those around it, and those do. */
const FIRST = d.vec2f(-0.8, 0.65);
/**
 * How far apart the three directions start to grow, out of the 3 dots each one gains. At 1 they
 * take turns, which draws bars, and at 0 all are small at once.
 */
const STAGGER = 0.15;
/** Dots print finer on a world this many pixels in radius, down to a share of their size and pixels. */
const PRINT = { small: 24, large: 280, finest: 0.42, closest: 3.4 };
/** Cosine to the sun below which the night of a light world is one flat ink. */
const NIGHT = 0.07;
/** Pixels in radius over which a light world gains the rim round its night. */
const RIM = d.vec2f(14, 50);
/** Radii of the finest dots, in `DOT`, from where the ground is dark to where it is light. */
const SIZES = d.vec2f(0.5, 1.1);
/** Largest radius of the goal's dot, in `DOT`, while it is one of many. */
export const SWELL = 1.3;

/** A world of radius 1 and the camera, in its axes. */
export const World = d.struct({
  eye: d.vec3f,
  /** `dot(eye, eye) - 1`, which 32 bits can't tell from 0 near the ground. */
  gap: d.f32,
  sun: d.vec3f,
  number: d.u32,
  /** The ink it is drawn on: 0 or 1. */
  ink: d.f32,
});

export const Look = d.struct({
  /** Where the view looks. `right` and `up` reach its sides, in the tangents `rayThrough` takes. */
  ahead: d.vec3f,
  /** Radians per pixel. */
  pixel: d.f32,
  right: d.vec3f,
  /** Radians between dots. */
  spacing: d.f32,
  up: d.vec3f,
  relief: d.f32,
  /** The dot dived to, on the outer world, whose radius is `DOT`. */
  goal: d.vec3f,
  /** How far its radius has come to that, and the goal before it whose radius goes back. */
  chosen: d.f32,
  last: d.vec3f,
  /** 1 once the goal's dot shows the inner world. */
  arriving: d.f32,
  /** Turns the outer world's axes to those of the worlds in its dots. */
  turn: d.mat3x3f,
  outer: World,
  inner: World,
  /** Linear colours of the two inks. */
  dark: d.vec3f,
  light: d.vec3f,
  /** Radius of the goal's dot, in `DOT`. */
  swell: d.f32,
  /** Size of the dots round the goal, against what they are from further out. */
  others: d.f32,
  /** Pixels across the rim round a light world's night. */
  rim: d.f32,
});

/** The dot under a pixel: how much of the pixel it covers, and where and which it is. */
const Mark = d.struct({
  cover: d.f32,
  middle: d.vec3f,
  /** Its radius once it is one of the finest, or 0. */
  radius: d.f32,
  world: d.u32,
});

/** Where a ray meets a world: its distance, how many pixels inside the outline, and the point. */
const Hit = d.struct({ distance: d.f32, inside: d.f32, point: d.vec3f });

const meet = (eye: d.v3f, gap: number, ray: d.v3f, pixel: number) => {
  'use gpu';
  const nearest = -std.dot(eye, ray);
  const depth = nearest * nearest - gap;
  const passing = std.sqrt(std.max(1 - depth, 0));
  const inside = std.select(depth / ((1 + passing) * nearest * pixel), -1e3, nearest <= 0);
  const distance = gap / (nearest + std.sqrt(std.max(depth, 0)));
  return Hit({ distance, inside, point: std.normalize(eye + ray * distance) });
};

/** Light worlds are printed this much brighter, so that they stand out from the dark round them. */
const BLEACH = 0.62;

/** The share of the ground dots cover to print `light`, on dark ink, 0, or light, 1. */
const inked = (light: number, ink: number) => {
  'use gpu';
  const tone = std.mix(light, 1 - std.pow(light, BLEACH), ink);
  // Past 1 the dots merge
  return tone / (1.1 - tone * 0.7);
};

export function createInk(root: TgpuRoot, terrain: Terrain) {
  const look = root.createUniform(Look);

  /**
   * The dot of a world where a ray meets it. Dots are as large as the light where their middle is.
   * With `ends`, the finest are balls. The light of a small world comes up `late`, in doublings.
   */
  const dotAt = (
    world: d.Infer<typeof World>,
    ray: d.v3f,
    hit: d.Infer<typeof Hit>,
    ends: boolean,
    late: number,
  ) => {
    'use gpu';
    const p = hit.point;
    let face = d.u32(0);
    let most = d.f32(-1);
    for (let k = d.u32(0); k < lattice.faces; k++) {
      const facing = std.dot(p, lattice.normal.$[k]);
      if (facing > most) {
        most = facing;
        face = k;
      }
    }
    const flat = p * (INRADIUS / most) - lattice.origin.$[face];
    const place = d.vec2f(std.dot(flat, lattice.toI.$[face]), std.dot(flat, lattice.toJ.$[face]));

    // A pixel's size on the ground, across the view and along it
    const cosine = std.max(-std.dot(p, ray), 0.02);
    const pixel = hit.distance * look.$.pixel;
    const along = ray + p * cosine;
    const slant = std.dot(along, along);
    const stretch = 1 / (cosine * cosine) - 1;

    const seen = 1 / (std.length(world.eye) * look.$.pixel);
    const least = std.max(PRINT.finest, (PRINT.closest * look.$.pixel) / look.$.spacing);
    const print = std.mix(least, 1, std.smoothstep(PRINT.small, PRINT.large, seen));
    const spacing = look.$.spacing * print;

    // Faces stretch the lattice towards their corners
    const swell = std.sqrt(INRADIUS * (most / INRADIUS) ** 3) * EDGE;
    const spread = (spacing * hit.distance) / std.sqrt(std.max(cosine, GRAZING));
    const splits = std.log2(swell / spread);
    const coarse = std.clamp(std.floor(splits), 0, FINEST - 1);

    const dawn = std.smoothstep(DAWN.x, DAWN.y, std.log2(EDGE / (spacing * hit.distance)) - late);

    let mark = Mark({ cover: 0, middle: d.vec3f(), radius: 0, world: 0 });
    // Past the terminator the dark dots of a light world would all but close, so its night is solid
    const night = ((NIGHT - std.dot(p, world.sun)) * std.max(cosine, 0.4)) / pixel;
    // but for a rim, so that the dark side still has an edge in space
    const rim = look.$.rim * std.smoothstep(RIM.x, RIM.y, seen);
    const shade = std.saturate(night + 0.5) * world.ink * dawn;
    mark.cover = shade * std.saturate(hit.inside - rim + 0.5);
    if (hit.inside < rim - 0.5 && shade > 0) {
      mark.cover = 0;
      return mark;
    }
    if (mark.cover >= 1) {
      return mark;
    }
    for (let k = d.u32(0); k < 6; k++) {
      // The three corners of the triangle around the pixel, in the coarse lattice, then the fine
      const own = coarse + std.select(d.f32(0), d.f32(1), k >= 3);
      const count = std.exp2(own);
      const cell = std.floor(place * count);
      const within = place * count - cell;
      const far = within.x + within.y > 1;
      const corner = k % 3;
      let step = d.vec2f(std.select(d.f32(0), d.f32(1), far));
      if (corner === 1) {
        step = d.vec2f(1, 0);
      }
      if (corner === 2) {
        step = d.vec2f(0, 1);
      }
      const at = cell + step;

      // Even places are in the coarser lattice too. The rest appear along one direction at a time
      const odd = std.fract(at * 0.5) * 2;
      const both = odd.x + odd.y;
      if (k >= 3 && both < 0.5) {
        continue;
      }
      const turn = std.select(std.select(d.f32(0), d.f32(1), odd.y > 0.5), d.f32(2), both > 1.5);

      const share = at / count;
      const middle = std.normalize(
        lattice.origin.$[face] +
          lattice.alongI.$[face] * share.x +
          lattice.alongJ.$[face] * share.y,
      );
      // Each dot measures its own distance, so that all its pixels agree on its size
      const away = world.eye - middle;
      const distance = std.length(away);
      const facing = std.dot(middle, away) / distance;
      const wide = (spacing * distance) / std.sqrt(std.max(facing, GRAZING));
      const level = std.log2(swell / wide);
      let grown = d.f32(1);
      if (both > 0.5) {
        const added = std.exp2(2 * (std.min(level, FINEST) - own + 1)) - 1;
        grown = std.smoothstep(0, 1, (added - turn * STAGGER) / (3 - 2 * STAGGER));
      } else if (own < 0.5) {
        grown = std.saturate(level + 1);
      }
      if (grown <= 0) {
        continue;
      }
      const side = swell / count;
      const off = p - middle;
      const length = std.length(off);
      const ending = std.select(d.f32(0), std.smoothstep(FINEST - 1.8, FINEST - 0.3, level), ends);
      const largest = std.min(wide * MERGED * std.sqrt(grown), side * REACH);
      // Seen from the side a ball reaches further than the dot it lay as
      const passing = std.length(away + ray * -std.dot(away, ray));
      const reach = std.mix(largest, SWELL * DOT, ending) + pixel;
      const ball = ending > 0 && passing < reach;
      if (length > reach && !ball) {
        continue;
      }
      // Where the lattice ends, the ground still shows in the sizes of the dots
      const resolved = std.mix(wide, FINE, ending);
      const light = terrain.light(middle, world.number, resolved, world.sun, look.$.relief);
      const covers = inked(light, world.ink) * dawn * grown;
      let radius = std.min(wide * std.sqrt((CELL / Math.PI) * covers), side * REACH);
      if (ending > 0) {
        let full = std.mix(SIZES.x, SIZES.y, std.sqrt(std.mix(light, 1 - light, world.ink)));
        full *= look.$.others;
        if (std.distance(middle, look.$.goal) < DOT) {
          full = std.mix(full, look.$.swell, look.$.chosen);
        } else if (std.distance(middle, look.$.last) < DOT) {
          full = std.mix(1, full, look.$.chosen);
        }
        radius = std.mix(radius, full * DOT, ending);
      }

      const lean = std.dot(off, along);
      const blur =
        pixel * std.sqrt(1 + (stretch * lean * lean) / std.max(slant * length * length, 1e-20));
      let inside = (radius - length) / blur;

      if (ends && level > FINEST - 1) {
        // Seen from the side, a ball stands where the dot lay
        const from = away / radius;
        const sphere = meet(from, std.dot(from, from) - 1, ray, look.$.pixel);
        inside = std.mix(inside, sphere.inside, std.smoothstep(FINEST - 1, FINEST + 1, level));
      }
      const covered = std.saturate(inside + 0.5);
      if (covered > mark.cover) {
        const finest = d.vec2u(share * 2 ** FINEST + 0.5);
        mark = Mark({
          cover: covered,
          middle,
          radius: std.select(d.f32(0), radius, ending >= 1),
          world: lattice.worldAt(face, finest.x, finest.y),
        });
        if (covered >= 1) {
          break;
        }
      }
    }
    return mark;
  };

  const pixelOf = (corner: d.Infer<typeof passes.ScreenVertex>) => {
    'use gpu';
    const at = d.vec2f(corner.uv.x * 2 - 1, 1 - corner.uv.y * 2);
    const aside = look.$.right * at.x + look.$.up * at.y;
    const ray = std.normalize(look.$.ahead * (1 - std.dot(aside, aside) / 4) + aside);
    const pixel = look.$.pixel;
    const outer = World(look.$.outer);
    const inner = World(look.$.inner);

    // 0 where the pixel is dark ink, 1 where light
    let ink = 1 - outer.ink;
    let arrived = d.f32(0);
    const turned = look.$.turn * ray;
    if (look.$.arriving > 0.5) {
      const hit = meet(inner.eye, inner.gap, turned, pixel);
      arrived = std.saturate(hit.inside + 0.5);
      if (arrived > 0) {
        const mark = dotAt(inner, turned, hit, false, d.f32(0));
        ink = std.mix(inner.ink, 1 - inner.ink, mark.cover);
      }
    }

    if (arrived < 1) {
      let behind = 1 - outer.ink;
      const hit = meet(outer.eye, outer.gap, ray, pixel);
      const covered = std.saturate(hit.inside + 0.5);
      if (covered > 0) {
        const mark = dotAt(outer, ray, hit, true, d.f32(0));
        let dot = 1 - outer.ink;
        const eye = look.$.turn * ((outer.eye - mark.middle) / std.max(mark.radius, 1e-9));
        // The goal's own dot is the inner world, drawn above
        if (mark.cover > 0 && mark.radius > 0 && std.dot(eye, eye) < 1e5) {
          const other = World({
            eye,
            gap: std.dot(eye, eye) - 1,
            sun: inner.sun,
            number: mark.world,
            ink: inner.ink,
          });
          const seen = meet(eye, other.gap, turned, pixel);
          let first = d.f32(0);
          if (std.distance(mark.middle, look.$.goal) < DOT) {
            first = look.$.chosen;
          } else if (std.distance(mark.middle, look.$.last) < DOT) {
            first = 1 - look.$.chosen;
          }
          const marks = dotAt(other, turned, seen, false, std.mix(FIRST.y, FIRST.x, first));
          dot = std.mix(dot, 1 - dot, marks.cover);
        }
        const ground = std.mix(outer.ink, dot, mark.cover);
        behind = std.mix(behind, ground, covered);
      }
      ink = std.mix(behind, ink, arrived);
    }
    return d.vec4f(linearToSrgb(std.mix(look.$.dark, look.$.light, ink)), 1);
  };

  return {
    look,
    drawing: passes
      .drawing({ label: 'worlds', ...passes.fullScreen, pixelOf, only: 'color' })
      .pipe(terrain.inject()),
  };
}

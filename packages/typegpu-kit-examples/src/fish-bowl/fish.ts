// A fancy goldfish from above, drawn from distances in its lane's own coordinates

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { SIDE } from './plane.ts';

/** Nose and tail root along the fish, from its middle. */
const NOSE = 0.5;
const ROOT = -0.16;
const BODY = NOSE - ROOT;
const TAIL = 0.52;
/** How much wider than its drawing a fish swims. */
const PLUMP = 1.16;
const EYE = { x: 0.35, y: 0.115, size: 0.043 };

/** Base, patch and tail colours by lane. */
const BASE = tgpu.const(d.arrayOf(d.vec3f, 6), [
  d.vec3f(1, 0.2, 0.012),
  d.vec3f(0.95, 0.9, 0.8),
  d.vec3f(1, 0.47, 0.03),
  d.vec3f(0.93, 0.88, 0.78),
  d.vec3f(0.9, 0.085, 0.02),
  d.vec3f(0.035, 0.035, 0.06),
]);
const PATCH = tgpu.const(d.arrayOf(d.vec3f, 6), [
  d.vec3f(1, 0.5, 0.06),
  d.vec3f(0.92, 0.06, 0.012),
  d.vec3f(1, 0.85, 0.6),
  d.vec3f(0.03, 0.03, 0.05),
  d.vec3f(0.96, 0.85, 0.7),
  d.vec3f(1, 0.28, 0.02),
]);
/** What a fish too small to see fades to. */
export const MEAN = d.vec3f(0.62, 0.3, 0.12);

export const Shape = d.struct({
  /** Straightened coordinates, and the half-width of the body there. */
  at: d.vec2f,
  wide: d.f32,
  body: d.f32,
  tail: d.f32,
  fins: d.f32,
  /** From -1 to 1 across the tail. */
  fan: d.f32,
});

const rotated = (at: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(at.x * c + at.y * s, at.y * c - at.x * s);
};

/** The parts of a fish at `at` that cover a pixel `soft` wide. */
export const shapeAt = (at: d.v2f, name: number, beat: number, soft: number) => {
  'use gpu';
  const phase = beat + d.f32(name) * 2.4;
  const back = std.max(0.42 - at.x, 0);
  const sway = 0.1 * back * (0.45 + back) * std.sin(at.x * 5.5 + phase);
  const p = d.vec2f(at.x, (at.y + sway) / PLUMP);
  const side = std.abs(p.y);

  const t = std.saturate((NOSE - p.x) / BODY);
  const wide =
    0.475 * std.pow(t, 0.52) * std.pow(1 - t, 0.85) + 0.028 * std.smoothstep(0.3, 0.9, t);
  const ends = std.max(p.x - NOSE, ROOT - 0.04 - p.x);
  const body = std.smoothstep(soft, -soft, std.max((side - wide) * 0.8, ends));

  // Two lobes that spread and ripple
  const down = (ROOT + 0.05 - p.x) / TAIL;
  const spread = 0.03 + 0.25 * std.pow(std.saturate(down), 0.75);
  const fan = p.y / spread;
  const across = std.abs(fan);
  const end =
    0.52 +
    0.46 * std.smoothstep(0, 0.65, across) -
    0.3 * std.pow(std.min(across, 1.2), 5) +
    0.025 * std.sin(fan * 9 + phase * 1.3);
  const tail =
    std.smoothstep(soft, -soft, (side - spread) * 0.9) *
    std.smoothstep(soft, -soft, (down - end) * TAIL) *
    std.smoothstep(-soft, soft, down * TAIL);

  // Pectoral and pelvic fins, sculling
  const scull = 0.18 * std.sin(phase * 0.8);
  const f = d.vec2f(p.x - 0.2, side - 0.1);
  const g = rotated(f, 2.15 + scull);
  const oval = std.length((g - d.vec2f(0.1, 0)) / d.vec2f(0.125, 0.055 + 0.18 * std.max(g.x, 0)));
  const h = d.vec2f(p.x + 0.03, side - 0.08);
  const small = std.length((rotated(h, 2.4 - scull) - d.vec2f(0.06, 0)) / d.vec2f(0.075, 0.032));
  const fins = std.max(
    std.smoothstep(soft, -soft, (oval - 1) * 0.06),
    std.smoothstep(soft, -soft, (small - 1) * 0.035),
  );
  return Shape({ at: p, wide, body, tail, fins, fan });
};

/** Its shadow's darkness. */
export const shadowAt = (at: d.v2f, name: number, beat: number, soft: number) => {
  'use gpu';
  const shape = shapeAt(at, name, beat, soft);
  return std.max(shape.body, std.max(shape.tail * 0.55, shape.fins * 0.45));
};

/** Colour, premultiplied, and cover. `light` is the way to the sun along the water. */
export const fishAt = (at: d.v2f, name: number, beat: number, soft: number, light: d.v2f) => {
  'use gpu';
  const shape = shapeAt(at, name, beat, soft);
  const p = shape.at;
  const kind = d.u32(name / 8) % 6;
  const seed = d.f32(name) * 7.31;
  const fine = 1 - std.smoothstep(0.012, 0.05, soft);

  // Koi patches, sharp-edged
  const blot = perlin2d.sample(p * d.vec2f(4.2, 5) + d.vec2f(seed, seed * 1.7));
  const patched = std.smoothstep(-0.03, 0.03, blot - 0.04) * fine;
  const base = BASE.$[kind];
  let skin = std.mix(
    base,
    PATCH.$[kind],
    patched * std.select(d.f32(0.6), d.f32(1), kind % 2 === 1),
  );
  // One kind wears a red cap, to follow from the rim to the middle
  const cap = std.smoothstep(
    0.02,
    -0.02,
    std.length((p - d.vec2f(0.3, 0)) * d.vec2f(1, 1.15)) - 0.105,
  );
  if (kind === 3) skin = std.mix(skin, d.vec3f(0.95, 0.03, 0.015), cap);

  // The body's roundness, from its half-width
  const across = std.clamp(p.y / std.max(shape.wide, 0.01), -1, 1);
  const up = std.sqrt(std.max(1 - across * across, 0.02));
  const bend = std.sin(p.x * 5.5 + beat + d.f32(name) * 2.4) * 0.12;
  const normal = std.normalize(d.vec3f((p.x - 0.16) * 1.25, across * 0.95 + bend * 0.4, up + 0.12));

  // Scales: rows of arcs, brighter at their rims
  const cell = d.vec2f(p.x * 26, std.asin(across * 0.98) * 5.2);
  const row = std.floor(cell.x);
  const q = d.vec2f(std.fract(cell.x), std.fract(cell.y + 0.5 * (row % 2)) - 0.5);
  const scale = std.smoothstep(0.25, 0.75, std.length(d.vec2f(q.x * 0.8, q.y * 1.2)));
  const scaled = std.smoothstep(0.3, 0.2, p.x) * std.smoothstep(-0.2, -0.1, p.x) * fine;
  skin = skin * (1 - scale * 0.28 * scaled);

  const sun = std.normalize(d.vec3f(light * 0.75, 0.8));
  const half = std.normalize(sun + d.vec3f(0, 0, 1));
  const lit = std.saturate(std.dot(normal, sun));
  const shine = std.saturate(std.dot(normal, half));
  const gloss = std.pow(shine, 110) * 2.6 + std.pow(shine, 16) * 0.3;
  let body = skin * (0.3 + 0.95 * lit) + d.vec3f(1, 0.97, 0.9) * gloss;
  body = body + skin * d.vec3f(0.05, 0.3, 0.32) * (1 - up);
  // The dorsal fin, a ridge along the back
  const ridge =
    std.smoothstep(0.016, 0.004, std.abs(p.y)) *
    std.smoothstep(0.2, 0.1, p.x) *
    std.smoothstep(-0.16, -0.08, p.x);
  body = std.mix(body, skin * 0.45, ridge * 0.6 * fine);

  // Eyes on the sides of the head
  const e = d.vec2f(p.x - EYE.x, std.abs(p.y) - EYE.y);
  const eye = std.length(e);
  const ball = std.smoothstep(soft, -soft, eye - EYE.size);
  const pupil = std.smoothstep(
    soft,
    -soft,
    std.length(e - d.vec2f(0.006, 0.006)) - EYE.size * 0.66,
  );
  const glint = std.smoothstep(soft, -soft, std.length(e - light * 0.016) - EYE.size * 0.24);
  body = std.mix(body, d.vec3f(1, 0.72, 0.16), ball);
  body = std.mix(body, d.vec3f(0.006, 0.006, 0.012), pupil);
  body = std.mix(body, d.vec3f(2.2), glint);

  // Veils: rays run out from the root, and thin toward the edge
  const rays = 0.78 + 0.22 * std.sin(shape.fan * 24) * fine;
  const out = std.saturate((ROOT - p.x) / TAIL);
  const veil = std.mix(skin, d.vec3f(1, 0.93, 0.82), 0.12 + out * 0.38) * rays * 1.05;
  const thin = shape.tail * std.mix(d.f32(0.96), d.f32(0.62), out);
  const fin = shape.fins * 0.7;
  const under = std.max(thin, fin);
  const solid = std.max(shape.body, ball);
  return d.vec4f(std.mix(veil * under, body, solid), std.max(under, solid));
};

/** The nearest fish of a lane's train, whose first is at `lead`: distances from its middle. */
export const nearest = (at: d.v2f, lead: number) => {
  'use gpu';
  const along = at.x - lead + SIDE / 2;
  return d.vec2f(along - std.floor(along / SIDE) * SIDE - SIDE / 2, at.y);
};

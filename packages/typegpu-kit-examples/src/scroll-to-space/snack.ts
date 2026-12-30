import { opSmoothUnion, sdSphere } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import { ITEMS, Skin } from './props.ts';
import type { Look } from './shapes.ts';

// The cookie

const CHIPS = Array.from({ length: 13 }, (_, k) => {
  const out = 0.92 * Math.sqrt((k + 0.4) / 13);
  return d.vec3f(
    Math.cos(k * 2.4) * out * 0.88,
    Math.sin(k * 2.4) * out * 0.88,
    0.05 + 0.055 * (((k * 5) % 7) / 3),
  );
});
const chipsAt = tgpu.const(d.arrayOf(d.vec3f, CHIPS.length), CHIPS);

const chips = (p: d.v3f) => {
  'use gpu';
  let gap = d.f32(10);
  // Both faces have chips, the back one turned
  const q = d.vec3f(p.x * std.sign(p.z + 1e-4), p.y, std.abs(p.z));
  for (let k = 0; k < CHIPS.length; k++) {
    gap = std.min(
      gap,
      sdSphere(
        (q - d.vec3f(chipsAt.$[k].xy, 0.16)) * d.vec3f(1, 1 + 0.3 * chipsAt.$[k].x, 1.05),
        0.075 + chipsAt.$[k].z * 0.45,
      ),
    );
  }
  return gap * 0.8;
};

const dough = (p: d.v3f) => {
  'use gpu';
  const angle = std.atan2(p.y, p.x);
  const round = 0.98 + 0.025 * std.sin(angle * 5 + 1) + 0.015 * std.sin(angle * 11);
  const lumpy =
    0.012 * std.sin(p.x * 13 + 1) * std.sin(p.y * 12) +
    0.008 * std.sin(p.x * 27) * std.sin(p.y * 31 + 2);
  const flat = d.vec2f(std.length(p.xy) - round + 0.17, std.abs(p.z) - 0.03);
  return (
    (std.length(std.max(flat, d.vec2f())) + std.min(std.max(flat.x, flat.y), 0) - 0.16 - lumpy) *
    0.85
  );
};

export const cookie: Look = {
  label: 'cookie',
  item: ITEMS.cookie,
  bounds: d.vec3f(1.08, 1.08, 0.36),
  field: (p) => {
    'use gpu';
    return std.min(dough(p), chips(p));
  },
  skin: (p, _time, size, heat) => {
    'use gpu';
    const chip = chips(p) < dough(p);
    const rim = std.smoothstep(0.55, 1.02, std.length(p.xy));
    const speckle = 0.5 + 0.5 * std.sin(p.x * 41 + std.sin(p.y * 37) * 2) * std.sin(p.y * 43);
    let color = std.mix(
      d.vec3f(0.66, 0.36, 0.13),
      d.vec3f(0.4, 0.16, 0.045),
      rim * 0.75 + speckle * 0.18,
    );
    color *= 1 - 0.5 * size.z;
    let gloss = d.f32(0.12);
    if (chip) {
      color = d.vec3f(0.085, 0.032, 0.014) * (1 - 0.5 * size.z);
      gloss = 0.6;
    }
    // It chars, and glows through its cracks
    color *= 1 - 0.7 * heat;
    const crack = std.abs(
      std.sin(p.x * 7 + 2.2 * std.sin(p.y * 5)) + std.sin(p.y * 8 + 2 * std.sin(p.x * 4)),
    );
    // Hottest at the rim that meets the air
    const front = std.smoothstep(-0.25, 1, std.dot(p.xy, size.xy));
    const ember =
      std.smoothstep(0.42, 0.02, crack) * (0.25 + 1.3 * front) + 2.4 * front * front * rim + 0.06;
    return Skin({
      color,
      gloss,
      glow: d.vec3f(0.9, 0.15, 0.015) * (ember * heat * std.select(d.f32(1), d.f32(0.12), chip)),
      alpha: 1,
    });
  },
};

// The milk

/** Points of the crown, and drops that fly off it. */
const SPIKES = 9;
const DROPS = 7;
/** Seconds of the splash before the cookie meets the milk. */
const UNDER = 0.045;

/**
 * The glass, in metres: its height, its radius at the foot and the rim, the milk's level, and
 * the height that its own space starts at, the middle of the splash.
 */
export const GLASS = { tall: 2.7, low: 0.86, high: 1.14, milk: 2.05, middle: 2 };

const wallAt = (y: number) => {
  'use gpu';
  return std.mix(GLASS.low, GLASS.high, std.saturate(y / GLASS.tall));
};

/** How far the milk has risen to the rim, as the cookie goes under. */
const risen = (splash: number) => {
  'use gpu';
  return 0.6 * std.smoothstep(UNDER, 0.15, splash);
};

const pour = (p: d.v3f, splash: number) => {
  'use gpu';
  const out = std.length(p.xz);
  const wave =
    (0.13 * std.sin(out * 7 - splash * 16) * std.exp(-splash * 1.6) + risen(splash)) *
    std.step(0.001, splash);
  const flat = d.vec2f(
    out - wallAt(p.y) + 0.09,
    std.abs(p.y - (GLASS.milk + 0.14 + wave) / 2) - (GLASS.milk - 0.14 + wave) / 2,
  );
  return (std.length(std.max(flat, d.vec2f())) + std.min(std.max(flat.x, flat.y), 0)) * 0.9;
};

/** A crown of milk that a cookie throws up as it goes under. */
const crown = (p: d.v3f, since: number) => {
  'use gpu';
  const splash = since - UNDER;
  if (splash <= 0 || splash > 2.2) {
    return d.f32(50);
  }
  const angle = std.atan2(p.z, p.x);
  const out = std.length(p.xz);
  const up = p.y - GLASS.milk;
  // Its wall climbs out of the glass, leans outwards over the rim and ends in points
  const sector = (2 * Math.PI) / SPIKES;
  const k = std.floor(angle / sector + 0.5);
  const off = angle - k * sector;
  const lively = 0.82 + 0.18 * std.sin(k * 5.3 + 1);
  const least = std.max(splash * 10.6 - 9.8 * splash * splash, -0.4);
  const high = least * lively;
  const lean = 0.4 + splash * 0.7;
  const point = std.pow(std.abs(std.cos((off / sector) * Math.PI)), 1.6);
  const top = std.mix(least * 0.52, high, point);
  const wallAcross =
    out - 0.95 - 0.18 * std.saturate(up) - std.pow(std.max(up - 0.6, 0), 1.25) * lean;
  const thick = 0.17 * std.exp(-splash * 0.9) * std.mix(1, 0.6, std.saturate(up / 2.4));
  const wall = std.max(std.abs(wallAcross) - thick, up - top, -up - 0.3);
  // It keeps to the inside of the glass until it is over the rim
  const held = std.min(out - wallAt(p.y) + 0.07, GLASS.tall + 0.04 - p.y);
  const grown = std.smoothstep(0, 0.14, splash);
  // A bead gathers at each point
  const tip = 0.95 + 0.18 * std.saturate(high) + std.pow(std.max(high - 0.6, 0), 1.25) * lean;
  const bead = d.vec3f(out - tip, up - high, off * out);
  let gap = opSmoothUnion(
    std.max(wall, held),
    std.length(bead) - 0.2 * lively * grown,
    0.26 * grown + 0.01,
  );
  // More have left it already, big ones and small ones
  for (const ring of tgpu.unroll([0, 1])) {
    const wide = (2 * Math.PI) / (DROPS + ring * 2);
    const n = std.floor((angle + ring * 0.4) / wide + 0.5);
    const wild = 0.7 + 0.3 * std.sin(n * 4.1 + 2 + ring * 1.7);
    const flown = d.vec3f(
      out - 0.75 - splash * (2.7 - ring * 0.9) * wild,
      up - splash * (13.5 - 4 * wild + ring * 1.6) + 9.8 * splash * splash,
      (angle + ring * 0.4 - n * wide) * out,
    );
    gap = std.min(gap, std.length(flown) - (0.25 - ring * 0.12) * wild * wild * grown);
  }
  return gap * 0.55;
};

export const milk: Look = {
  label: 'glass of milk',
  item: ITEMS.milk,
  bounds: d.vec3f(1),
  sized: 'round',
  field: (point, time) => {
    'use gpu';
    const p = point + d.vec3f(0, GLASS.middle, 0);
    const out = std.length(p.xz);
    const wall = std.max(
      std.abs(out - wallAt(p.y)) - 0.035,
      std.abs(p.y - GLASS.tall / 2) - GLASS.tall / 2,
    );
    const lip = std.length(d.vec2f(out - GLASS.high, p.y - GLASS.tall)) - 0.05;
    return std.min(std.min(wall * 0.95, lip), std.min(pour(p, time), crown(p, time)));
  },
  skin: (point, time) => {
    'use gpu';
    const p = point + d.vec3f(0, GLASS.middle, 0);
    const white = d.vec3f(0.93, 0.9, 0.84);
    const out = std.length(p.xz);
    const inside = p.y < GLASS.milk + 0.04 + risen(time) && p.y > 0.12 && out < GLASS.high + 0.08;
    if (std.min(pour(p, time), crown(p, time)) < 0.03 || inside) {
      return Skin({
        color: white,
        gloss: std.select(d.f32(0.5), d.f32(0.95), inside),
        glow: white * 0.42,
        alpha: 1,
      });
    }
    const lip =
      std.smoothstep(0.12, 0, std.abs(p.y - GLASS.tall)) + std.smoothstep(0.16, 0.06, p.y);
    return Skin({
      color: d.vec3f(0.62, 0.72, 0.74),
      gloss: 1,
      glow: d.vec3f(),
      alpha: 0.3 + 0.45 * std.saturate(lip),
    });
  },
};

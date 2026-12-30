import { opSmoothUnion, sdCapsule, sdRoundedBox3d, sdSphere, sdTorus } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { ITEMS } from './props.ts';
import { CORAL, CREAM, egg, matte, turned, type Look } from './shapes.ts';

/** How much bigger the frog is than its leaf was made for. */
const BIG = 1.35;
const LEAF = -0.02;

const frogBody = (point: d.v3f, time: number) => {
  'use gpu';
  const breath = 1 + 0.025 * std.sin(time * 1.6);
  const p = d.vec3f(std.abs(point.x), point.y, point.z);
  let gap = egg(p - d.vec3f(0, 0.62, -0.05), d.vec3f(0.6 * breath, 0.58, 0.55 * breath));
  gap = opSmoothUnion(gap, egg(p - d.vec3f(0, 1.18, 0.1), d.vec3f(0.62, 0.38, 0.5)), 0.12);
  gap = opSmoothUnion(gap, sdSphere(p - d.vec3f(0.34, 1.5, 0.16), 0.2), 0.07);
  // Folded legs, and arms that rest between them
  gap = opSmoothUnion(gap, egg(p - d.vec3f(0.6, 0.3, 0.12), d.vec3f(0.26, 0.28, 0.46)), 0.08);
  gap = opSmoothUnion(gap, egg(p - d.vec3f(0.66, 0.09, 0.5), d.vec3f(0.24, 0.08, 0.26)), 0.06);
  gap = opSmoothUnion(
    gap,
    sdCapsule(p, d.vec3f(0.42, 0.75, 0.3), d.vec3f(0.24, 0.12, 0.58), 0.1),
    0.08,
  );
  return gap;
};

const eyes = (point: d.v3f) => {
  'use gpu';
  return sdSphere(d.vec3f(std.abs(point.x), point.yz) - d.vec3f(0.35, 1.52, 0.24), 0.165);
};

/** `gust` from 0 to 1 blows its end upwards. */
const scarf = (point: d.v3f, time: number, gust: number) => {
  'use gpu';
  const lifted = turned(point.xy - d.vec2f(0.4, 0.93), gust * 1.15 * std.step(0.4, point.x));
  const p = std.mix(
    point,
    d.vec3f(lifted + d.vec2f(0.4, 0.93), point.z),
    std.saturate((point.x - 0.4) * 8 + 0.5),
  );
  const ring = sdTorus((p - d.vec3f(0, 0.93, 0.06)) * d.vec3f(1, 0.8, 1.12), 0.47, 0.115) * 0.8;
  // Its end streams out in what little wind there is
  const x = std.saturate((p.x - 0.35) / 1.3);
  const wave = 0.1 * std.sin(p.x * 5 - time * 3.2) * x;
  const end = sdRoundedBox3d(
    p - d.vec3f(0.95, 0.9 + wave - x * 0.12, 0.18 + wave * 0.6),
    d.vec3f(0.56, 0.12, 0.03),
    0.025,
  );
  return std.min(ring, end * 0.7);
};

const envelope = (point: d.v3f) => {
  'use gpu';
  // A drop with its point down, as tall balloons hang
  const p = point - d.vec3f(0, 6.1, 0);
  const taper = std.smoothstep(1.2, -3, p.y);
  const wide = 1 - 0.78 * taper * taper;
  const out = std.length(p.xz);
  const gore = 0.03 * std.abs(std.sin(std.atan2(p.z, p.x) * 8));
  return (std.length(d.vec3f((out + gore) / wide, p.y * 0.83, 0)) - 2.05) * 0.55;
};

const pad = (p: d.v3f) => {
  'use gpu';
  const out = std.length(p.xz);
  const curl = 0.16 * std.smoothstep(0.9, 1.4, out);
  const flat = d.vec2f(out - 1.34, std.abs(p.y - LEAF - curl) - 0.035);
  return (std.length(std.max(flat, d.vec2f())) + std.min(std.max(flat.x, flat.y), 0) - 0.03) * 0.8;
};

const cords = (p: d.v3f) => {
  'use gpu';
  // Two on each side, behind his eyes
  const q = d.vec3f(std.abs(p.x), p.y, std.abs(p.z + 0.3));
  return sdCapsule(q, d.vec3f(1.3, 0.1, 0.34), d.vec3f(0.3, 3.75, 0.1), 0.02);
};

export const frog: Look = {
  label: 'frog',
  item: ITEMS.frog,
  bounds: d.vec3f(2.3, 4.6, 2.2),
  field: (point, time, size) => {
    'use gpu';
    const p = point + d.vec3f(0, 4.1, 0);
    const balloon = std.min(envelope(p), cords(p));
    if (p.y > 3.2) {
      // Up here the frog is farther than its height tells
      return std.min(balloon, p.y - 2.5);
    }
    const q = p / BIG;
    const creature = std.min(frogBody(q, time), eyes(q), scarf(q, time, size.x));
    return std.min(balloon, creature * BIG, pad(p));
  },
  skin: (point, time, size, lids) => {
    'use gpu';
    const whole = point + d.vec3f(0, 4.1, 0);
    const p = whole / BIG;
    const body = frogBody(p, time) * BIG;
    const eye = eyes(p) * BIG;
    const wool = scarf(p, time, size.x) * BIG;
    const leaf = pad(whole);
    const bag = envelope(whole);
    const least = std.min(body, eye, wool, leaf, bag, cords(whole));
    if (eye <= least) {
      // Heavy lids, that close slowly, and eyes that follow a cookie
      const q = d.vec3f(std.abs(p.x) - 0.35, p.y - 1.52, p.z - 0.24);
      if (q.y > 0.035 - lids * 0.3 || q.y < -0.12) {
        return matte(d.vec3f(0.17, 0.4, 0.07), d.f32(0.6));
      }
      const pupil =
        std.length(
          (d.vec2f(p.x - 0.35 * std.sign(p.x), q.y) - size.yz * 0.07) * d.vec2f(0.75, 1.35),
        ) < 0.085;
      return matte(std.select(d.vec3f(0.95, 0.72, 0.2), d.vec3f(0.01), pupil), d.f32(1));
    }
    if (body <= least) {
      const belly =
        std.smoothstep(0.1, 0.3, p.z - 0.12 - std.abs(p.x) * 0.55) * std.smoothstep(1.06, 0.9, p.y);
      let color = std.mix(d.vec3f(0.17, 0.42, 0.06), d.vec3f(0.72, 0.74, 0.36), belly);
      const spots = std.smoothstep(
        0.75,
        0.85,
        std.sin(p.x * 9 + 1) * std.sin(p.y * 8) * std.sin(p.z * 9 + 2) * 1.6,
      );
      color = std.mix(color, d.vec3f(0.08, 0.26, 0.04), spots * (1 - belly));
      // A long and level smile
      const smile = std.abs(p.y - 1.08 - 0.16 * p.x * p.x);
      const lips =
        std.smoothstep(0.028, 0.012, smile) * std.step(std.abs(p.x), 0.46) * std.step(0.2, p.z);
      color *= 1 - 0.85 * lips;
      const cheek =
        std.smoothstep(0.14, 0.02, std.length(d.vec2f(std.abs(p.x) - 0.47, p.y - 1.17))) *
        std.step(0.1, p.z);
      color = std.mix(color, d.vec3f(0.75, 0.3, 0.16), cheek * 0.55);
      return matte(color, d.f32(0.55));
    }
    if (wool <= least) {
      const knit = 0.8 + 0.2 * std.sin(p.x * 60) * std.sin(p.y * 60);
      const stripe = std.step(0.5, std.fract(p.x * 3.4));
      return matte(std.mix(CORAL, CREAM, stripe * std.step(0.5, p.x)) * knit, d.f32(0));
    }
    if (leaf <= least) {
      const vein = std.smoothstep(
        0.03,
        0.01,
        std.abs(std.sin(std.atan2(whole.z, whole.x) * 5)) * std.length(whole.xz) * 0.2,
      );
      return matte(std.mix(d.vec3f(0.06, 0.28, 0.12), d.vec3f(0.25, 0.5, 0.22), vein), d.f32(0.45));
    }
    if (bag <= least) {
      const gore = std.floor((std.atan2(whole.z, whole.x) / (2 * Math.PI)) * 16 + 0.5);
      const odd = std.step(0.5, std.fract(gore * 0.5 + 0.25));
      const band = std.step(std.abs(whole.y - 5.6), 0.34);
      let color = std.mix(d.vec3f(0.9, 0.42, 0.1), CREAM, odd);
      color = std.mix(color, d.vec3f(0.07, 0.2, 0.32), band);
      return matte(color, d.f32(0.4));
    }
    return matte(d.vec3f(0.5, 0.42, 0.3), d.f32(0.1));
  },
};

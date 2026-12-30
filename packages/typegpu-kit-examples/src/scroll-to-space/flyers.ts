import { opSmoothUnion, sdCapsule, sdRoundedBox3d } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { GEESE, ITEMS } from './props.ts';
import { CORAL, egg, INK, matte, turned, type Look } from './shapes.ts';

// The kite, which hangs from its string

const sail = (point: d.v3f) => {
  'use gpu';
  const bow = 0.16 * point.x * point.x;
  const p = d.vec3f(std.abs(point.x), point.y, point.z + bow);
  const low = std.step(p.y, 0.35);
  const corner = std.normalize(std.mix(d.vec2f(1.15, 1.25), d.vec2f(2.05, -1.25), low));
  const edge = std.dot(p.xy - d.vec2f(1.25, 0.35), corner);
  return std.max(edge, std.abs(p.z) - 0.03) * 0.8 - 0.012;
};
const tailAt = (y: number, time: number) => {
  'use gpu';
  const down = std.max(-1.7 - y, 0);
  return d.vec2f(std.sin(down * 1.5 - time * 3.4) * 0.33 * std.saturate(down) - down * 0.18, 0);
};
const tail = (p: d.v3f, time: number) => {
  'use gpu';
  const at = tailAt(p.y, time);
  const line = std.max(std.length(p.xz - at) - 0.022, std.abs(p.y + 3.6) - 1.95);
  const down = std.clamp(std.round((-p.y - 2.3) / 0.75), 0, 4);
  const y = -2.3 - down * 0.75;
  const knot = p - d.vec3f(tailAt(y, time), y).xzy;
  const bow = std.max(
    std.abs(knot.y) - 0.035 - std.abs(knot.x) * 0.5,
    std.abs(knot.x) - 0.3,
    std.abs(knot.z) - 0.04,
  );
  return std.min(line, bow * 0.7) * 0.75;
};

export const kite: Look = {
  label: 'kite',
  item: ITEMS.kite,
  bounds: d.vec3f(2, 5.7, 1),
  field: (p, time) => {
    'use gpu';
    return std.min(sail(p), tail(p, time));
  },
  skin: (p, time) => {
    'use gpu';
    if (tail(p, time) < sail(p)) {
      const down = std.round((-p.y - 2.3) / 0.75);
      return matte(
        std.select(CORAL, d.vec3f(0.95, 0.62, 0.12), std.fract(down * 0.5) > 0.2),
        d.f32(0.1),
      );
    }
    const quarter = std.sign(p.x) * std.sign(p.y - 0.35) > 0;
    const spar = std.min(std.abs(p.x), std.abs(p.y - 0.35)) < 0.03;
    const color = std.select(d.vec3f(0.95, 0.62, 0.12), CORAL, quarter);
    return matte(std.select(color, d.vec3f(0.3, 0.17, 0.08), spar), d.f32(0.15));
  },
};

// A goose, its beak towards +x

/** A wing's outline: `along` it from the shoulder, and `x` from its leading edge back. */
const blade = (x: number, along: number, reach: number, chord: number) => {
  'use gpu';
  const share = std.saturate(along / reach);
  const wide = chord * std.sqrt(std.max(1 - share * share * 0.92, 0.02));
  // Feathers part at the back edge
  const fringe = 0.022 * std.abs(std.sin(along * 13));
  return std.max(std.abs(x + chord * 0.25 * share) - wide + fringe, along - reach, -along);
};
const feathers = (point: d.v3f, time: number) => {
  'use gpu';
  const beat = std.sin(time * 5.2);
  const p = d.vec3f(point.x, point.y, std.abs(point.z));
  // Each half of a wing turns about its joint, the outer one late
  const a = turned(d.vec2f(p.z - 0.14, p.y - 0.1), beat * 0.5 + 0.1);
  const arm = d.vec2f(
    blade(p.x - 0.12, a.x, d.f32(1.02), d.f32(0.36)),
    std.abs(a.y) - 0.045 * (1.2 - a.x),
  );
  const b = turned(a - d.vec2f(0.88, 0), std.sin(time * 5.2 - 0.95) * 0.55 - 0.1);
  const hand = d.vec2f(
    blade(p.x - 0.1 + b.x * 0.3, b.x, d.f32(1.18), d.f32(0.32)),
    std.abs(b.y) - 0.022,
  );
  const inner = std.length(std.max(arm, d.vec2f())) + std.min(std.max(arm.x, arm.y), 0);
  const outer = std.length(std.max(hand, d.vec2f())) + std.min(std.max(hand.x, hand.y), 0);
  return (std.min(inner, outer) - 0.012) * 0.7;
};
const goosey = (p: d.v3f) => {
  'use gpu';
  let gap = egg(p, d.vec3f(0.72, 0.27, 0.26));
  gap = opSmoothUnion(
    gap,
    sdCapsule(p, d.vec3f(0.5, 0.05, 0), d.vec3f(1.25, 0.26, 0), 0.085),
    0.14,
  );
  gap = opSmoothUnion(gap, egg(p - d.vec3f(1.36, 0.3, 0), d.vec3f(0.17, 0.12, 0.11)), 0.05);
  gap = opSmoothUnion(
    gap,
    sdRoundedBox3d(p - d.vec3f(-0.82, 0.03, 0), d.vec3f(0.2, 0.025, 0.14), 0.02),
    0.1,
  );
  return gap;
};
const beak = (p: d.v3f) => {
  'use gpu';
  return sdCapsule(p, d.vec3f(1.46, 0.28, 0), d.vec3f(1.66, 0.24, 0), 0.04);
};

export const goose: Look = {
  label: 'geese',
  item: ITEMS.geese,
  count: GEESE,
  bounds: d.vec3f(1.75, 1.7, 2.1),
  field: (p, time) => {
    'use gpu';
    return std.min(std.min(goosey(p), beak(p)), feathers(p, time));
  },
  skin: (p, time) => {
    'use gpu';
    const grey = d.vec3f(0.5, 0.46, 0.42);
    if (beak(p) < goosey(p)) {
      return matte(d.vec3f(0.95, 0.45, 0.06), d.f32(0.4));
    }
    if (feathers(p, time) < goosey(p)) {
      const tip = std.smoothstep(1.35, 1.6, std.abs(p.z)) + std.smoothstep(-0.12, -0.2, p.x) * 0.8;
      return matte(std.mix(grey, d.vec3f(0.13, 0.12, 0.12), std.saturate(tip)), d.f32(0.05));
    }
    let color = std.mix(
      d.vec3f(0.86, 0.84, 0.78),
      grey,
      std.smoothstep(-0.06, 0.08, p.y - p.x * 0.1),
    );
    if (p.x > 0.75) {
      // The two bars on the back of the head that the highest of all geese has
      const bar = std.min(std.abs(p.x - 1.4), std.abs(p.x - 1.27)) < 0.03 && p.y > 0.28;
      color = std.select(
        d.vec3f(0.9, 0.88, 0.82),
        INK,
        bar || std.length(d.vec2f(p.x - 1.42, p.y - 0.32)) < 0.028,
      );
      color = std.mix(color, INK * 2, std.smoothstep(1.12, 0.95, p.x) * std.step(0.16, p.y));
    }
    return matte(color, d.f32(0.1));
  },
};

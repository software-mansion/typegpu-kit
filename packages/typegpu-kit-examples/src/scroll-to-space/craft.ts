import { opSmoothUnion, sdBox3d, sdCapsule, sdRoundedBox3d } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import { ITEMS, Skin } from './props.ts';
import { CORAL, CREAM, INK, matte, type Look } from './shapes.ts';

// The aeroplane, its nose towards +x

const wing = (p: d.v3f, root: d.v3f, span: number, chord: number, sweep: number) => {
  'use gpu';
  const q = d.vec3f(
    p.x - root.x + std.abs(p.z) * sweep,
    p.y - root.y - std.abs(p.z) * 0.09,
    std.abs(p.z) - span / 2,
  );
  const narrow = chord * std.mix(1, 0.38, std.saturate(std.abs(p.z) / span));
  return sdRoundedBox3d(q, d.vec3f(narrow, 0.05, span / 2), 0.045) * 0.7;
};
const hull = (p: d.v3f) => {
  'use gpu';
  const back = std.smoothstep(-1.6, -4.1, p.x);
  const q = d.vec3f(p.x, p.y - back * 0.36, p.z);
  const thin = 1 - back * 0.72;
  return (std.length(q - d.vec3f(std.clamp(q.x, -3.7, 3.1), 0, 0)) - 0.62 * thin) * 0.85;
};
const fin = (p: d.v3f) => {
  'use gpu';
  const q = d.vec3f(p.x + 3.55 + (p.y - 0.4) * 0.62, p.y - 1.15, p.z);
  return sdRoundedBox3d(q, d.vec3f(0.52 - (p.y - 0.4) * 0.13, 0.85, 0.05), 0.05) * 0.75;
};
const engines = (p: d.v3f) => {
  'use gpu';
  const q = d.vec3f(p.x - 0.35, p.y + 0.42, std.abs(p.z) - 1.75);
  const out = std.length(q.yz);
  return std.max(std.abs(out - 0.25) - 0.06, std.abs(q.x) - 0.5) * 0.9;
};

export const plane: Look = {
  label: 'aeroplane',
  item: ITEMS.plane,
  bounds: d.vec3f(4.9, 2.3, 5),
  field: (p) => {
    'use gpu';
    const wings = std.min(
      wing(p, d.vec3f(0.55, -0.22, 0), 4.6, 0.85, 0.52),
      wing(p, d.vec3f(-3.5, 0.42, 0), 1.7, 0.5, 0.5),
    );
    return std.min(opSmoothUnion(hull(p), wings, 0.1), std.min(fin(p), engines(p)));
  },
  skin: (p) => {
    'use gpu';
    let color = d.vec3f(0.88, 0.87, 0.84);
    if (fin(p) < 0.02 && p.y > 0.6) {
      const arrow = std.abs(p.x + 4.15) * 0.9 + p.y - 1.55;
      return matte(
        std.mix(CORAL, CREAM, std.smoothstep(0.02, -0.02, std.abs(arrow) - 0.1)),
        d.f32(0.7),
      );
    }
    if (engines(p) < 0.02) {
      return matte(std.select(CORAL, d.vec3f(0.55, 0.56, 0.6), p.x > 0.74), d.f32(0.8));
    }
    if (hull(p) < 0.03) {
      const line = p.y + 0.22 - std.smoothstep(-1, -4, p.x) * 0.5;
      color = std.mix(color, CORAL, std.smoothstep(0.02, -0.02, std.abs(line) - 0.07));
      color = std.mix(color, d.vec3f(0.62, 0.64, 0.68), std.smoothstep(-0.28, -0.3, line));
      const window = d.vec2f((std.fract(p.x * 2.6) - 0.5) / 2.6, p.y - 0.13);
      const pane = std.smoothstep(
        0.015,
        -0.015,
        std.length(std.max(std.abs(window) - d.vec2f(0.03, 0.055), d.vec2f())) - 0.055,
      );
      color = std.mix(color, INK, pane * std.step(std.abs(p.x + 0.2), 2.7));
      const cockpit = std.step(3.05, p.x) * std.step(std.abs(p.y - 0.2 + (p.x - 3.2) * 0.12), 0.1);
      color = std.mix(color, INK, cockpit);
    }
    return matte(color, d.f32(0.75));
  },
};

// The station

const PANELS = [2.9, 4.55, 6.2] as const;
const truss = (p: d.v3f) => {
  'use gpu';
  return sdRoundedBox3d(p - d.vec3f(0, 0.35, 0), d.vec3f(6.8, 0.1, 0.1), 0.02);
};
const cells = (p: d.v3f) => {
  'use gpu';
  let gap = d.f32(50);
  for (const x of tgpu.unroll(PANELS)) {
    const q = d.vec3f(std.abs(p.x) - x, std.abs(p.y - 0.35) - 2.05, p.z);
    gap = std.min(gap, sdBox3d(q, d.vec3f(0.6, 1.72, 0.025)));
  }
  return gap;
};
const modules = (p: d.v3f) => {
  'use gpu';
  let gap = sdCapsule(p, d.vec3f(0, -0.4, -1.4), d.vec3f(0, -0.4, 2.2), 0.55);
  gap = std.min(gap, sdCapsule(p, d.vec3f(-1.5, -0.45, 0.9), d.vec3f(1.5, -0.45, 0.9), 0.46));
  gap = std.min(gap, sdCapsule(p, d.vec3f(0, -1.9, 0.2), d.vec3f(0, -0.4, 0.2), 0.42));
  return gap;
};
const radiators = (p: d.v3f) => {
  'use gpu';
  const q = d.vec3f(std.abs(p.x) - 1.35, p.y - 1.55, p.z + 0.25);
  return sdBox3d(q, d.vec3f(0.42, 1, 0.03));
};

export const station: Look = {
  label: 'station',
  item: ITEMS.station,
  bounds: d.vec3f(7, 4.2, 2.9),
  field: (p) => {
    'use gpu';
    return std.min(std.min(truss(p), cells(p)), std.min(modules(p), radiators(p)));
  },
  skin: (p) => {
    'use gpu';
    const least = std.min(std.min(truss(p), cells(p)), std.min(modules(p), radiators(p)));
    if (cells(p) <= least) {
      const grid = std.min(
        std.abs(std.fract(p.x * 3.3) - 0.5),
        std.abs(std.fract(p.y * 3.3) - 0.5),
      );
      const line = std.smoothstep(
        0.5,
        0.42,
        std.max(std.abs(std.fract(p.x * 3.3) - 0.5), std.abs(std.fract(p.y * 3.3) - 0.5)),
      );
      return matte(
        std.mix(d.vec3f(0.75, 0.42, 0.12), d.vec3f(0.42, 0.19, 0.05), line * (0.8 + grid * 0.3)),
        d.f32(0.85),
      );
    }
    if (modules(p) <= least) {
      const band = std.step(0.86, std.fract(p.z * 1.1 + std.abs(p.x) * 0.9));
      const port = std.length(d.vec2f(std.abs(p.x) - 0.75, p.y + 0.36)) < 0.13 && p.z > 1;
      if (port) {
        return Skin({ color: INK, gloss: 1, glow: d.vec3f(1.5, 0.9, 0.35) * 0.8, alpha: 1 });
      }
      return matte(std.mix(d.vec3f(0.84, 0.83, 0.8), d.vec3f(0.42, 0.42, 0.44), band), d.f32(0.45));
    }
    if (radiators(p) <= least) {
      return matte(d.vec3f(0.92) * (0.8 + 0.2 * std.step(0.12, std.fract(p.y * 3))), d.f32(0.3));
    }
    return matte(
      d.vec3f(0.55, 0.55, 0.57) * (0.6 + 0.4 * std.step(0.3, std.fract(p.x * 2.5))),
      d.f32(0.3),
    );
  },
};

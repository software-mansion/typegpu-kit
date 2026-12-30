// The bar round the glass: bottles out of focus, a stone counter, two soft lamps and the torch

import { randf } from '@typegpu/noise';
import { sdCappedCylinder } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { LENS, REACH, type Noise, type World } from './glass.ts';

/** Depth of the shelves behind the counter. */
const BACK = -8;
/** Radiance of the torch's lens, in units of a bright sky. */
export const LAMP = 20;

/** Lights on the back bar out of focus: x and y, radius and warmth. */
const BOKEH = tgpu.const(d.arrayOf(d.vec4f, 13), [
  d.vec4f(-8.2, 4.95, 0.34, 0.9),
  d.vec4f(-6.3, 1.9, 0.27, 0.4),
  d.vec4f(-4.7, 5.1, 0.3, 1),
  d.vec4f(-3.9, 3.4, 0.24, 0.8),
  d.vec4f(-2.6, 5.0, 0.32, 0.6),
  d.vec4f(-1.5, 3.1, 0.22, 1),
  d.vec4f(-0.2, 4.5, 0.3, 0.75),
  d.vec4f(1.3, 3.5, 0.26, 0.35),
  d.vec4f(2.5, 4.8, 0.31, 0.95),
  d.vec4f(3.8, 2.8, 0.25, 0.7),
  d.vec4f(4.9, 4.3, 0.33, 1),
  d.vec4f(6.2, 3.3, 0.26, 0.5),
  d.vec4f(7.6, 4.7, 0.3, 0.85),
]);

/** A turned part along y: radius, half-height and the rounding of its edges. */
const turned = (p: d.v3f, radius: number, half: number, rounding: number) => {
  'use gpu';
  return sdCappedCylinder(p, radius - rounding, half - rounding) - rounding;
};

/** The shelves at a point on their plane, with `sharp` of the lights on them. */
const shelves = (at: d.v2f, sharp: number) => {
  'use gpu';
  // A strip light under the shelf, glowing down the wall
  const glow = std.exp(-((at.y - 3.9) ** 2) * 0.32) * std.exp(-at.x * at.x * 0.02);
  let light = d.vec3f(0.005, 0.0058, 0.0085) + d.vec3f(0.062, 0.027, 0.0095) * glow;

  // Bottles before it, each a soft dark column with colour in its glass
  const row = at.x / 1.25 + std.sin(at.x * 0.9) * 0.22;
  randf.seed(std.floor(row));
  const seed = d.vec2f(randf.sample(), randf.sample());
  const middle = (std.fract(row) - 0.5) / (0.7 + seed.y * 0.5);
  const tall = 3 + seed.x * 1.3;
  const neck = std.smoothstep(tall - 0.7, tall + 0.1, at.y) * 0.24;
  const body =
    std.smoothstep(0.46 - neck, 0.14 - neck * 0.5, std.abs(middle)) *
    std.smoothstep(tall + 0.9, tall + 0.2, at.y);
  const amber = d.vec3f(0.07, 0.024, 0.004);
  const green = d.vec3f(0.008, 0.022, 0.013);
  const tint = std.select(amber, green, seed.y > 0.62);
  const lit = std.exp(-((middle - 0.1) ** 2) * 26) * std.smoothstep(1.4, 3.4, at.y);
  light = std.mix(
    light,
    tint * (0.1 + lit * (0.3 + seed.x * 0.6)),
    body * 0.9 * std.saturate(sharp * 4),
  );

  for (const spot of tgpu.unroll(std.range(13))) {
    const each = BOKEH.$[spot];
    const away = std.length(at - each.xy) / each.z;
    // A lens draws a disc a little brighter at its edge
    const disc = std.smoothstep(1.08, 0.94, away) * (0.5 + 0.5 * away * away);
    const warm = std.mix(d.vec3f(0.35, 0.5, 0.75), d.vec3f(1, 0.55, 0.2), each.w);
    light += warm * (disc * 0.13 * each.w * each.w * sharp);
  }
  return light;
};

/** Light from the room along a ray that meets neither the glass nor the counter. */
const room = (from: d.v3f, dir: d.v3f, sharp: number) => {
  'use gpu';
  if (dir.z > -0.02) {
    return d.vec3f(0.004, 0.0045, 0.006);
  }
  const at = from + dir * ((BACK - from.z) / dir.z);
  return shelves(at.xy, sharp);
};

export function createBar(world: TgpuUniform<typeof World>, noise: Noise) {
  /** Two tall soft lamps beside the camera, which only polished things show. */
  const lamps = (dir: d.v3f) => {
    'use gpu';
    const turn = std.atan2(dir.x, dir.z);
    const height = std.smoothstep(-0.2, 0.12, dir.y) * std.smoothstep(0.9, 0.4, dir.y);
    const left = std.smoothstep(0.2, 0.13, std.abs(turn + 1.25));
    const right = std.smoothstep(0.08, 0.04, std.abs(turn - 1.62));
    // Up close they would lie across the sky
    const apart = 0.3 + 0.7 * std.smoothstep(4.5, 7.5, world.$.eye.z);
    return (
      (d.vec3f(0.62, 0.76, 1) * (left * height * 0.9) +
        d.vec3f(1, 0.78, 0.5) * (right * height * 0.8)) *
      apart
    );
  };

  /** The torch in its own coordinates: z out of its lens, towards the glass. */
  const aimed = (p: d.v3f) => {
    'use gpu';
    const torch = world.$.torch;
    const axis = std.normalize(torch.xz * -1);
    const local = p - torch;
    return d.vec3f(
      local.x * axis.y - local.z * axis.x,
      local.y,
      local.x * axis.x + local.z * axis.y,
    );
  };

  const torchBody = (p: d.v3f) => {
    'use gpu';
    const q = aimed(p);
    const lying = d.vec3f(q.x, q.z, q.y);
    const head = turned(lying + d.vec3f(0, 0.13, 0), LENS + 0.035, 0.13, 0.025);
    const neck = turned(lying + d.vec3f(0, 0.34, 0), 0.16, 0.12, 0.05);
    const barrel = turned(lying + d.vec3f(0, 0.85, 0), 0.125, 0.45, 0.02);
    // The stand: a rod down to a weighted foot
    const rod = std.max(
      std.length(q.xz + d.vec2f(0, 0.72)) - 0.036,
      std.max(q.y, -(world.$.torch.y + q.y)),
    );
    const foot = sdCappedCylinder(d.vec3f(q.x, p.y - 0.03, q.z + 0.72), 0.34, 0.03);
    return std.min(std.min(head, neck), std.min(barrel, std.min(rod, foot)));
  };

  /** Whether a ray passes close enough to the torch to be worth marching. */
  const nearTorch = (from: d.v3f, dir: d.v3f) => {
    'use gpu';
    const torch = world.$.torch;
    const outward = std.normalize(torch.xz);
    const middle = d.vec3f(torch.x + outward.x * 0.6, 0, torch.z + outward.y * 0.6);
    const across = std.max(std.length(dir.xz), 1e-4);
    const along = std.dot(middle.xz - from.xz, dir.xz) / (across * across);
    const closest = from + dir * along;
    return (
      along > 0 &&
      std.length(closest.xz - middle.xz) < 0.95 &&
      closest.y < torch.y + 0.7 &&
      closest.y > -0.5
    );
  };

  /** Light off the torch along a ray, with the distance to it, or -1 when the ray misses. */
  const torchAlong = (from: d.v3f, dir: d.v3f) => {
    'use gpu';
    if (!nearTorch(from, dir)) {
      return d.vec4f(0, 0, 0, -1);
    }
    let far = std.max(std.length(world.$.torch.xz - from.xz) - 1.7, 0);
    for (let i = 0; i < 44; i++) {
      const p = from + dir * far;
      const gap = torchBody(p);
      if (gap < 0.004) {
        const e = 0.004;
        const n = std.normalize(
          d.vec3f(
            torchBody(p + d.vec3f(e, 0, 0)) - gap,
            torchBody(p + d.vec3f(0, e, 0)) - gap,
            torchBody(p + d.vec3f(0, 0, e)) - gap,
          ),
        );
        const q = aimed(p);
        const across = std.length(q.xy);
        if (q.z > -0.03 && across < LENS) {
          const rim = std.smoothstep(LENS, LENS * 0.8, across);
          return d.vec4f(d.vec3f(1, 0.95, 0.88) * (LAMP * (0.15 + 0.85 * rim)), far);
        }
        const mirrored = std.reflect(dir, n);
        const brass = d.vec3f(0.95, 0.62, 0.26);
        const edge = std.pow(1 - std.saturate(-std.dot(n, dir)), 4);
        const sky = lamps(mirrored) * 1.6 + room(p, mirrored, d.f32(1)) * 1.5;
        const soft = 0.05 + 0.09 * std.saturate(n.y) + 0.05 * std.saturate(n.z);
        // The lens lights the lip round it
        const lip = std.smoothstep(-0.16, 0.02, q.z) * std.smoothstep(LENS + 0.09, LENS, across);
        return d.vec4f(brass * (sky * (0.7 + edge) + soft) + brass * (lip * 1.4), far);
      }
      far += gap * 0.9;
      if (far > 16) {
        break;
      }
    }
    return d.vec4f(0, 0, 0, -1);
  };

  /** The counter's black stone and its pale veins. */
  const stone = (at: d.v2f) => {
    'use gpu';
    const warp = noise.at(d.vec3f(at.x * 0.1, 0.2, at.y * 0.1)).xy - 0.5;
    const vein = noise.at(d.vec3f(at.x * 0.13 + warp.x * 0.5, 0.7, at.y * 0.21 + warp.y * 0.5)).x;
    const line = std.pow(1 - std.saturate(std.abs(vein - 0.5) * 16), 3);
    const fine = noise.at(d.vec3f(at.x * 0.9, 0.4, at.y * 0.9)).w;
    return (
      d.vec3f(0.028, 0.029, 0.034) * (0.75 + fine * 0.5) + d.vec3f(0.1, 0.092, 0.08) * (line * fine)
    );
  };

  /** Whether the glass stands between a point on the counter and the torch, softly. */
  const pastGlass = (p: d.v3f) => {
    'use gpu';
    const to = world.$.torch.xz - p.xz;
    const along = std.saturate(std.dot(p.xz * -1, to) / std.max(std.dot(to, to), 1e-4));
    const closest = std.length(p.xz + to * along);
    return std.smoothstep(0.94, 1.05, closest);
  };

  return { room, lamps, torchAlong, nearTorch, stone, pastGlass, reach: REACH };
}
export type Bar = ReturnType<typeof createBar>;

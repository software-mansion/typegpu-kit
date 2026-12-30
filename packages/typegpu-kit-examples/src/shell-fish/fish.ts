// Draws every fish into its tile: one distance field shaped by the species' numbers, bent by the
// stroke of the tail and marched straight ahead

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import type { CardGpu as Card, Cards } from './cards.ts';
import { SAMPLES } from './glyphs.ts';
import { Species, SPECIES, speciesTable } from './species.ts';
import type { Stage } from './stage.ts';

const STEPS = 30;
/** Where the light comes from, in the tank: above, in front and a little to the right. */
export const LIGHT = std.normalize(d.vec3f(0.3, 0.85, -0.5));

/** Light on a surface facing `normal`: the sun above, the water's own from all round, a bright rim. */
export const lightOn = (normal: d.v3f, caustic: number) => {
  'use gpu';
  const wrapped = std.saturate(std.dot(normal, LIGHT) * 0.62 + 0.38);
  const up = std.saturate(normal.y * 0.8 + 0.2);
  const rim = std.pow(1 - std.saturate(-normal.z), 3) * std.saturate(normal.y + 0.5);
  return 0.2 + wrapped * wrapped * 0.95 + up * caustic * 0.8 + rim * 0.35;
};

/** Turns a point of the tank, measured from a creature, into the creature's own axes. */
export const inward = (point: d.v3f, yaw: number) => {
  'use gpu';
  const c = std.cos(yaw);
  const s = std.sin(yaw);
  return d.vec3f(point.x * c + point.z * s, point.y, point.z * c - point.x * s);
};
export const outward = (point: d.v3f, yaw: number) => {
  'use gpu';
  return inward(point, -yaw);
};

/** How far the stroke of the tail swings the spine aside at `x`. */
const swung = (x: number, card: Card) => {
  'use gpu';
  const back = std.saturate((1 - x) * 0.5);
  return std.sin(card.phase - back * 3.6) * back * (0.25 + back) * card.swing;
};

export function createFish(
  root: TgpuRoot,
  { cards, stage, format }: { cards: Cards; stage: Stage; format: GPUTextureFormat },
) {
  const species = root.createReadonly(d.arrayOf(Species, SPECIES.length), speciesTable());
  type Kind = d.InferGPU<typeof Species>;

  /** Half the body's height at `x`, over its greatest. */
  const profile = (x: number, kind: Kind) => {
    'use gpu';
    const s = std.clamp((1 - x) / (1 - kind.end), 0.0005, 0.9995);
    const middle = kind.nose / (kind.nose + 0.85);
    const top = std.pow(middle, kind.nose) * std.pow(1 - middle, 0.85);
    return (std.pow(s, kind.nose) * std.pow(1 - s, 0.85)) / top;
  };

  /** Distances to the body and to the fins, for a point in the fish's axes. */
  const field = (at: d.v3f, card: Card, kind: Kind) => {
    'use gpu';
    const p = d.vec3f(at.x, at.y, at.z - swung(at.x, card));

    const blown = card.puff * std.saturate(profile(p.x, kind) * 1.4);
    const swell = 1 + card.puff * 0.95;
    const s = std.saturate((1 - p.x) / (1 - kind.end));
    const round = profile(p.x, kind);
    let half = kind.tall * round * swell + kind.stalk * std.smoothstep(0.35, 1, s);
    const flat = (kind.wide / kind.tall) * (1 + card.puff * 0.1);
    if (card.puff > 0.02) {
      const turn = std.atan2(p.z / flat, p.y);
      const spike = std.abs(std.sin(turn * 6 + 0.4) * std.sin(p.x * 13));
      half += spike * spike * spike * 0.17 * blown;
    }
    const across = std.length(d.vec2f(p.y, p.z / flat));
    let body = (across - half) * std.min(flat, 1) * 0.8;
    body = std.max(body, std.max(p.x - 1, kind.end - p.x) * 0.9);

    // Tail
    const u = std.saturate((kind.end + 0.08 - p.x) / (kind.end + 1.08));
    const spread = std.mix(kind.stalk, kind.tail, std.pow(u, 0.75));
    const notch = -1 + kind.fork * (1 - std.saturate(std.abs(p.y) / kind.tail)) * (1 + kind.end);
    let fins = std.max(std.abs(p.y) - spread, std.max(notch - p.x, p.x - kind.end - 0.08));

    // Back and belly fins, which rise from the body's own line
    const v = (kind.dorsal.x - p.x) / (kind.dorsal.x - kind.dorsal.y);
    const lean = kind.dorsal.w * std.max(std.abs(p.y) - half, 0) * 1.4;
    const w = v - lean;
    const rise = std.smoothstep(0, 0.28, w) * (1 - std.saturate(w) * 0.72);
    const inside = std.max(-w, w - 1) * (kind.dorsal.x - kind.dorsal.y);
    fins = std.min(fins, std.max(p.y - half - kind.dorsal.z * rise, std.max(inside, -p.y)));
    fins = std.min(fins, std.max(-p.y - half - kind.anal * rise, std.max(inside + 0.05, p.y)));
    fins = std.max(fins, std.abs(p.z) - 0.034) * 0.6;

    // A side fin that sculls
    const flap = 0.5 + std.sin(card.phase * 0.7) * 0.25;
    const beside = d.vec3f(p.x - 0.34, p.y + kind.tall * 0.25, std.abs(p.z) - half * flat * 0.92);
    const along = -beside.x * 0.82 - beside.y * 0.4 + beside.z * flap * 0.4;
    const off = d.vec3f(
      along - 0.13,
      beside.y * 0.9 - beside.x * 0.4,
      beside.z - std.max(along, 0) * flap,
    );
    const paddle = (std.length(off / d.vec3f(0.16, 0.06 + kind.tall * 0.1, 0.022)) - 1) * 0.02;
    fins = std.min(fins, paddle);
    return d.vec2f(body, fins);
  };

  const nearest = (at: d.v3f, card: Card, kind: Kind) => {
    'use gpu';
    const both = field(at, card, kind);
    return std.min(both.x, both.y);
  };

  const paint = (p: d.v3f, card: Card, kind: Kind, fin: boolean) => {
    'use gpu';
    const half = kind.tall * profile(p.x, kind) * (1 + card.puff * 0.95) + kind.stalk;
    const v = p.y / half;
    const pattern = d.i32(kind.eye.w + 0.5);
    let color = std.mix(kind.belly, kind.side, std.smoothstep(-0.55, 0.05, v));
    color = std.mix(color, kind.back, std.smoothstep(0.18, 0.62, v));

    if (pattern === 0) {
      // Yellow finlets towards the tail
      if (fin) {
        color = std.mix(kind.accent, kind.back, std.smoothstep(0.2, 0.42, p.x + 0.3));
        if (p.x < kind.end) color = kind.back * 0.8 + kind.accent * 0.25;
      }
    } else if (pattern === 1) {
      const near = std.min(std.abs(p.x - 0.42), std.min(std.abs(p.x + 0.12), std.abs(p.x + 0.52)));
      color = std.mix(kind.accent, color, std.smoothstep(0.075, 0.1, near));
      color *= 1 - 0.9 * std.smoothstep(0.03, 0, std.abs(near - 0.115));
      if (fin) color *= 0.85;
    } else if (pattern === 2) {
      const blot = perlin2d.sample(d.vec2f(p.x * 1.9 + card.seed * 7, p.y * 2.4 + 3));
      color = std.mix(color, kind.accent, std.smoothstep(0, 0.08, blot + v * 0.12));
      if (fin) color = std.mix(color, kind.accent, 0.35);
    } else if (pattern === 3) {
      const near = std.min(std.abs(p.x - 0.62), std.min(std.abs(p.x - 0.12), std.abs(p.x + 0.4)));
      color = std.mix(kind.accent, color, std.smoothstep(0.055, 0.085, near));
    } else if (pattern === 4) {
      const cell = std.abs(std.sin(p.x * 12 + p.y * 5) * std.sin(p.y * 13 - p.x * 4));
      const spot = std.smoothstep(0.5, 0.62, cell) * std.smoothstep(-0.25, 0.1, v);
      color = std.mix(color, kind.accent, spot);
    } else {
      const dots = std.smoothstep(0.2, -0.2, std.sin(p.x * 22)) * std.step(std.abs(v - 0.32), 0.13);
      color = std.mix(color, kind.accent, dots);
    }

    // Scales, uneven enough that neighbouring cells differ
    color *= 1 + perlin2d.sample(d.vec2f(p.x * 11 + card.seed, p.y * 13)) * 0.55;

    if (fin) {
      // Rays
      return color * (0.68 + 0.32 * std.sin((p.x * 0.7 + std.abs(p.y)) * 55));
    }
    // Gill, mouth and eye
    const cheek = d.vec2f(p.x - kind.eye.x + 0.05, p.y);
    const gill = std.abs(std.length(cheek) - half * 0.95);
    if (p.x < kind.eye.x - half * 0.5) color *= 1 - 0.55 * std.smoothstep(0.035, 0.01, gill);
    const lip = std.abs(p.y + half * 0.22 + (1 - p.x) * 0.25);
    color *= 1 - 0.85 * std.smoothstep(0.03, 0.008, lip) * std.smoothstep(0.86, 0.9, p.x);
    const eye = std.length(p.xy - d.vec2f(kind.eye.x, kind.eye.y * kind.tall * (1 + card.puff)));
    color = std.mix(color, d.vec3f(0.95), std.smoothstep(0.012, 0, eye - kind.eye.z * 1.35));
    return color * (1 - std.smoothstep(0.012, 0, eye - kind.eye.z * 0.72));
  };

  const fragment = tgpu.fragmentFn({
    in: { at: d.vec2f, card: d.interpolate('flat', d.u32) },
    out: d.vec4f,
  })((input) => {
    'use gpu';
    const card = cards.all.$[input.card];
    const kind = species.$[card.kind];
    const cell = d.vec2f(std.length(card.right), std.length(card.up));
    const flat = (input.at * cell) / card.size;
    // Through a sphere round the fish, or past it
    const reach = 1.12 - std.dot(flat, flat) * 0.8;
    if (reach < 0) return d.vec4f();
    let t = -std.sqrt(reach);
    const far = -t;
    // A ray that only just misses is shaded where it came nearest, for a smooth outline
    const texel = cell.x / SAMPLES.across / card.size;
    let miss = d.f32(1e3);
    let nearestAt = t;
    for (let i = d.u32(0); i < STEPS; i++) {
      const p = inward(d.vec3f(flat, t), card.yaw);
      const distance = nearest(p, card, kind);
      if (distance < miss) {
        miss = distance;
        nearestAt = t;
      }
      if (distance < 0.004) break;
      t += distance;
      if (t > far) break;
    }
    const covered = std.saturate(1.2 - miss / texel);
    if (covered <= 0) return d.vec4f();
    t = nearestAt;

    const p = inward(d.vec3f(flat, t), card.yaw);
    const e = d.vec2f(1, -1) * 0.012;
    const slope =
      e.xyy * nearest(p + e.xyy, card, kind) +
      e.yyx * nearest(p + e.yyx, card, kind) +
      e.yxy * nearest(p + e.yxy, card, kind) +
      e.xxx * nearest(p + e.xxx, card, kind);
    const normal = outward(std.normalize(slope + d.vec3f(0, 1e-6, 0)), card.yaw);
    const parts = field(p, card, kind);
    const straight = d.vec3f(p.x, p.y, p.z - swung(p.x, card));
    let color = paint(straight, card, kind, parts.y < parts.x);

    // The open mouth is a wedge cut out of the head, red along its edge
    const jaw = straight.x - 0.6;
    const wedge = std.abs(straight.y + kind.tall * 0.2) - jaw * card.gape * 0.62;
    const open = std.step(0.05, card.gape) * std.step(0, jaw);
    color = std.mix(color, d.vec3f(0.9, 0.12, 0.14), open * std.smoothstep(0.06, 0.03, wedge));
    const bitten = open * std.smoothstep(0.01, -0.01, wedge);

    const world = card.origin + d.vec3f(flat * card.size, 0);
    const light = lightOn(normal, stage.caustics(world.xz * 2.2 + world.y));
    return d.vec4f(color * light, 1) * covered * (1 - bitten);
  });

  const pipeline = root.createRenderPipeline({
    vertex: cards.tileVertex,
    fragment,
    primitive: { topology: 'triangle-strip' },
    targets: { format },
  });
  const [first, count] = cards.span('fish');
  return {
    draw(pass: TgpuRenderCommands) {
      pass.setPipeline(pipeline);
      pass.draw(4, count, 0, first);
    },
  };
}

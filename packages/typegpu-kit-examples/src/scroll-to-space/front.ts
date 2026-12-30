import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { House, STOREY, WIDE } from './houses.ts';

/** 1 inside a shape and 0 outside, over an edge `soft` metres wide. */
export const edge = (distance: number, soft: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / soft);
};
const slab = (p: d.v2f, half: d.v2f) => {
  'use gpu';
  const q = std.abs(p) - half;
  return std.max(q.x, q.y);
};

/** `glow` is where lamps burn at night, and `shine` where the sky is mirrored. */
const Skin = d.struct({ color: d.vec3f, glow: d.f32, shine: d.f32 });

/** Paint, windows and doors of a front, `p` metres from its lower left corner. */
export const front = (house: d.InferGPU<typeof House>, p: d.v2f, soft: number, sun: d.v3f) => {
  'use gpu';
  // Reveals are as deep as this, so the sun draws their shade on the glass
  const shift = (sun.xy / std.max(sun.z, 0.25)) * 0.16;
  let color = d.vec3f(house.paint);
  const cream = d.vec3f(0.86, 0.82, 0.74);
  const base = edge(p.y - 0.55, soft);
  color = std.mix(color, color * 0.45, base);
  let glow = d.f32(0);
  let shine = d.f32(0);

  const across = 2 + std.step(0.45, house.seed);
  const pitch = WIDE / across;
  const column = std.floor(p.x / pitch);
  const storey = std.floor((p.y - 0.5) / STOREY);
  // Under a gable a window needs its corners below the roof
  const lintel = 0.5 + (storey + 0.53) * STOREY + 1.1;
  const room =
    (WIDE / 2) * (1 - std.max(lintel - house.walls, 0) / house.rise) -
    std.abs((column + 0.5) * pitch - WIDE / 2);
  const roofed = std.select(
    std.step(lintel, house.walls),
    std.step(0.95, room),
    house.gabled > 0.5,
  );
  const upstairs = std.step(0.5, storey) * roofed;
  const q = d.vec2f(p.x - (column + 0.5) * pitch, p.y - 0.5 - (storey + 0.53) * STOREY);
  const half = d.vec2f(0.62 + 0.12 * (3 - across), 0.95);
  const frame = edge(slab(q, half + 0.14), soft) * upstairs;
  const glass = edge(slab(q, half), soft) * upstairs;
  const sill =
    edge(slab(q + d.vec2f(0, half.y + 0.16), d.vec2f(half.x + 0.26, 0.09)), soft) * upstairs;
  const bars = std.max(edge(std.abs(q.x) - 0.045, soft), edge(std.abs(q.y - 0.2) - 0.045, soft));
  const shutters = std.step(0.62, std.fract(house.seed * 9)) * upstairs;
  const leaf = edge(
    slab(d.vec2f(std.abs(q.x) - half.x - 0.42, q.y), d.vec2f(0.27, half.y + 0.05)),
    soft,
  );
  color = std.mix(
    color,
    std.mix(d.vec3f(0.12, 0.24, 0.24), d.vec3f(0.5, 0.16, 0.12), std.fract(house.seed * 5)),
    leaf * shutters,
  );
  color = std.mix(color, cream, std.max(frame, sill));
  // Shade under each sill and lintel
  const under =
    edge(slab(q + d.vec2f(0, half.y + 0.4), d.vec2f(half.x + 0.26, 0.15)), 0.12) * upstairs;
  color *= 1 - 0.3 * under * (1 - sill);
  const shaded = 1 - edge(slab(q + shift, half), std.max(soft, 0.04));
  const pane = glass * (1 - bars);
  randf.seed2(d.vec2f(column + house.seed * 91, storey + house.walls));
  randf.sample();
  const home = std.step(0.4, randf.sample());
  const curtain = std.step(half.x * 0.55, std.abs(q.x)) * std.step(0.35, randf.sample());
  const inside = std.mix(d.vec3f(0.035, 0.05, 0.065), cream * 0.55, curtain);
  color = std.mix(color, inside * (1 - 0.6 * shaded), pane);
  color *= 1 - 0.35 * glass * bars * shaded;
  glow += pane * home * (0.6 + 0.4 * curtain);
  shine += pane * (1 - curtain);

  // The ground floor: a door, and a shop window under a striped awning
  const down = std.step(p.y, STOREY + 0.55);
  const side = std.step(0.5, std.fract(house.seed * 3));
  const mirrored = std.mix(p.x, WIDE - p.x, side);
  const door = d.vec2f(mirrored - 1.25, p.y - 1.35);
  const doorframe = edge(slab(door, d.vec2f(0.75, 1.45)), soft) * down;
  const doorway = edge(slab(door, d.vec2f(0.6, 1.32)), soft) * down;
  color = std.mix(color, cream, doorframe);
  color = std.mix(
    color,
    std.mix(d.vec3f(0.08, 0.2, 0.18), d.vec3f(0.45, 0.08, 0.06), std.fract(house.seed * 11)),
    doorway,
  );
  const lantern = edge(slab(door - d.vec2f(0, 0.95), d.vec2f(0.42, 0.22)), soft) * down;
  color = std.mix(color, d.vec3f(0.05, 0.07, 0.08), lantern);
  glow += lantern;
  const window = d.vec2f(mirrored - 4.45, p.y - 1.62);
  const shopframe = edge(slab(window, d.vec2f(1.95, 1.05)), soft) * down;
  const shop = edge(slab(window, d.vec2f(1.8, 0.9)), soft) * down;
  const mullion = edge(std.abs(std.abs(window.x) - 0.6) - 0.05, soft);
  color = std.mix(color, cream, shopframe);
  color = std.mix(color, d.vec3f(0.05, 0.06, 0.07), shop * (1 - mullion));
  glow += shop * (1 - mullion) * 1.2;
  shine += shop * (1 - mullion);
  const awning = edge(slab(window - d.vec2f(0, 1.12), d.vec2f(2.15, 0.34)), soft) * down;
  const stripe = std.step(0.5, std.fract(mirrored * 1.6));
  color = std.mix(color, std.mix(cream, house.paint.zxy * 0.8 + 0.05, stripe), awning);
  glow *= 1 - awning;
  shine *= 1 - awning;
  const awned = edge(slab(window - d.vec2f(-shift.x, 0.45), d.vec2f(2.1, 0.36)), 0.2) * down;
  color *= 1 - 0.45 * awned * (1 - awning);

  // Cornices between the shops and the homes and under the roof
  const shelf = edge(std.abs(p.y - STOREY - 0.62) - 0.13, soft);
  const eave = edge(std.abs(p.y - house.walls + 0.16) - 0.18, soft) * (1 - house.gabled);
  color = std.mix(color, cream, std.max(shelf, eave));
  color *=
    1 -
    0.35 *
      std.smoothstep(0.7, 0.2, std.abs(p.y - house.walls + 0.75)) *
      (1 - eave) *
      (1 - house.gabled);
  // A party wall between neighbours
  const gap = std.min(p.x, WIDE - p.x);
  color *= 1 - 0.4 * edge(gap - 0.06, std.max(soft, 0.06));
  return Skin({ color, glow, shine });
};

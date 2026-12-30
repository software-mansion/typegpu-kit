import { d, std } from 'typegpu';

/** A fan of feathers in a plane, folded or spread. */
export const Fan = d.struct({
  /** Where the feathers meet, and how far the outermost lies from the middle, in radians. */
  base: d.vec3f,
  spread: d.f32,
  right: d.vec3f,
  length: d.f32,
  up: d.vec3f,
  /** Half the width of a feather at its widest. */
  width: d.f32,
  normal: d.vec3f,
  count: d.f32,
});

/** What a ray meets in a fan: how much of it is feather, and the colour that it lets through. */
export const Plume = d.struct({ cover: d.f32, t: d.f32, tint: d.vec3f, bend: d.f32 });

const PALE = d.vec3f(1, 0.74, 0.55);
const CORAL = d.vec3f(1, 0.27, 0.13);
const GOLDEN = d.vec3f(1, 0.72, 0.16);
const PETROL = d.vec3f(0.015, 0.2, 0.26);
const NIGHT = d.vec3f(0.05, 0.015, 0.09);

/** Where a ray crosses a fan, with edges smoothed over `soft`, the width of a pixel a metre away. */
export const plumeAt = (
  fan: d.InferGPU<typeof Fan>,
  from: d.v3f,
  direction: d.v3f,
  soft: number,
  least: number,
) => {
  'use gpu';
  const none = Plume({ cover: 0, t: d.f32(-1), tint: d.vec3f(1), bend: 0 });
  const facing = std.dot(direction, fan.normal);
  const t = std.dot(fan.base - from, fan.normal) / (facing + std.select(-1e-4, 1e-4, facing >= 0));
  if (t < 1e-3) {
    return none;
  }
  const local = from + direction * t - fan.base;
  const p = d.vec2f(std.dot(local, fan.right), std.dot(local, fan.up));
  const r = std.length(p);
  if (r > fan.length * 1.04) {
    return none;
  }
  const edge = std.max(soft * t, least);
  const angle = std.atan2(p.x, p.y);
  const step = (2 * fan.spread) / (fan.count - 1);
  const middle = (fan.count - 1) / 2;
  const nearest = std.round(angle / step + middle);
  let cover = d.f32(0);
  let tint = d.vec3f();
  let bend = d.f32(0);
  // The next feather to the right lies over its neighbour
  for (let i = 2; i >= -2; i--) {
    const k = nearest + d.f32(i);
    if (k < 0 || k > fan.count - 1) {
      continue;
    }
    const off = (k - middle) / middle;
    const away = angle - (k - middle) * step;
    if (std.abs(away) > 1.5) {
      continue;
    }
    const length = fan.length * (1 - 0.13 * off * off - 0.05 * std.abs(std.sin(k * 2.4)));
    const u = (r * std.cos(away)) / length;
    const v = r * std.sin(away);
    const side = std.abs(v);
    // A narrow stem that widens into a round tip
    const wide = fan.width * (0.24 + 0.76 * std.smoothstep(0.12, 0.78, u));
    const over = std.max(u - 0.84, 0) * length;
    const tip = std.max(0.16 * length, 1e-3);
    const round = (std.length(d.vec2f(over / tip, v / wide)) - 1) * std.min(wide, tip);
    // Barbs run out and up from the shaft, and part here and there
    const barb = (u * length - side * 0.85) * 330;
    const fine = std.saturate(1.5 - edge * 260);
    const split = std.smoothstep(0.93, 1, std.sin(barb * 0.021 * 6.28 + k * 5.1)) * side * 0.5;
    const fringe = std.sin(barb) * 0.0022 * fine + split;
    const shaft = std.smoothstep(0.0042 + edge, 0.003, side) * std.step(u, 0.88);
    const one =
      std.saturate(0.5 - (round + fringe) / edge) * std.smoothstep(0, 0.02, u) * std.step(0, u);
    if (one <= 0) {
      continue;
    }
    let color = std.mix(PALE, CORAL, std.smoothstep(0.22, 0.86, u));
    color *=
      1 - (0.22 * (0.5 + 0.5 * std.sin(barb)) * fine + 0.1 * (0.5 + 0.5 * std.sin(barb * 0.13)));
    const eye = std.length(d.vec2f((u - 0.82) * length * 0.82, v)) / fan.width;
    const blur = edge / fan.width + 0.03;
    color = std.mix(color, GOLDEN, std.smoothstep(0.62 + blur, 0.62 - blur, eye));
    color = std.mix(color, PETROL, std.smoothstep(0.43 + blur, 0.43 - blur, eye));
    color = std.mix(color, NIGHT, std.smoothstep(0.2 + blur, 0.2 - blur, eye));
    color = std.mix(color, d.vec3f(0.5, 0.14, 0.08), shaft * 0.8);
    // Two feathers let less through than one
    const under = std.mix(d.vec3f(1), tint, 0.32 * cover);
    // and the one on top shades the edge of the one below
    tint = std.mix(tint * (1 - 0.35 * std.smoothstep(0.03, 0, round)), color * under, one);
    bend = std.mix(bend, v / wide, one);
    cover = cover + one * (1 - cover);
  }
  return Plume({ cover, t, tint, bend });
};

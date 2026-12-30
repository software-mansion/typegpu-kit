import { perlin2d, randf } from '@typegpu/noise';
import { d, std } from 'typegpu';

const SALT = d.vec3f(0.84, 0.75, 0.7);

const Ground = d.struct({ albedo: d.vec3f, wet: d.f32, normal: d.vec3f });

/** The crust of a salt flat, in plates with raised edges, under water here and there. */
export const crust = (p: d.v2f, soft: number) => {
  'use gpu';
  const blur = soft * 1.2;
  let seam = d.f32(1);
  // Far plates are thinner than a pixel
  if (soft < 0.4) {
    const q = p * 0.82 + d.vec2f(perlin2d.sample(p * 1.3), perlin2d.sample(p * 1.3 + 7)) * 0.16;
    const cell = std.floor(q);
    let first = d.f32(9);
    let second = d.f32(9);
    for (let x = -1; x <= 1; x++) {
      for (let y = -1; y <= 1; y++) {
        const c = cell + d.vec2f(d.f32(x), d.f32(y));
        randf.seed2(c * 0.137 + 0.5);
        const away = std.distance(q, c + d.vec2f(randf.sample(), randf.sample()));
        if (away < first) {
          second = first;
          first = away;
        } else {
          second = std.min(second, away);
        }
      }
    }
    seam = (second - first) * 0.7;
  }
  const line = std.smoothstep(0.075 + blur, 0, seam) * (0.05 / (0.05 + blur * 0.6));
  const low = perlin2d.sample(p * 0.42 + d.vec2f(2.3, 0.7)) + 0.3 * perlin2d.sample(p * 1.7);
  // Dry under its feet, and a mirror before them
  const front = p - d.vec2f(0.2, 2.1);
  const feet = p - d.vec2f(-0.15, -0.15);
  const pond =
    low * 1.1 +
    0.08 +
    0.6 * std.exp(-std.dot(front * front, d.vec2f(0.09, 0.28))) -
    0.5 * std.exp(-std.dot(feet * feet, d.vec2f(1.1, 2.6)));
  const wet = std.smoothstep(0.02, 0.1 + blur, pond) * (1 - line * 0.35);
  const rough = std.saturate(1 - soft * 9);
  let tilt = d.vec2f();
  if (rough * (1 - wet) > 0) {
    const grain =
      perlin2d.sampleWithGradient(p * 7).yz * 0.03 + perlin2d.sampleWithGradient(p * 31).yz * 0.012;
    tilt = grain * (rough * (1 - wet));
  }
  const tone = 0.93 + 0.1 * perlin2d.sample(p * 3.1);
  return Ground({
    albedo:
      SALT *
      tone *
      std.mix(1, 1.18, line) *
      std.mix(1, 0.42, wet) *
      (1 - 0.12 * std.smoothstep(0.1, 0.02, seam) * rough),
    wet,
    normal: std.normalize(d.vec3f(-tilt.x, 1, -tilt.y)),
  });
};

// WHALE: a humpback, seen from its side, that bends as it leaps

import { opSmoothUnion } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import { pose, type Creature, type Pose } from './figures.ts';
import { blob, capsule, spun, turnY } from './shapes.ts';

const [BODY, FIN, EYE, WATER] = [0, 1, 2, 3];
const DROPS = 10;

/** How a whale holds itself, as `field` reads it. */
export const whalePose = (held: {
  yaw: number;
  bend: number;
  /** How its flukes beat, and its arms swing. */
  beat: number;
  arms: number;
  /** How it is rolled about its own length. */
  roll: number;
  /** How hard it blows. */
  blow?: number;
}): Pose => ({
  a: [held.yaw, held.bend, held.beat, held.roll],
  b: [held.arms, held.blow ?? 0, 0, 0],
});

/** A point turned and straightened into the whale's own frame. */
const own = (p: d.v3f) => {
  'use gpu';
  const held = pose.$.a;
  const q = turnY(p, held.x);
  // Its spine is an arc: far along it, the body falls away
  q.y += held.y * q.x * q.x;
  const rolled = spun(q.yz, held.w);
  return d.vec3f(q.x, rolled);
};

const field = (p: d.v3f) => {
  'use gpu';
  const q = own(p);
  const bound = std.length(p) - 1.3;
  if (bound > 0.3) return d.vec2f(bound, 0);
  const beat = pose.$.a.z;
  const swing = pose.$.b.x;
  const blow = pose.$.b.y;
  // Head, girdle and tail stock
  let body = capsule(q, d.vec3f(0.62, 0.05, 0), d.vec3f(0.14, 0.05, 0), 0.19, 0.3);
  body = opSmoothUnion(
    body,
    capsule(q, d.vec3f(0.14, 0.05, 0), d.vec3f(-0.4, 0.05, 0), 0.3, 0.14),
    0.16,
  );
  const stock = std.max(-q.x - 0.3, 0);
  const tail = d.vec3f(q.x, q.y - beat * stock * stock * 1.5, q.z);
  body = opSmoothUnion(
    body,
    capsule(tail, d.vec3f(-0.4, 0.05, 0), d.vec3f(-0.8, 0.09, 0), 0.14, 0.045),
    0.1,
  );
  // The throat, full of water
  body = opSmoothUnion(body, blob(q - d.vec3f(0.42, -0.09, 0), d.vec3f(0.42, 0.23, 0.26)), 0.09);
  // A long flat upper jaw
  body = opSmoothUnion(body, blob(q - d.vec3f(0.7, 0.07, 0), d.vec3f(0.25, 0.09, 0.16)), 0.06);
  body = opSmoothUnion(body, blob(q - d.vec3f(-0.3, 0.24, 0), d.vec3f(0.11, 0.07, 0.03)), 0.07);

  // Flukes, twisted to show themselves
  let f = tail - d.vec3f(-0.82, 0.09, 0);
  const twist = spun(f.yz, 0.85);
  f = d.vec3f(f.x, twist);
  const side = std.abs(f.z);
  const fluke = d.vec3f(
    f.x + side * 0.75 - side * side * 0.5 - 0.03,
    f.y - beat * 0.15,
    side - 0.24,
  );
  let fins = blob(fluke, d.vec3f(std.max(0.17 - side * 0.14, 0.06), 0.045, 0.33));
  // Arms as long as a third of it, swept back
  const mirrored = d.vec3f(q.x, q.y, std.abs(q.z));
  let arm = mirrored - d.vec3f(0.2, -0.14, 0.24);
  const sweep = spun(arm.xy, -0.85 + swing);
  arm = d.vec3f(sweep, arm.z + sweep.x * 0.3);
  fins = std.min(fins, blob(arm - d.vec3f(-0.23, 0, 0), d.vec3f(0.29, 0.085, 0.04)));

  let near = d.vec2f(
    opSmoothUnion(body, fins, 0.035),
    std.select(d.f32(BODY), d.f32(FIN), fins < body),
  );
  if (blow > 0) {
    // A column that forks into two falling plumes, with drops about them
    const from = p - d.vec3f(0.3, 0.3, 0.05);
    const half = d.vec3f(std.abs(from.x), from.yz);
    const fork = d.vec3f(0, 0.6 * blow, 0);
    const top = d.vec3f(0.24 * blow, 1.0 * blow, 0);
    const end = d.vec3f(0.52 * blow, 0.78 * blow, 0);
    let spout = capsule(half, d.vec3f(), fork, 0.03, 0.05);
    spout = std.min(spout, capsule(half, fork, top, 0.05, 0.055));
    spout = std.min(spout, capsule(half, top, end, 0.055, 0.03));
    for (const i of tgpu.unroll(std.range(DROPS))) {
      const age = std.fract(pose.$.time * 0.95 + d.f32(i) / DROPS);
      const out = std.sin(d.f32(i) * 2.4) * 0.5 * age * age;
      const at = d.vec3f(0.3 + out, 0.3 + (2.1 * age - 1.05 * age * age) * blow, 0.05);
      spout = std.min(spout, std.length(p - at) - (0.045 + 0.045 * age) * blow);
    }
    if (spout < near.x) near = d.vec2f(spout, WATER);
  }
  const eye = std.length(mirrored - d.vec3f(0.49, 0.0, 0.238)) - 0.078;
  if (eye < near.x) near = d.vec2f(eye, EYE);
  return near;
};

const ink = (p: d.v3f, _normal: d.v3f, part: number) => {
  'use gpu';
  const q = own(p);
  if (part > 2.5) return 0.9;
  if (part > 1.5) {
    // A wet black eye with a light in it
    return 1 - 1.4 * std.smoothstep(0.024, 0.018, std.length(q.xy - d.vec2f(0.472, 0.024)));
  }
  if (part > 0.5) {
    return 0.8 - 0.7 * std.smoothstep(-0.5, -0.4, q.x) * std.smoothstep(-0.3, -0.42, q.y);
  }
  // Dark above, pale and pleated below a line that curls down from the jaw past the eye
  const jaw = 0.0 - 0.13 * std.smoothstep(0.62, 0.36, q.x) + 0.05 * std.smoothstep(0.6, 0.9, q.x);
  const belly = std.smoothstep(0.012, -0.02, q.y - jaw) * std.smoothstep(-0.55, -0.4, q.x);
  const around = std.atan2(q.y + 0.02, std.abs(q.z)) * 13;
  const pleat = std.smoothstep(0.2, 0.6, std.sin(around)) * std.smoothstep(-0.2, 0, q.x);
  const mouth = std.smoothstep(0.024, 0.012, std.abs(q.y - jaw)) * std.smoothstep(0.3, 0.42, q.x);
  const patch = std.smoothstep(0.175, 0.16, std.length(q.xy - d.vec2f(0.49, 0)));
  let dark = std.mix(0.85, 0.26 + pleat * 0.56, belly);
  // Bare paper round the eye, whatever the light
  return std.mix(std.max(dark, mouth), -0.45, patch);
};

export const whale: Creature = { field, ink };

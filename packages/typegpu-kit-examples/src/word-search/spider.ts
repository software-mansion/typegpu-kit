// SPIDER: seen from above as it walks the page, two feet of each four down at a time

import { opSmoothUnion } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import { pose, type Creature, type Pose } from './figures.ts';
import { blob, capsule, spun, turnX } from './shapes.ts';
import { LEAN } from './stage.ts';

const [BODY, LEG, EYE] = [0, 1, 2];

/** How a spider holds itself, as `field` reads it. */
export const spiderPose = (held: { strides: number; stand: number }): Pose => ({
  a: [held.strides, held.stand, 0, 0],
  b: [0, 0, 0, 0],
});

/** Where each pair of legs is planted, and its knee, from the middle of the thorax. */
const FEET = tgpu.const(d.arrayOf(d.vec2f, 4), [
  d.vec2f(0.5, 0.92),
  d.vec2f(0.92, 0.42),
  d.vec2f(0.94, -0.24),
  d.vec2f(0.58, -0.92),
]);

/** A point in the frame of the page it walks on, which leans away from the view. */
const onPage = (p: d.v3f) => {
  'use gpu';
  const level = turnX(d.vec3f(spun(p.xy, pose.$.roll), p.z), LEAN);
  return d.vec3f(spun(level.xy, -pose.$.roll), level.z);
};

const field = (from: d.v3f) => {
  'use gpu';
  const bound = std.length(from.xy) - 1.15;
  if (bound > 0.3) return d.vec2f(bound, 0);
  const p = onPage(from);
  const stand = pose.$.a.y;
  const bob = std.sin(pose.$.a.x * Math.PI * 4) * 0.015;
  const q = d.vec3f(p.xy, p.z - stand * 0.24 - bob);
  let body = blob(q - d.vec3f(0, -0.38, 0.06), d.vec3f(0.31, 0.38, 0.24));
  body = opSmoothUnion(body, blob(q - d.vec3f(0, 0.1, 0), d.vec3f(0.21, 0.22, 0.14)), 0.05);
  const two = d.vec3f(std.abs(q.x), q.y, q.z);
  body = opSmoothUnion(body, blob(two - d.vec3f(0.055, 0.31, 0), d.vec3f(0.045, 0.08, 0.05)), 0.03);

  const side = std.sign(p.x);
  let legs = d.f32(10);
  for (const i of tgpu.unroll(std.range(4))) {
    // Neighbours and opposites step in turn
    const beat = std.fract(pose.$.a.x + d.f32(i % 2) * 0.5 + std.select(d.f32(0), 0.5, side < 0));
    const swing = std.smoothstep(0.55, 1, beat);
    const along = std.select(0.13 - (beat / 0.55) * 0.26, swing * 0.26 - 0.13, beat > 0.55);
    const raised = std.sin(swing * Math.PI) * 0.18;
    const rest = FEET.$[i];
    const foot = d.vec3f(
      rest.x * std.mix(0.35, 1, stand),
      rest.y * std.mix(0.5, 1, stand) + along,
      raised,
    );
    const hip = d.vec3f(0.13, 0.2 - d.f32(i) * 0.085, stand * 0.24 + bob);
    const knee = d.vec3f(std.mix(hip.xy, foot.xy, 0.52), 0.52 * stand + raised * 0.7 + 0.06);
    const local = d.vec3f(std.abs(p.x), p.y, p.z);
    legs = std.min(
      legs,
      capsule(local, hip, knee, 0.07, 0.08),
      capsule(local, knee, foot, 0.078, 0.05),
    );
  }
  let near = d.vec2f(body, BODY);
  if (legs < body) near = d.vec2f(legs, LEG);
  const eye = std.length(two - d.vec3f(0.095, 0.25, 0.1)) - 0.078;
  if (eye < near.x) near = d.vec2f(eye, EYE);
  return near;
};

const ink = (at: d.v3f, _normal: d.v3f, part: number) => {
  'use gpu';
  const p = onPage(at);
  if (part > 1.5) {
    const away = d.vec2f(std.abs(p.x) - 0.095, p.y - 0.255) - d.vec2f(0, 0.012);
    return std.smoothstep(0.05, 0.038, std.length(away));
  }
  if (part > 0.5) {
    return 0.95;
  }
  // An hourglass, and a pale rim behind it
  const y = p.y + 0.38;
  const glass = std.abs(p.x) - 0.03 - std.abs(y) * 0.62;
  const mark = std.smoothstep(0.012, -0.012, std.max(glass, std.abs(y) - 0.16));
  return std.mix(0.95, 0.02, mark);
};

export const spider: Creature = { field, ink };

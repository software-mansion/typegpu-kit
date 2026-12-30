// Olive, an octopus, with a hand up for each of her questions

import { d, std } from 'typegpu';
import { blended, BODY, DARK, egg, EXTRA, eye, headed, me, nearer, rod } from './clay.ts';

const JOINT = d.vec3f(0, -0.3, 0);
const ARMS = 4;

export const octopus = (p: d.v3f) => {
  'use gpu';
  const q = headed(p, JOINT);
  const sway = std.sin(me.$.right.w * 1.7) * 0.06;
  let body = egg(q - d.vec3f(sway, 1.02, -0.28), d.vec3f(0.92, 1.0 + sway * 0.4, 0.82));
  body = blended(body, egg(q - d.vec3f(0, 0.12, 0), d.vec3f(0.74, 0.6, 0.66)), 0.22);
  body = blended(body, egg(p - d.vec3f(0, -1.1, 0), d.vec3f(0.85, 0.5, 0.6)), 0.3);

  const side = std.sign(p.x);
  const s = d.vec3f(std.abs(p.x), p.yz);
  let suckers = d.f32(9);
  for (let i = d.u32(0); i < ARMS; i++) {
    const k = d.f32(i);
    // Raised hands wave, each to its own beat; at rest they curl on the desk
    const beat = std.sin(me.$.right.w * (2.6 + k * 0.4) + k * 1.9 + side * 0.8);
    const up = me.$.act.x;
    const root = d.vec3f(0.35 + 0.14 * k, -1.1, 0.15 - 0.1 * k);
    const elbow = d.vec3f(1.15 + 0.32 * k, -1.25 + up * 0.42 * (3 - k) * 0.45, 0.1);
    const wrist = d.vec3f(1.28 + 0.36 * k + beat * 0.06, std.mix(-1.45, 0.55 - 0.5 * k, up), 0.2);
    const tip = d.vec3f(
      1.12 + 0.52 * k + beat * 0.17,
      std.mix(-1.3, 1.62 - 0.62 * k + beat * 0.08, up),
      0.35,
    );
    const arm = std.min(
      rod(s, root, elbow, 0.24, 0.18),
      std.min(rod(s, elbow, wrist, 0.18, 0.14), rod(s, wrist, tip, 0.14, 0.1)),
    );
    body = blended(body, arm, 0.05);
    // Suckers up the inside of each hand
    const along = tip - wrist;
    const t = std.dot(s - wrist, along) / std.dot(along, along);
    const spaced = std.clamp(std.round(t * 4) / 4, 0, 1);
    const cup = std.length(s - wrist - along * spaced - d.vec3f(0, 0, 0.12)) - 0.075;
    suckers = std.min(suckers, cup);
  }
  let near = d.vec2f(body, d.f32(BODY));
  near = nearer(near, d.vec2f(suckers, d.f32(EXTRA)));

  const at = d.vec3f(0.36, 0.3, 0.46);
  near = nearer(near, nearer(eye(q, d.vec3f(-at.x, at.yz), 0.36, 0.13), eye(q, at, 0.36, 0.13)));
  const open = me.$.up.w;
  const mouth = egg(
    q - d.vec3f(0, -0.22, 0.62),
    d.vec3f(0.13 + 0.08 * open, 0.05 + 0.2 * open, 0.12),
  );
  return nearer(near, d.vec2f(mouth, d.f32(DARK)));
};

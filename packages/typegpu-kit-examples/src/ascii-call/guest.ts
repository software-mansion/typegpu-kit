// You: the blank face of an account without a picture, until your camera is on

import { sdTorus } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { ACCENT, blended, BODY, DARK, egg, eye, headed, me, nearer, rod } from './clay.ts';

const JOINT = d.vec3f(0, -0.35, 0);

export const guest = (p: d.v3f) => {
  'use gpu';
  const q = headed(p, JOINT);
  let body = egg(p - d.vec3f(0, -1.95, -0.05), d.vec3f(1.45, 1.15, 0.72));
  body = blended(body, rod(p, d.vec3f(0, -1.2, 0), JOINT, 0.3, 0.3), 0.18);
  body = blended(body, egg(q - d.vec3f(0, 0.55, 0), d.vec3f(0.74, 0.82, 0.74)), 0.08);
  let near = d.vec2f(body, d.f32(BODY));

  // A headset, since it is only polite
  const side = d.vec3f(std.abs(q.x), q.yz);
  const band = sdTorus((q - d.vec3f(0, 0.6, 0)).xzy, 0.84, 0.065);
  const cup = egg(side - d.vec3f(0.8, 0.5, 0), d.vec3f(0.15, 0.27, 0.27));
  const boom = rod(q, d.vec3f(-0.8, 0.3, 0.1), d.vec3f(-0.3, 0.02, 0.84), 0.04, 0.04);
  const tip = std.length(q - d.vec3f(-0.3, 0.02, 0.84)) - 0.1;
  const headset = std.min(std.max(band, 0.55 - q.y), std.min(cup, std.min(boom, tip)));
  near = nearer(near, d.vec2f(headset, d.f32(ACCENT)));

  const at = d.vec3f(0.27, 0.66, 0.6);
  near = nearer(near, nearer(eye(q, d.vec3f(-at.x, at.yz), 0.23, 0.18), eye(q, at, 0.23, 0.18)));
  const open = me.$.up.w;
  const mouth = egg(q - d.vec3f(0, 0.22, 0.7), d.vec3f(0.17, 0.035 + 0.13 * open, 0.07));
  return nearer(near, d.vec2f(mouth, d.f32(DARK)));
};

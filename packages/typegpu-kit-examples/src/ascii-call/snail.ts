// Sol, a snail, who is nine seconds behind

import { d, std } from 'typegpu';
import { ACCENT, blended, BODY, DARK, egg, eye, headed, me, nearer, rod, TRIM } from './clay.ts';

const JOINT = d.vec3f(0.72, -0.55, 0.45);

export const snail = (p: d.v3f) => {
  'use gpu';
  const q = headed(p, JOINT);
  const creep = std.sin(me.$.right.w * 1.4) * 0.05;
  let body = rod(p, d.vec3f(-1.7, -1.45, -0.1), d.vec3f(0.55, -1.38, 0.3), 0.1, 0.36);
  body = blended(body, rod(p, d.vec3f(0.55, -1.38, 0.3), JOINT + me.$.lean.xyz, 0.36, 0.34), 0.2);
  body = blended(body, egg(q - d.vec3f(0, 0.18, 0.06), d.vec3f(0.42, 0.4, 0.44)), 0.12);
  const stalk = d.vec3f(0.24 + creep, 0.98, 0.1);
  const side = d.vec3f(std.abs(q.x), q.yz);
  body = blended(body, rod(side, d.vec3f(0.16, 0.4, 0.05), stalk, 0.1, 0.07), 0.06);
  let near = d.vec2f(body, d.f32(BODY));
  near = nearer(
    near,
    nearer(
      eye(q, d.vec3f(-stalk.x, stalk.y + 0.1, stalk.z), 0.27, 0.16),
      eye(q, d.vec3f(stalk.x, stalk.y + 0.1, stalk.z), 0.27, 0.16),
    ),
  );
  const open = me.$.up.w;
  const mouth = egg(q - d.vec3f(0, 0.02, 0.46), d.vec3f(0.14, 0.035 + 0.13 * open, 0.07));
  near = nearer(near, d.vec2f(mouth, d.f32(DARK)));

  // A shell wound twice round its middle
  const shell = p - d.vec3f(-0.42, -0.32, -0.1);
  const from = std.length(shell.xy);
  const turn = std.atan2(shell.y, shell.x) / (2 * Math.PI);
  const coil = std.fract(std.log2(std.max(from, 0.06)) * 1.15 - turn);
  const groove = std.smoothstep(0.32, 0.5, std.abs(coil - 0.5));
  const whorl = egg(shell, d.vec3f(1.12, 1.08, 0.62)) + groove * 0.09;
  return nearer(near, d.vec2f(whorl * 0.85, std.select(d.f32(ACCENT), d.f32(TRIM), groove > 0.35)));
};

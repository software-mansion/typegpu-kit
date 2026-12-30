// Gerda, a goose, who hosts the call

import { d, std } from 'typegpu';
import {
  ACCENT,
  blended,
  BODY,
  egg,
  EXTRA,
  eye,
  headed,
  LASH,
  me,
  nearer,
  rod,
  tipped,
  TRIM,
} from './clay.ts';

const JOINT = d.vec3f(0.12, 0.42, 0);
/** How much larger the head is than modelled. */
const HEAD = 1.28;
/** Where the beak hinges, and where words leave it, from the joint. */
const HINGE = d.vec3f(0, -0.02, 0.3);

export const goose = (p: d.v3f) => {
  'use gpu';
  const top = JOINT + me.$.lean.xyz;
  // An S of a neck, out of a proud chest
  const waist = d.vec3f(-0.5, -1.05, -0.3) + me.$.lean.xyz * 0.3;
  const nape = d.vec3f(-0.24, -0.2, -0.24) + me.$.lean.xyz * 0.8;
  let body = egg(p - d.vec3f(-0.55, -2.25, -0.35), d.vec3f(1.6, 1.15, 1.2));
  body = blended(body, rod(p, d.vec3f(-0.55, -1.9, -0.3), waist, 0.72, 0.36), 0.35);
  body = blended(body, rod(p, waist, nape, 0.36, 0.24), 0.12);
  body = blended(body, rod(p, nape, top, 0.24, 0.3), 0.12);

  const q = headed(p, JOINT) / HEAD;
  body = blended(body, egg(q - d.vec3f(0, 0.16, 0), d.vec3f(0.42, 0.42, 0.53)) * HEAD, 0.1);
  let near = d.vec2f(body, d.f32(BODY));

  // The beak opens from its hinge, the lower half most
  const open = me.$.up.w;
  const above = tipped(q - HINGE, -0.06 - open * 0.24) * d.vec3f(1, 1.45, 1);
  const below = tipped(q - HINGE, 0.1 + open * 0.5) * d.vec3f(1, 1.6, 1);
  const upper = rod(above, d.vec3f(0, 0.06, 0.05), d.vec3f(0, -0.02, 1.05), 0.34, 0.13) / 1.45;
  const lower = rod(below, d.vec3f(0, -0.1, 0.05), d.vec3f(0, -0.02, 0.9), 0.27, 0.1) / 1.6;
  near = nearer(near, d.vec2f(std.min(upper, lower) * HEAD, d.f32(ACCENT)));
  const tongue = rod(below, d.vec3f(0, 0.12, 0.1), d.vec3f(0, 0.13, 0.62), 0.12, 0.1) / 1.6;
  near = nearer(near, d.vec2f(tongue * HEAD, d.f32(EXTRA)));

  // Eyes high on the head, under a boss's brows
  const side = d.vec3f(std.abs(q.x), q.yz);
  const at = d.vec3f(0.23, 0.46, 0.16);
  const left = eye(q, d.vec3f(-at.x, at.yz), 0.27, 0.1);
  const right = eye(q, at, 0.27, 0.1);
  const eyes = nearer(left, right);
  near = nearer(near, d.vec2f(eyes.x * HEAD, eyes.y));
  const cross = me.$.act.w * 0.16;
  const inner = d.vec3f(0.17, 0.72 - cross, 0.4);
  const outer = d.vec3f(0.36, 0.68 + cross * 0.4, 0.12);
  near = nearer(near, d.vec2f(rod(side, inner, outer, 0.05, 0.035) * HEAD, d.f32(LASH)));

  // The tie of whoever called this meeting
  const t = (p - waist - d.vec3f(0.2, 0.22, 0.36)) / 1.35;
  const knot = egg(t, d.vec3f(0.15, 0.12, 0.12));
  // Its blade widens on the way down and ends in a point
  const wide = std.abs(t.x) - 0.11 + t.y * 0.14;
  const ends = std.max(t.y, std.abs(t.x) * 0.8 - t.y - 0.95);
  const blade = std.max(std.max(wide, ends), std.abs(t.z + t.y * 0.42) - 0.04) - 0.03;
  return nearer(near, d.vec2f(std.min(knot, blade * 0.8), d.f32(TRIM)));
};

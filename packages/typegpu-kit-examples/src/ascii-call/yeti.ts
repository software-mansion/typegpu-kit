// Bo, a yeti, who is on mute

import { d, std } from 'typegpu';
import {
  ACCENT,
  blended,
  BODY,
  DARK,
  egg,
  EXTRA,
  eye,
  headed,
  me,
  nearer,
  rod,
  WHITE,
} from './clay.ts';

const JOINT = d.vec3f(0, -0.1, 0);

/** Tufts that hang down in rows. */
const shag = (p: d.v3f) => {
  'use gpu';
  const lock = std.sin(p.x * 11 + std.sin(p.y * 4) * 1.4) * std.sin(p.z * 9 + p.y * 2);
  return std.fract(p.y * 2.3 + lock * 0.34) * 0.09;
};

export const yeti = (p: d.v3f) => {
  'use gpu';
  const q = headed(p, JOINT);
  let body = egg(p - d.vec3f(0, -1.75, -0.1), d.vec3f(1.5, 1.5, 1.05));
  body = blended(body, egg(q - d.vec3f(0, 0.55, 0), d.vec3f(1.02, 1.05, 0.9)), 0.3);
  // Arms that wave the harder the less anyone hears
  const wave = std.sin(me.$.right.w * 11 + std.sign(p.x)) * 0.16 * me.$.act.x;
  const s = d.vec3f(std.abs(p.x), p.yz);
  const elbow = d.vec3f(1.85, -1.2 + 0.5 * me.$.act.x, 0.3);
  const hand = d.vec3f(1.86 + wave, -1.9 + 2.5 * me.$.act.x, 0.7);
  const arm = blended(
    rod(s, d.vec3f(1.05, -0.9, 0), elbow, 0.42, 0.36),
    rod(s, elbow, hand, 0.34, 0.38),
    0.1,
  );
  body = blended(body, arm, 0.12) + shag(p);
  let near = d.vec2f(body, d.f32(BODY));

  const side = d.vec3f(std.abs(q.x), q.yz);
  const horn = std.min(
    rod(side, d.vec3f(0.62, 1.3, 0), d.vec3f(0.98, 1.5, 0.05), 0.17, 0.12),
    rod(side, d.vec3f(0.98, 1.5, 0.05), d.vec3f(1.05, 1.88, 0.1), 0.12, 0.03),
  );
  near = nearer(near, d.vec2f(horn, d.f32(ACCENT)));

  // A bare face in the fur, most of it mouth
  const open = me.$.up.w;
  const face = egg(q - d.vec3f(0, 0.5, 0.52), d.vec3f(0.72, 0.68, 0.5));
  const gape = d.vec2f(q.x / (0.44 + 0.12 * open), (q.y - 0.12) / (0.05 + 0.4 * open));
  const lips = std.length(gape);
  near = nearer(near, d.vec2f(face, std.select(d.f32(EXTRA), d.f32(DARK), lips < 1 && q.z > 0.5)));
  const fang = rod(
    side,
    d.vec3f(0.24, 0.02 - 0.32 * open, 1.0),
    d.vec3f(0.23, 0.26 - 0.3 * open, 1.04),
    0.09,
    0.03,
  );
  near = nearer(near, d.vec2f(fang, d.f32(WHITE)));
  const at = d.vec3f(0.3, 0.86, 0.8);
  near = nearer(near, nearer(eye(q, d.vec3f(-at.x, at.yz), 0.29, 0.14), eye(q, at, 0.29, 0.14)));
  const cross = me.$.act.w * 0.2;
  const brow = rod(
    side,
    d.vec3f(0.06, 1.16 - cross, 1.1),
    d.vec3f(0.62, 1.24 + cross * 0.5, 0.86),
    0.085,
    0.06,
  );
  return nearer(near, d.vec2f(brow, d.f32(ACCENT)));
};

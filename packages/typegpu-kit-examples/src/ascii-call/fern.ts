// Fern, a house plant, whose camera has frozen, as far as anyone can tell

import { d, std } from 'typegpu';
import {
  ACCENT,
  BODY,
  DARK,
  egg,
  EXTRA,
  eye,
  headed,
  me,
  nearer,
  rod,
  rolled,
  tipped,
} from './clay.ts';

const JOINT = d.vec3f(0, -0.95, 0);
const LEAVES = 7;

export const fern = (p: d.v3f) => {
  'use gpu';
  const q = headed(p, JOINT);
  // A pot with a face
  const wide = 0.72 + 0.16 * q.y;
  const wall = std.max(std.length(q.xz) - wide, std.abs(q.y + 0.1) - 0.62) * 0.95;
  const rim = std.max(std.length(q.xz) - 0.94, std.abs(q.y - 0.52) - 0.13);
  let near = d.vec2f(std.min(wall, rim) - 0.03, d.f32(ACCENT));
  near = nearer(near, d.vec2f(egg(q - d.vec3f(0, 0.62, 0), d.vec3f(0.8, 0.1, 0.8)), d.f32(DARK)));

  let leaves = d.f32(9);
  for (let i = d.u32(0); i < LEAVES; i++) {
    const k = d.f32(i) - (LEAVES - 1) / 2;
    const odd = d.f32(i & 1);
    const sway = std.sin(me.$.right.w * 1.3 + k) * 0.05 * me.$.act.x;
    const blade = tipped(
      rolled(q - d.vec3f(k * 0.06, 0.6, 0), -k * (0.36 - 0.05 * me.$.act.x) + sway),
      std.mix(0.3, -0.2, odd),
    );
    const long = 1.0 + 0.26 * odd - 0.05 * std.abs(k);
    const bent = d.vec3f(
      blade.x,
      blade.y - long,
      blade.z + (blade.y - long) * (blade.y - long) * 0.16,
    );
    const vein = std.saturate(0.05 - std.abs(blade.x)) * 0.7;
    leaves = std.min(leaves, egg(bent, d.vec3f(0.27, long, 0.09)) + vein);
  }
  near = nearer(near, d.vec2f(leaves * 0.8, d.f32(BODY)));

  // A flower she keeps to herself until someone taps
  const bloom = me.$.act.y;
  if (bloom > 0.02) {
    const f = q - d.vec3f(0.12, 1.2 + bloom * 0.7, 0.75);
    const petal = std.abs(std.sin(std.atan2(f.y, f.x) * 2.5)) * 0.24 + 0.2;
    const flower = std.max(std.length(f.xy) - petal * bloom, std.abs(f.z) - 0.06) * 0.6;
    near = nearer(near, d.vec2f(flower, d.f32(EXTRA)));
    near = nearer(near, d.vec2f(std.length(f) - 0.13 * bloom, d.f32(ACCENT)));
  }

  const at = d.vec3f(0.27, 0.08, 0.68);
  near = nearer(near, nearer(eye(q, d.vec3f(-at.x, at.yz), 0.24, 0.16), eye(q, at, 0.24, 0.16)));
  const smile = rod(
    d.vec3f(std.abs(q.x), q.yz),
    d.vec3f(0, -0.3, 0.7),
    d.vec3f(0.18, -0.26 + 0.1 * bloom, 0.68),
    0.04,
    0.04,
  );
  return nearer(near, d.vec2f(smile, d.f32(DARK)));
};

// The robot behind the squares, which is you: a head that rises in front of the street

import { sdBox2d, sdCappedCylinder, sdRoundedBox3d } from '@typegpu/sdf';
import { d, std } from 'typegpu';

const STEPS = 40;
/** Where its head is once it is up, and how far under that it waits. */
const PLACE = d.vec3f(0, -0.58, -1.35);
const RISE = 3.8;
const LIGHT = std.normalize(d.vec3f(-0.5, 0.7, 0.75));

/** An eye's middle, so that each one fills a square of its own, and the mouth's. */
const EYE = d.vec2f(1.2, 0.55);
const MOUTH = -0.72;

const headAt = (p: d.v3f) => {
  'use gpu';
  const side = d.vec3f(std.abs(p.x), p.yz);
  const skull = sdRoundedBox3d(p, d.vec3f(1.72, 1.26, 0.5), 0.3);
  const mast = sdCappedCylinder(p - d.vec3f(0, 1.35, 0), 0.07, 0.3);
  const bulb = std.length(p - d.vec3f(0, 1.75, 0)) - 0.21;
  // Eyes stand out like lamps
  const eye = sdCappedCylinder((side - d.vec3f(EYE, 0.5)).xzy, 0.38, 0.08) - 0.03;
  return std.min(skull, mast, bulb, eye);
};

/** The ink of the robot on a ray in x, and whether it is there in y. `up` is how far it is up. */
export const robotInk = (from: d.v3f, way: d.v3f, up: number) => {
  'use gpu';
  const start = from - PLACE + d.vec3f(0, RISE * (1 - up), 0);
  let t = (0.8 - start.z) / way.z;
  const last = (-0.8 - start.z) / way.z;
  let hit = false;
  for (let i = d.u32(0); i < STEPS; i++) {
    const near = headAt(start + way * t);
    if (near < 0.004) {
      hit = true;
      break;
    }
    t += near;
    if (t > last) {
      break;
    }
  }
  if (!hit) {
    return d.vec2f();
  }

  const p = start + way * t;
  const e = d.vec2f(1, -1) * 0.004;
  const normal = std.normalize(
    e.xyy * headAt(p + e.xyy) +
      e.yyx * headAt(p + e.yyx) +
      e.yxy * headAt(p + e.yxy) +
      e.xxx * headAt(p + e.xxx),
  );
  // Drawn like a cartoon: a blank face with heavy edges, two round eyes and a barred mouth
  const lit = std.saturate(std.dot(normal, LIGHT));
  let ink = std.mix(1, 0.45, std.smoothstep(0.3, 0.9, lit));
  if (normal.z > 0.75) {
    ink = 0.05;
    const far = std.length(d.vec2f(std.abs(p.x), p.y) - EYE);
    if (far < 0.42) {
      const glint = std.length(p.xy - d.vec2f(std.sign(p.x) * EYE.x - 0.09, EYE.y + 0.1));
      const dark = far > 0.33 || (far < 0.23 && glint > 0.08);
      ink = std.select(d.f32(0), 1, dark);
    }
    const mouth = sdBox2d(d.vec2f(p.x, p.y - MOUTH), d.vec2f(1.25, 0.24));
    if (mouth < 0) {
      ink = std.select(d.f32(0), 1, mouth > -0.07 || std.fract(p.x * 2.5 + 0.5) < 0.25);
    }
  }
  return d.vec2f(ink, 1);
};

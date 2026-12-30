// The street behind the squares: every cliche of the picture challenge in one place, raymarched as
// plain ink from 0 to 1

import { opSmoothUnion, sdBox2d, sdCappedCylinder, sdRoundedBox3d } from '@typegpu/sdf';
import { d, std } from 'typegpu';

const STEPS = 48;
const FAR = 16;
const GROUND = -1.72;
const LIGHT = std.normalize(d.vec3f(-0.55, 0.75, 0.6));

const HYDRANT = d.vec3f(-1.3, GROUND, -1.4);
const LAMPS = d.vec3f(1.38, 1.02, -1.7);
const HOUSE = d.vec3f(-2.6, 0.2, -5.2);
const CAR = d.vec3f(1.42, GROUND + 0.32, -2.2);

/** What stands in the street: its distance, and its tone in y. */
const solids = (p: d.v3f) => {
  'use gpu';
  const h = (p - HYDRANT) / 1.45;
  const barrel = sdCappedCylinder(h - d.vec3f(0, 0.27, 0), 0.13, 0.27) - 0.02;
  const foot = sdCappedCylinder(h - d.vec3f(0, 0.03, 0), 0.19, 0.03) - 0.01;
  const brim = sdCappedCylinder(h - d.vec3f(0, 0.55, 0), 0.175, 0.025) - 0.01;
  const dome = std.length((h - d.vec3f(0, 0.57, 0)) * d.vec3f(1, 0.85, 1)) - 0.14;
  const arms = sdCappedCylinder((h - d.vec3f(0, 0.38, 0)).yxz, 0.065, 0.23) - 0.01;
  const nozzle = sdCappedCylinder((h - d.vec3f(0, 0.36, 0.12)).xzy, 0.085, 0.09) - 0.01;
  const hydrant = std.min(barrel, foot, brim, dome, arms, nozzle) * 1.45;
  let near = d.vec2f(hydrant, 0.9);

  const l = p - LAMPS;
  const pole = std.max(std.length(l.xz) - 0.035, -l.y);
  const box = sdRoundedBox3d(l, d.vec3f(0.25, 0.6, 0.12), 0.08);
  const signal = std.min(pole, box);
  if (signal < near.x) {
    near = d.vec2f(signal, 0.92);
  }

  const c = p - CAR;
  const cabin = sdRoundedBox3d(c - d.vec3f(0.04, 0.3, 0), d.vec3f(0.42, 0.24, 0.3), 0.14);
  const body = opSmoothUnion(sdRoundedBox3d(c, d.vec3f(0.78, 0.17, 0.34), 0.1), cabin, 0.05);
  const wheels = sdCappedCylinder(
    d.vec3f(std.abs(c.x) - 0.48, c.y + 0.17, c.z - 0.3).xzy,
    0.16,
    0.07,
  );
  if (body < near.x) {
    near = d.vec2f(body, 0.62);
  }
  if (wheels < near.x) {
    near = d.vec2f(wheels, 1);
  }

  const house = sdRoundedBox3d(p - HOUSE, d.vec3f(1.5, 2.4, 0.8), 0.02);
  if (house < near.x) {
    near = d.vec2f(house, 0.42);
  }
  return near;
};

/** The ink of what a ray from the eye meets in the street. */
export const streetInk = (from: d.v3f, way: d.v3f) => {
  'use gpu';
  const floor = std.select(d.f32(FAR), (GROUND - from.y) / way.y, way.y < -1e-3);
  const most = std.min(floor, FAR);
  let t = (-1 - from.z) / way.z;
  let tone = d.f32(0);
  let hit = false;
  for (let i = d.u32(0); i < STEPS; i++) {
    const near = solids(from + way * t);
    if (near.x < 0.004) {
      hit = true;
      tone = near.y;
      break;
    }
    t += near.x;
    if (t > most) {
      break;
    }
  }

  if (!hit) {
    if (floor < FAR) {
      const p = from + way * floor;
      // A crossing runs away from us, and the road ends at a kerb
      const stripe = std.step(0.5, std.fract(p.x * 1.55 + 0.25));
      const crossing = stripe * std.step(-3.1, p.z) * std.step(std.abs(p.x + 0.1), 0.95);
      const kerb = std.step(std.abs(p.z + 4.75), 0.12);
      return std.max(crossing * 0.62, kerb * 0.5) * std.smoothstep(-9, -4, p.z);
    }
    // A round sun over the house's shoulder
    const sun = std.length((from + way * ((-9 - from.z) / way.z)).xy - d.vec2f(0.35, 2.35));
    return std.step(sun, 0.62) * 0.5;
  }

  const p = from + way * t;
  const e = d.vec2f(1, -1) * 0.004;
  const normal = std.normalize(
    e.xyy * solids(p + e.xyy).x +
      e.yyx * solids(p + e.yyx).x +
      e.yxy * solids(p + e.yxy).x +
      e.xxx * solids(p + e.xxx).x,
  );
  const lit = std.saturate(std.dot(normal, LIGHT));
  // Flat tones with a bare sheen, as a poster prints them
  let ink = std.select(tone, 0, lit > 0.93);

  const l = p - LAMPS;
  if (std.abs(l.x) < 0.26 && std.abs(l.y) < 0.62 && l.z > 0.1) {
    const lamp = std.min(
      std.length(l.xy),
      std.length(l.xy - d.vec2f(0, 0.37)),
      std.length(l.xy + d.vec2f(0, 0.37)),
    );
    ink = std.select(ink, 0.04, lamp < 0.14);
  }
  const c = p - CAR;
  if (tone === 0.62 && normal.z > 0.5) {
    const pane = d.vec2f(std.abs(c.x - 0.04) - 0.18, c.y - 0.32);
    ink = std.select(0.75, 0, sdBox2d(pane, d.vec2f(0.13, 0.13)) < 0);
  }
  const h = p - HOUSE;
  if (tone === 0.42 && normal.z > 0.5) {
    const at = d.vec2f(std.fract(h.x * 1.45) - 0.5, std.fract(h.y * 1.25 + 0.1) - 0.5);
    ink = std.select(0, 0.8, sdBox2d(at, d.vec2f(0.22, 0.27)) < 0);
  }
  return ink;
};

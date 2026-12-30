// What floats in the drink: two ice cubes, a sailing boat, and an olive that passes for a moon

import { sdRoundedBox3d, sdSphere } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { SEA, type Noise, type World } from './glass.ts';

/** What a ray met. */
export const NOTHING = 0;
export const ICE = 1;
export const HULL = 2;
export const SAIL = 3;
export const OLIVE = 4;

/** The ice cubes: centre above the liqueur, half-size and turn. */
const CUBES = [
  { at: d.vec3f(-0.53, 0.035, -0.3), half: d.vec3f(0.2, 0.17, 0.18), turn: 0.5, lean: 0.16 },
  { at: d.vec3f(0.6, -0.01, -0.12), half: d.vec3f(0.14, 0.13, 0.15), turn: -0.7, lean: -0.22 },
] as const;
/** The boat's half-length, half-beam and depth, and its mast's height. */
const BOAT = { half: 0.15, beam: 0.042, depth: 0.045, mast: 0.36 };
export const OLIVE_SPOT = d.vec3f(0.34, 0, -0.34);
export const OLIVE_SIZE = 0.13;

const spin = (p: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(c * p.x - s * p.y, s * p.x + c * p.y);
};

/** Distance to a triangle `a`, `b`, `c`, wound counterclockwise, from its edges' lines. */
const inTriangle = (p: d.v2f, a: d.v2f, b: d.v2f, c: d.v2f) => {
  'use gpu';
  const ab = std.normalize(b - a);
  const bc = std.normalize(c - b);
  const ca = std.normalize(a - c);
  return std.max(
    std.dot(p - a, d.vec2f(ab.y, -ab.x)),
    std.max(std.dot(p - b, d.vec2f(bc.y, -bc.x)), std.dot(p - c, d.vec2f(ca.y, -ca.x))),
  );
};

export function createThings(world: TgpuUniform<typeof World>, noise: Noise) {
  /** The liqueur's surface: its height above `SEA` at x and z. */
  const swellAt = (at: d.v2f) => {
    'use gpu';
    const t = world.$.time;
    return (
      world.$.swell *
      (0.011 * std.sin(at.x * 5.2 + t * 1.3) +
        0.008 * std.sin(at.y * 7.1 - t * 1.1 + at.x * 2.3) +
        0.005 * std.sin(at.x * 11 - at.y * 9 + t * 2.1))
    );
  };

  /** The boat's own coordinates: z towards its bow, y up its mast, pitching with the swell. */
  const aboard = (p: d.v3f) => {
    'use gpu';
    const boat = world.$.boat;
    const ahead = swellAt(boat.xz + d.vec2f(0.12, 0)) - swellAt(boat.xz - d.vec2f(0.12, 0));
    const local = p - boat.xyz;
    const turned = spin(local.xz, boat.w);
    const pitched = spin(d.vec2f(turned.y, local.y), -ahead * 5);
    const rolled = spin(d.vec2f(turned.x, pitched.y), 0.07 + ahead * 6);
    return d.vec3f(rolled.x, rolled.y, pitched.x);
  };

  const hull = (q: d.v3f) => {
    'use gpu';
    const along = q.z / BOAT.half;
    const sheer = 0.018 * along * along;
    const beam = BOAT.beam * std.sqrt(std.max(1 - along * along * std.select(0.55, 1, along > 0), 0.002));
    const deep = std.saturate((q.y - sheer + BOAT.depth) / BOAT.depth);
    const side = std.abs(q.x) - beam * (0.45 + 0.55 * std.sqrt(deep));
    return std.max(std.max(side, std.abs(q.z) - BOAT.half), std.abs(q.y - sheer + 0.02) - 0.03) * 0.6;
  };

  const sails = (q: d.v3f) => {
    'use gpu';
    const side = d.vec2f(q.z, q.y);
    const main = inTriangle(
      side,
      d.vec2f(-0.15, 0.045),
      d.vec2f(0.012, 0.045),
      d.vec2f(0.012, BOAT.mast),
    );
    const jib = inTriangle(
      side,
      d.vec2f(0.03, 0.04),
      d.vec2f(0.155, 0.03),
      d.vec2f(0.03, BOAT.mast * 0.86),
    );
    // Both sails belly to leeward
    const belly = 0.035 * std.sin(std.saturate((q.y - 0.04) / 0.32) * 3.14159);
    const cloth = std.max(std.min(main, jib), std.abs(q.x - belly) - 0.004);
    const mast = std.max(std.length(q.xz - d.vec2f(0, 0.02)) - 0.0045, std.abs(q.y - 0.18) - 0.19);
    return std.min(cloth, mast) * 0.75;
  };

  const ice = (p: d.v3f) => {
    'use gpu';
    let nearest = d.f32(9);
    for (const cube of tgpu.unroll(CUBES)) {
      let q = p - cube.at - d.vec3f(0, SEA + swellAt(cube.at.xz) * 0.7, 0);
      if (std.dot(q, q) < 0.35) {
        const turned = spin(q.xz, cube.turn);
        const leant = spin(d.vec2f(turned.x, q.y), cube.lean);
        q = d.vec3f(leant.x, leant.y, turned.y);
        // Melting has rounded the faces and left them uneven
        const melt = noise.at(q * 0.42 + cube.at).xyz - 0.5;
        nearest = std.min(
          nearest,
          sdRoundedBox3d(q + melt * 0.085, cube.half, 0.035) * 0.85,
        );
      } else {
        nearest = std.min(nearest, std.length(q) - 0.36);
      }
    }
    return nearest;
  };

  const olive = (p: d.v3f) => {
    'use gpu';
    return sdSphere(p - OLIVE_SPOT - d.vec3f(0, world.$.olive, 0), OLIVE_SIZE);
  };

  const boat = (p: d.v3f) => {
    'use gpu';
    const middle = p - world.$.boat.xyz - d.vec3f(0, 0.15, 0);
    const far = std.length(middle) - 0.27;
    if (far > 0.05) {
      return d.vec2f(far, far);
    }
    const q = aboard(p);
    return d.vec2f(hull(q), sails(q));
  };

  /** Distance to the nearest thing, and which it is. */
  const nearest = (p: d.v3f) => {
    'use gpu';
    const ship = boat(p);
    let found = d.vec2f(ice(p), ICE);
    if (ship.x < found.x) {
      found = d.vec2f(ship.x, HULL);
    }
    if (ship.y < found.x) {
      found = d.vec2f(ship.y, SAIL);
    }
    const moon = olive(p);
    if (moon < found.x) {
      found = d.vec2f(moon, OLIVE);
    }
    return found;
  };

  const distance = (p: d.v3f) => {
    'use gpu';
    return nearest(p).x;
  };

  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = 0.0025;
    const a = d.vec3f(1, -1, -1);
    const b = d.vec3f(-1, -1, 1);
    const c = d.vec3f(-1, 1, -1);
    const f = d.vec3f(1, 1, 1);
    return std.normalize(
      a * distance(p + a * e) +
        b * distance(p + b * e) +
        c * distance(p + c * e) +
        f * distance(p + f * e),
    );
  };

  /** The liqueur's normal, with ripples too small to move the boat. */
  const seaNormal = (at: d.v2f) => {
    'use gpu';
    const e = 0.01;
    const here = swellAt(at);
    const dx = (swellAt(at + d.vec2f(e, 0)) - here) / e;
    const dz = (swellAt(at + d.vec2f(0, e)) - here) / e;
    const t = world.$.time;
    const fine =
      noise.at(d.vec3f(at.x * 0.9, t * 0.045, at.y * 1.5 + t * 0.01)).xy +
      noise.at(d.vec3f(at.x * 2.3 + t * 0.02, t * 0.08 + 0.4, at.y * 3.1)).xy * 0.6;
    const chop = (fine - 0.8) * (0.14 * (0.6 + 0.4 * world.$.swell));
    return std.normalize(d.vec3f(-dx * 0.8 - chop.x, 1, -dz * 0.8 - chop.y));
  };

  return { swellAt, nearest, distance, normalAt, seaNormal, ice };
}
export type Things = ReturnType<typeof createThings>;

// What the cloth touches: the house, the phone and the wall as one distance, and the invisible
// body under the sheet as cones with round ends

import { sdBox3d } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { HOUSE, PHONE, WALL } from './layout.ts';

/** Two spheres and the skin stretched round them, as centre and radius. No radius, no solid. */
export const Cone = d.struct({ a: d.vec4f, b: d.vec4f });

/** Head, body and two arms. */
export const CONES = 4;

/** Where the scenery stands for this picture. */
export const Scenery = d.struct({ ground: d.f32, top: d.f32 });

const { x: STACK_X, z: STACK_Z, half: STACK, top: STACK_TOP } = HOUSE.chimney;
const [WALL_X, WALL_Z, WALL_H] = HOUSE.walls;
const [ROOF_X, ROOF_Z, ROOF_Y] = HOUSE.roof;
/** The roof's slope as a unit normal, up and out. */
const SLOPE = Math.hypot(HOUSE.rise, ROOF_Z);
const PITCH = d.vec2f(HOUSE.rise / SLOPE, ROOF_Z / SLOPE);

/** Distance to the house, from a point in its own space. */
export const houseAt = (p: d.v3f) => {
  'use gpu';
  const walls = sdBox3d(p - d.vec3f(0, WALL_H / 2, 0), d.vec3f(WALL_X, WALL_H / 2, WALL_Z));
  // A prism: two slopes meet at a ridge along x, cut level at the eaves and upright at the gables
  const slope = std.dot(d.vec2f(std.abs(p.z), p.y - ROOF_Y - HOUSE.rise), PITCH);
  const roof = std.max(slope, ROOF_Y - p.y, std.abs(p.x) - ROOF_X);
  const chimney = sdBox3d(
    p - d.vec3f(STACK_X, STACK_TOP / 2, STACK_Z),
    d.vec3f(STACK, STACK_TOP / 2, STACK),
  );
  return std.min(walls, roof, chimney);
};

/** Whether a point is over the house or its hill, however far out of the phone. */
export const overHouse = (p: d.v3f, place: d.Infer<typeof Scenery>) => {
  'use gpu';
  const off = std.abs(p.xy - d.vec2f(HOUSE.x, place.ground + 0.9));
  return off.x < 1.75 && off.y < 1.7;
};

/** Distance to everything that stands still, with the house or without. */
export const sceneryAt = (p: d.v3f, place: d.Infer<typeof Scenery>, housed: boolean) => {
  'use gpu';
  let house = houseAt(p - d.vec3f(HOUSE.x, place.ground, HOUSE.z));
  let hill =
    std.length((p - d.vec3f(HOUSE.x, place.ground - 0.3, HOUSE.z)) / d.vec3f(1.7, 0.42, 1)) - 1;
  if (!housed) {
    house = 1e3;
    hill = 1e3;
  }
  const half = (place.top + 4) / 2;
  const phone = sdBox3d(
    p - d.vec3f(0, place.top - half, -PHONE.thick / 2),
    d.vec3f(PHONE.half, half, PHONE.thick / 2),
  );
  return std.min(house, hill * 0.42, phone, p.z - WALL);
};

/** The way out of what stands still, as a unit vector. */
export const slopeAt = (p: d.v3f, place: d.Infer<typeof Scenery>, housed: boolean) => {
  'use gpu';
  const k = d.vec2f(1, -1);
  const e = d.f32(0.01);
  return std.normalize(
    k.xyy * sceneryAt(p + k.xyy * e, place, housed) +
      k.yyx * sceneryAt(p + k.yyx * e, place, housed) +
      k.yxy * sceneryAt(p + k.yxy * e, place, housed) +
      k.xxx * sceneryAt(p + k.xxx * e, place, housed),
  );
};

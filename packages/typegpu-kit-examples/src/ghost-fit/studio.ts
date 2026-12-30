// The photograph's studio and the page round it: one floor runs from the paper roll in the picture
// out on to the page, and takes the shadow on both sides of the picture's edge

import { cameras, passes, shading } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

/** Metres behind the wearer the paper roll stands, and the radius it curves up with. */
const WALL = 1.7;
const CURVE = 0.9;

export const Studio = d
  .struct({
    /** The photograph on the surface: left, top, right and bottom, from 0 to 1. */
    photo: d.vec4f,
    /** The paper roll's colour, and the page's. */
    paper: d.vec3f,
    page: d.vec3f,
    /** How much of the shadow falls on the page: none while everything is in the photograph. */
    out: d.f32,
  })
  .$name('Studio');

export const studio = tgpu.accessor(Studio);

/** A soft light of half-width `size` in the way `to`, blurred by `rough`. */
const box = (way: d.v3f, to: d.v3f, size: number, rough: number) => {
  'use gpu';
  const off = std.acos(std.clamp(std.dot(way, to), -1, 1));
  return 1 - std.smoothstep(size - rough * 0.6, size + rough * 0.75, off);
};

/** The studio's lamps as a satin mirrors them: a large window, a strip behind and the ceiling. */
export const softboxes = (way: d.v3f, rough: number) => {
  'use gpu';
  const window = box(way, d.vec3f(-0.62, 0.42, 0.66), 0.46, rough) * 1.5;
  const strip = box(way, d.vec3f(0.94, 0.2, 0.28), 0.24, rough) * 1.25;
  const ceiling = box(way, d.vec3f(0.1, 0.98, 0.1), 0.45, rough) * 0.7;
  const floor = std.saturate(-way.y) * 0.24;
  return (
    d.vec3f(1, 0.97, 0.93) * (window + ceiling) +
    d.vec3f(0.9, 0.95, 1) * strip +
    std.mix(studio.$.paper, d.vec3f(1), 0.3) * floor +
    0.05
  );
};

/** Soft light on a surface facing `normal`: the room's, and the paper's colour from below. */
export const bounce = (normal: d.v3f) => {
  'use gpu';
  const up = normal.y * 0.5 + 0.5;
  const window = std.saturate(std.dot(normal, d.vec3f(-0.62, 0.42, 0.66)) * 0.5 + 0.5);
  const strip = std.saturate(std.dot(normal, d.vec3f(0.86, 0.1, -0.5)));
  const room = std.mix(d.vec3f(0.13), d.vec3f(0.27, 0.275, 0.29), up);
  return (
    room * 0.8 +
    studio.$.paper * ((1 - up) * 0.26) +
    d.vec3f(1, 0.97, 0.93) * (window * window * 0.17) +
    d.vec3f(0.92, 0.96, 1) * (strip * strip * 0.6)
  );
};

/** Where a ray meets the paper roll: the floor, the curve or the wall. */
const roll = (from: d.v3f, way: d.v3f) => {
  'use gpu';
  const down = std.select(d.f32(1e4), -from.y / way.y, way.y < -1e-4);
  const floor = from + way * down;
  if (floor.z > CURVE - WALL) return floor;
  const centre = d.vec2f(CURVE - WALL, CURVE);
  const o = d.vec2f(from.z, from.y) - centre;
  const v = d.vec2f(way.z, way.y);
  const a = std.dot(v, v);
  const b = std.dot(o, v);
  const far = (std.sqrt(std.max(b * b - a * (std.dot(o, o) - CURVE * CURVE), 0)) - b) / a;
  const bend = from + way * far;
  if (bend.y < CURVE) return bend;
  return from + way * ((-WALL - from.z) / way.z);
};

export function createStudio(root: TgpuRoot) {
  const settings = root.createUniform(Studio);

  const backdrop = passes.drawing({
    ...passes.fullScreen,
    label: 'photograph and page',
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
    only: 'color',
    pixelOf: ({ uv }) => {
      'use gpu';
      const photo = studio.$.photo;
      const paper = studio.$.paper;
      const ndc = d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2);
      const ray = cameras.rayOf(cameras.current.$, ndc);
      const inside = uv.x > photo.x && uv.x < photo.z && uv.y > photo.y && uv.y < photo.w;
      const floorAt =
        ray.origin + ray.direction * (-ray.origin.y / std.min(ray.direction.y, -1e-4));

      if (inside) {
        const at = roll(ray.origin, ray.direction);
        const wall = std.saturate((at.y + 0.02) / CURVE);
        const normal = std.normalize(d.vec3f(0, 1 - wall, wall + 0.01));
        const share = shading.sunShare(shading.pointAt(at, normal));
        // Light pools on the roll behind the wearer and falls off toward its edges
        const pool = std.exp(
          -std.dot(at.xy - d.vec2f(-0.25, 1.35), at.xy - d.vec2f(-0.25, 1.35)) * 0.28,
        );
        const lit = 0.74 + 0.36 * pool * wall + 0.2 * (1 - wall);
        const shadow = std.mix(paper * 0.42 + 0.2, d.vec3f(1), share);
        return d.vec4f(paper * lit * shadow, 1);
      }
      // The page is flat white but for the shadow on its floor
      const onFloor = ray.direction.y < -1e-3 && floorAt.z > -WALL && floorAt.z < 3;
      const share = shading.sunShare(shading.pointAt(floorAt, d.vec3f(0, 1, 0)));
      const fade =
        std.smoothstep(-WALL, -WALL + 0.8, floorAt.z) * std.select(d.f32(0), studio.$.out, onFloor);
      const shadow = std.mix(d.vec3f(1), d.vec3f(0.66, 0.65, 0.68), (1 - share) * fade);
      return d.vec4f(studio.$.page * shadow, 1);
    },
  });

  return { settings, backdrop };
}

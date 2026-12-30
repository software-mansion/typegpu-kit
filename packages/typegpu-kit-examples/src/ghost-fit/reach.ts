// What of the wearer the pointer is over: the body posed on the CPU, and roughly the cloth round it

import type { cameras } from '@typegpu/kit';
import { vec3, type Vec3 } from 'math';
import { CONES, type Body } from './body.ts';
import { mix } from './moves.ts';

/**
 * Metres from `ray` to clothes `girth` times the body's size, with a skirt or without, and into
 * `at` the point of the ray nearest them.
 */
export function nearest(
  at: Vec3,
  body: Body,
  ray: cameras.CpuRay<Vec3>,
  girth: number,
  skirt: boolean,
) {
  let best = 1e3;
  const point = vec3.create();
  const start = vec3.create();
  const end = vec3.create();
  const on = vec3.create();
  const test = (radius: number) => {
    const reach = vec3.dot(vec3.sub(on, point, ray.origin), ray.direction);
    vec3.scaleAndAdd(on, ray.origin, ray.direction, reach);
    const gap = vec3.distance(on, point) - radius * girth;
    if (gap >= best) return;
    best = gap;
    vec3.copy(at, on);
  };
  for (const { bone, a, b, ra, rb } of CONES) {
    if (bone.startsWith('foot')) continue;
    body.at(bone, a, start);
    body.at(bone, b, end);
    for (let k = 0; k <= 4; k++) {
      vec3.lerp(point, start, end, k / 4);
      test(mix(ra, rb, k / 4));
    }
  }
  if (!skirt) return best;
  body.at('pelvis', [0, 1, 0], start);
  for (let k = 0; k <= 6; k++) {
    vec3.set(point, start[0], mix(1, 0.3, k / 6), start[2]);
    test(mix(0.14, 0.32, k / 6));
  }
  return best;
}

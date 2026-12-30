import { instances, shading, type MeshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import { HERE, poseOf } from './bodies.ts';
import type { Meetings } from './meetings.ts';
import { duckMesh, ringMesh } from './toys.ts';
import type { Water } from './water.ts';
import { DUCK, INKS } from './week.ts';

/** Draws the bath toys: the ring somebody lounges in, and the duck a meeting comes back as. */
export function createBath(
  root: TgpuRoot,
  {
    pool,
    meetings,
    water,
    lounger,
  }: {
    readonly pool: MeshPool;
    readonly meetings: Meetings;
    readonly water: Water;
    /** Where the lounger is, and in w how much of the ring there is. */
    readonly lounger: () => d.v4f;
  },
) {
  const Ring = instances.define('Ring', {
    place: () => {
      'use gpu';
      const it = lounger();
      const bob = std.sin(water.weather.$.seconds * 1.7) * 0.05;
      return instances.Placement({
        rotation: poseOf(0, d.vec2f(bob, 0)),
        position: it.xyz + d.vec3f(0, 0.13, 0),
        scale: d.vec3f(it.w * 1.25),
      });
    },
    deform: (vertex) => {
      'use gpu';
      const kept = meshes.Vertex(vertex);
      kept.uv = vertex.position.xz;
      return kept;
    },
    material: (pixel, base) => {
      'use gpu';
      const made = shading.Material(base);
      const at = pixel.point.uv;
      const stripe = std.step(0, std.sin(std.atan2(at.y, at.x) * 4));
      made.color = std.mix(d.vec3f(INKS.tomato), d.vec3f(0.95), stripe);
      made.roughness = 0.25;
      return made;
    },
  });
  const rings = instances.create(root, pool, { kind: Ring, capacity: 1 });
  rings.add(pool.add(ringMesh(root)));

  const Duck = instances.define('Duck', {
    place: () => {
      'use gpu';
      const body = meetings.bodyOf(DUCK);
      const plan = meetings.planOf(DUCK);
      const pose = poseOf(body.yaw, body.lean);
      const top = plan.height * (1 + body.squash);
      const grown = meetings.quacks.$ * body.scale;
      return instances.Placement({
        rotation: pose,
        position: body.at + instances.rotate(pose, d.vec3f(0.19, top - 0.03, 0.13)),
        scale: d.vec3f(0.8 + body.squash * 0.5) * std.select(grown, d.f32(0), body.life !== HERE),
      });
    },
    material: (pixel, base) => {
      'use gpu';
      const made = shading.Material(base);
      const part = std.round(pixel.point.uv.x);
      made.color = d.vec3f(INKS.banana);
      made.roughness = 0.28;
      if (part === 1) {
        made.color = d.vec3f(0.95, 0.25, 0.03);
      } else if (part === 2) {
        made.color = d.vec3f(0.01);
        made.roughness = 0.1;
      }
      return made;
    },
  });
  const ducks = instances.create(root, pool, { kind: Duck, capacity: 1 });
  ducks.add(pool.add(duckMesh(root)));

  return [rings.renderer(), ducks.renderer()];
}

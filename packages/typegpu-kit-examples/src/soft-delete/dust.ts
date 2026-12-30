import { srgbToLinear } from '@typegpu/color';
import { cameras, passes, pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import type { Fleet } from './canopy.ts';
import { BIN, heightAt } from './ground.ts';
import { hazed, SKYLIGHT, SUN, SUNLIGHT } from './light.ts';

/** Puffs a landing throws up, and the seconds they last. */
const PUFFS = 40;
const LASTS = 2.2;
const EARTH = srgbToLinear(d.vec3f(0.74, 0.66, 0.5));

const Puff = d.struct({ position: d.vec4f, across: d.vec2f, world: d.vec3f, alpha: d.f32 });

/** Dust and cut grass where a file lands, more of it for a heavy one. */
export function createDust(fleet: Fleet) {
  const body = fleet.bodies.as('readonly');
  const order = fleet.orders.as('readonly');
  return passes.drawing({
    label: 'dust',
    Vertex: Puff,
    blend: pipelines.blend.over,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const file = std.intdiv(instanceIndex, d.u32(PUFFS));
      const puff = instanceIndex % PUFFS;
      const view = cameras.current.$;
      const corner = d.vec2f(d.f32(vertexIndex & 1) * 2 - 1, d.f32(vertexIndex >>> 1) * 2 - 1);
      const age = body.$[file].landed / LASTS;
      const foot = body.$[file].at[2];
      const inBin = std.length(foot.xz - d.vec2f(BIN.x, BIN.z)) < BIN.rim;
      if (age <= 0 || age >= 1 || inBin) return Puff();
      randf.seed2(d.vec2f(d.f32(file), d.f32(puff)));
      const heavy = std.sqrt(order.$[file].mass) - 0.35;
      const turn = (d.f32(puff) + randf.sample()) * ((Math.PI * 2) / PUFFS);
      const burst = 1 - std.exp(-age * 4.5);
      // Thrown out in a ring, so that what fell stays in sight
      const reach = (0.5 + (1.5 + 1.5 * randf.sample()) * burst) * heavy * 1.7;
      const x = foot.x + std.cos(turn) * reach;
      const z = foot.z + std.sin(turn) * reach;
      const lift = (0.15 + 0.7 * randf.sample() * burst) * heavy;
      const world = d.vec3f(x, heightAt(x, z) + lift, z);
      const size = (0.45 + 0.9 * burst) * heavy * (0.6 + 0.6 * randf.sample());
      const at = world + (view.right * corner.x + view.up * corner.y) * size;
      return Puff({
        position: cameras.toClip(at),
        across: corner,
        world: at,
        alpha:
          (1 - age) * (1 - age) * std.smoothstep(0, 0.07, age) * std.min(0.16 + heavy * 0.08, 0.34),
      });
    },
    pixelOf: ({ across, world, alpha }) => {
      'use gpu';
      const eye = cameras.current.$.position;
      const far = std.dot(across, across);
      const cover = std.saturate(1 - far) * std.saturate(1 - far) * alpha;
      const side = std.dot(
        cameras.current.$.right * across.x + cameras.current.$.up * across.y,
        SUN,
      );
      const color = EARTH * (SUNLIGHT * (0.45 + 0.35 * side) + SKYLIGHT * 0.6);
      return d.vec4f(hazed(color, world, eye) * cover, cover);
    },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, fleet.files * PUFFS),
  });
}

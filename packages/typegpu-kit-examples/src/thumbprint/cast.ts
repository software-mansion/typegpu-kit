// Who lives on each new print, placed on its ridges by the GPU, and the boats that ride its flood

import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { DayLight } from './day.ts';
import { CORE, floorAt, insideOval, PERIOD, SIZE, uvOf } from './grid.ts';
import type { Model } from './models.ts';
import type { Print } from './print.ts';
import type { LandSurface } from './surface.ts';
import { builtAt } from './water.ts';

/** How many of each, and how tall one unit of its model stands. */
export const CAST = {
  tree: { count: 6400, scale: 0.041 },
  cypress: { count: 2000, scale: 0.045 },
  house: { count: 640, scale: 0.04 },
  sheep: { count: 700, scale: 0.015 },
  boat: { count: 44, scale: 0.068 },
  lighthouse: { count: 1, scale: 0.2 },
} as const satisfies Record<Model, { count: number; scale: number }>;
export const LAMPS = 15000;
export const names = Object.keys(CAST) as Model[];
export const firsts = Object.fromEntries(
  names.map((name, i) => [name, names.slice(0, i).reduce((sum, n) => sum + CAST[n].count, 0)]),
) as Record<Model, number>;
export const CASTED = names.reduce((sum, name) => sum + CAST[name].count, 0);
const TOTAL = CASTED + LAMPS;

/** A thing on the land: its foot with its scale in w; its turn, heel, tint, and 1 once it floats. */
export const Prop = d.struct({ foot: d.vec4f, pose: d.vec4f });
const Boat = d.struct({ at: d.vec2f, going: d.vec2f });

export function createCast(
  root: TgpuRoot,
  { print, surface, day }: { print: Print; surface: LandSurface; day: DayLight },
) {
  const props = root.createBuffer(d.arrayOf(Prop, TOTAL)).$usage('storage');
  const placed = props.as('mutable');
  const seen = props.as('readonly');
  const boats = root.createMutable(d.arrayOf(Boat, CAST.boat.count));
  /** Where each boat was, for the others to keep clear of. */
  const berths = root.createMutable(d.arrayOf(d.vec2f, CAST.boat.count));
  const seed = root.createUniform(d.f32);
  const pace = root.createUniform(d.f32);
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const ridgeAt = (p: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(print.ridges.$, linear.$, uvOf(p), 0);
  };
  const upRidge = (p: d.v2f) => {
    'use gpu';
    const e = 0.035;
    return d.vec2f(
      ridgeAt(p + d.vec2f(e, 0)).x - ridgeAt(p - d.vec2f(e, 0)).x,
      ridgeAt(p + d.vec2f(0, e)).x - ridgeAt(p - d.vec2f(0, e)).x,
    );
  };

  const place = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= TOTAL) {
        return;
      }
      randf.seed2(d.vec2f(d.f32(i), seed.$));
      const isBoat = i >= firsts.boat && i < firsts.lighthouse;
      if (isBoat) {
        const k = i - firsts.boat;
        const x = ((d.f32(k) + randf.sample()) / CAST.boat.count - 0.5) * 3.6;
        const reach = 1 - (std.abs(x) / 3.35) ** 2.3;
        boats.$[k] = Boat({
          at: d.vec2f(x, 4.4 * std.pow(reach, 1 / 2.3) - 0.17 + randf.sample() * 0.05),
          going: d.vec2f(0, -0.01),
        });
        placed.$[i] = Prop({ foot: d.vec4f(), pose: d.vec4f() });
        return;
      }
      if (i === firsts.lighthouse) {
        placed.$[i] = Prop({
          foot: d.vec4f(CORE.x, surface.shapeAt(CORE).x, CORE.y, CAST.lighthouse.scale),
          pose: d.vec4f(0, 0, 0.5, 0),
        });
        return;
      }
      let p = (d.vec2f(randf.sample(), randf.sample()) - 0.5) * SIZE;
      let scale = d.f32(CAST.tree.scale);
      let climbs = d.i32(1);
      let turn = randf.sample() * Math.PI * 2;
      let wander = d.f32(0.12);
      const wood =
        std.sin(p.x * 3.1 + seed.$) * std.sin(p.y * 2.7 - seed.$ * 2) + randf.sample() - 0.5;
      if (i >= CASTED) {
        scale = 1;
        climbs = 30;
        wander = 0.008;
      } else if (i >= firsts.sheep) {
        scale = CAST.sheep.scale;
        climbs = 4;
      } else if (i >= firsts.house) {
        scale = CAST.house.scale * (0.85 + randf.sample() * 0.4);
        climbs = 8;
        wander = 0.05;
      } else if (i >= firsts.cypress) {
        scale = CAST.cypress.scale * (0.7 + randf.sample() * 0.7);
        climbs = 9;
        wander = 0.02;
      } else {
        scale *= (0.6 + randf.sample() * 0.7) * std.smoothstep(-0.35, 0.1, wood);
      }
      for (let k = 0; k < climbs; k++) {
        p += upRidge(p) * 0.045;
      }
      p += (d.vec2f(randf.sample(), randf.sample()) - 0.5) * 2 * wander;
      const ridge = ridgeAt(p);
      if (i >= firsts.house && i < firsts.sheep) {
        // Houses face along their ridge
        turn =
          std.atan2(ridge.z, ridge.y) * 0.5 +
          std.select(d.f32(0), Math.PI / 2, randf.sample() > 0.3);
      }
      const shape = surface.shapeAt(p);
      const housed = i >= firsts.house && i < firsts.sheep;
      const slope =
        std.length(
          d.vec2f(
            surface.shapeAt(p + d.vec2f(0.03, 0)).x - surface.shapeAt(p - d.vec2f(0.03, 0)).x,
            surface.shapeAt(p + d.vec2f(0, 0.03)).x - surface.shapeAt(p - d.vec2f(0, 0.03)).x,
          ),
        ) / 0.06;
      const fits =
        insideOval(p) > 0.12 &&
        shape.x - floorAt(p) > 0.24 &&
        slope < std.select(d.f32(0.95), 0.45, housed) &&
        std.distance(p, CORE) > PERIOD * 0.5 &&
        (i >= CASTED || builtAt(p) < 0.5);
      placed.$[i] = Prop({
        foot: d.vec4f(p.x, shape.x, p.y, scale * std.select(d.f32(0), d.f32(1), fits)),
        pose: d.vec4f(turn, 0, randf.sample(), 0),
      });
    }),
  });

  const moor = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [CAST.boat.count],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      berths.$[gid.x] = d.vec2f(boats.$[gid.x].at);
    }),
  });

  /** Carries the boats on the flow, keeps them off the banks, and leaves them where it runs dry. */
  const sail = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [16],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= CAST.boat.count) {
        return;
      }
      const boat = Boat(boats.$[i]);
      const here = surface.shapeAt(boat.at);
      const depth = here.y - here.x;
      let pose = d.vec4f(placed.$[firsts.boat + i].pose);
      const e = 0.07;
      const right = surface.shapeAt(boat.at + d.vec2f(e, 0));
      const left = surface.shapeAt(boat.at - d.vec2f(e, 0));
      const down = surface.shapeAt(boat.at + d.vec2f(0, e));
      const upper = surface.shapeAt(boat.at - d.vec2f(0, e));
      const deeper = d.vec2f(
        right.y - right.x - left.y + left.x,
        down.y - down.x - upper.y + upper.x,
      );
      if (depth > 0.02) {
        pose.w = 1;
        const home =
          std.normalize(CORE - boat.at) *
          std.smoothstep(0.3, 0.6, std.distance(CORE, boat.at)) *
          std.step(0.55, std.fract(d.f32(i) * 0.38));
        let apart = d.vec2f();
        for (let k = d.u32(0); k < CAST.boat.count; k++) {
          const to = boat.at - berths.$[k];
          const near = std.length(to);
          if (k !== i && near < 0.16) {
            apart += (to / std.max(near, 0.001)) * (0.16 - near);
          }
        }
        const wish =
          here.zw * 1.05 +
          home * (0.08 + 0.14 * std.fract(d.f32(i) * 0.755)) +
          std.clamp(deeper * 3, d.vec2f(-0.7), d.vec2f(0.7)) +
          apart * 6;
        boat.going = std.mix(boat.going, wish, 1 - std.exp(-pace.$ * 5));
        boat.at += boat.going * pace.$;
        const speed = std.length(boat.going);
        if (speed > 0.05) {
          const aim = std.atan2(boat.going.x, boat.going.y);
          const turn = std.fract((aim - pose.x) / (Math.PI * 2) + 0.5) - 0.5;
          pose.x += turn * Math.PI * 2 * (1 - std.exp(-pace.$ * 6));
        }
        const swell = std.sin(day.uniform.$.time * 3 + d.f32(i) * 1.7) * 0.07;
        pose.y = std.mix(pose.y, std.clamp(speed * 0.22, 0, 0.3) + swell, 1 - std.exp(-pace.$ * 4));
      } else {
        // Aground, she slides back to the water, or heels over on her side where there is none
        boat.going = std.clamp(deeper * 8, d.vec2f(-0.6), d.vec2f(0.6));
        boat.at += boat.going * pace.$;
        pose.y = std.mix(
          pose.y,
          0.75 * std.sign(std.sin(d.f32(i) * 2.4) + 0.01),
          1 - std.exp(-pace.$ * 5),
        );
      }
      boats.$[i] = Boat(boat);
      const after = surface.shapeAt(boat.at);
      placed.$[firsts.boat + i] = Prop({
        foot: d.vec4f(
          boat.at.x,
          std.max(after.x, after.y),
          boat.at.y,
          pose.w * CAST.boat.scale * (0.85 + 0.35 * std.fract(d.f32(i) * 0.618)),
        ),
        pose,
      });
    }),
  });

  return {
    /** Everyone, for vertices. */
    seen,
    /** Sets everything on a newly laid print. */
    place(pass: TgpuComputePass, its: number) {
      seed.write(its);
      place.with(pass).dispatchWorkgroups(Math.ceil(TOTAL / 64));
    },
    record(pass: TgpuComputePass, dt: number) {
      pace.write(dt);
      moor.with(pass).dispatchWorkgroups(1);
      sail.with(pass).dispatchWorkgroups(Math.ceil(CAST.boat.count / 16));
    },
  };
}
export type Cast = ReturnType<typeof createCast>;

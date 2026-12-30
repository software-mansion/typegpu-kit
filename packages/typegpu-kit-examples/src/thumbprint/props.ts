// Woods, farms, flocks, lamps and boats: placed on each new print by the GPU, and drawn small

import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { DayLight } from './day.ts';
import { cornerOf, CORE, floorAt, insideOval, PERIOD, SIZE, uvOf } from './grid.ts';
import { buildModels, Corner, LANTERN, type Model, STUFF } from './models.ts';
import type { Print } from './print.ts';
import type { LandSurface } from './surface.ts';
import { LAMP } from './terrain.ts';

/** How many of each, and how tall one unit of its model stands. */
const CAST = {
  tree: { count: 6400, scale: 0.041 },
  cypress: { count: 2000, scale: 0.045 },
  house: { count: 900, scale: 0.04 },
  sheep: { count: 700, scale: 0.015 },
  boat: { count: 44, scale: 0.068 },
  lighthouse: { count: 1, scale: 0.2 },
} as const satisfies Record<Model, { count: number; scale: number }>;
const LAMPS = 5200;
const names = Object.keys(CAST) as Model[];
const firsts = Object.fromEntries(
  names.map((name, i) => [name, names.slice(0, i).reduce((sum, n) => sum + CAST[n].count, 0)]),
) as Record<Model, number>;
const CASTED = names.reduce((sum, name) => sum + CAST[name].count, 0);
const TOTAL = CASTED + LAMPS;

const COLORS = (() => {
  const colors: d.v3f[] = [];
  const paint = (stuff: number, r: number, g: number, b: number) => {
    colors[stuff] = d.vec3f(r, g, b);
  };
  paint(STUFF.leaf, 0.09, 0.2, 0.03);
  paint(STUFF.cypress, 0.03, 0.1, 0.035);
  paint(STUFF.trunk, 0.2, 0.11, 0.06);
  paint(STUFF.wall, 0.86, 0.78, 0.66);
  paint(STUFF.roof, 0.72, 0.13, 0.05);
  paint(STUFF.window, 0.05, 0.07, 0.09);
  paint(STUFF.wool, 0.92, 0.9, 0.84);
  paint(STUFF.dark, 0.03, 0.025, 0.02);
  paint(STUFF.hull, 0.75, 0.08, 0.04);
  paint(STUFF.sail, 0.98, 0.95, 0.88);
  paint(STUFF.red, 0.8, 0.05, 0.03);
  paint(STUFF.lantern, 1, 0.8, 0.45);
  paint(STUFF.deck, 0.6, 0.36, 0.17);
  return tgpu.const(d.arrayOf(d.vec3f, colors.length), colors);
})();

/** A thing on the land: its foot with its scale in w; its turn, heel, tint, and 1 once it floats. */
const Prop = d.struct({ foot: d.vec4f, pose: d.vec4f });
const Boat = d.struct({ at: d.vec2f, going: d.vec2f });

const Body = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  color: d.vec3f,
  glow: d.f32,
  foot: d.vec2f,
});
const Card = d.struct({ position: d.vec4f, uv: d.vec2f, light: d.f32 });

export function createProps(
  root: TgpuRoot,
  { print, surface, day }: { print: Print; surface: LandSurface; day: DayLight },
) {
  const models = buildModels();
  const corners = root.createReadonly(d.arrayOf(Corner, models.corners.length), models.corners);
  const props = root.createBuffer(d.arrayOf(Prop, TOTAL)).$usage('storage');
  const placed = props.as('mutable');
  const seen = props.as('readonly');
  const boats = root.createMutable(d.arrayOf(Boat, CAST.boat.count));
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
        const x = ((d.f32(k) + 0.5) / CAST.boat.count - 0.5) * 3;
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
        slope < 0.95 &&
        std.distance(p, CORE) > PERIOD * 0.5;
      placed.$[i] = Prop({
        foot: d.vec4f(p.x, shape.x, p.y, scale * std.select(d.f32(0), d.f32(1), fits)),
        pose: d.vec4f(turn, 0, randf.sample(), 0),
      });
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
      if (depth > 0.02) {
        pose.w = 1;
      }
      if (depth > 0.02) {
        const e = 0.07;
        const right = surface.shapeAt(boat.at + d.vec2f(e, 0));
        const left = surface.shapeAt(boat.at - d.vec2f(e, 0));
        const down = surface.shapeAt(boat.at + d.vec2f(0, e));
        const upper = surface.shapeAt(boat.at - d.vec2f(0, e));
        const deeper = d.vec2f(
          right.y - right.x - left.y + left.x,
          down.y - down.x - upper.y + upper.x,
        );
        const home =
          std.normalize(CORE - boat.at) * std.smoothstep(0.3, 0.6, std.distance(CORE, boat.at));
        let apart = d.vec2f();
        for (let k = d.u32(0); k < CAST.boat.count; k++) {
          const to = boat.at - boats.$[k].at;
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
        // Aground, she heels over on her side
        boat.going = d.vec2f();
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

  /** The foot of a prop as the land stands now, with no size once its ground is dug away. */
  const footOf = (prop: d.Infer<typeof Prop>) => {
    'use gpu';
    const p = prop.foot.xz;
    const up = day.risen(p);
    const gone = std.smoothstep(
      0.14,
      0.04,
      prop.foot.y - std.mix(surface.groundAt(p), prop.foot.y, prop.pose.w),
    );
    const grown = std.smoothstep(0.35, 0.95, up);
    return d.vec4f(p.x, prop.foot.y * day.tall(p), p.y, prop.foot.w * grown * gone);
  };

  const bodies = passes.drawing({
    label: 'props',
    Vertex: Body,
    at: (vertex, instance) => {
      'use gpu';
      const corner = Corner(corners.$[vertex]);
      const prop = Prop(seen.$[instance]);
      const foot = footOf(prop);
      // Seen from high up at night, the lamps draw the glyph alone
      foot.w *= std.smoothstep(0.55, 0.15, day.uniform.$.kindled);
      const stuff = d.u32(corner.place.w);
      let spot = corner.place.xyz * foot.w;
      let normal = d.vec3f(corner.normal.xyz);
      const heel = prop.pose.y;
      const cr = std.cos(heel);
      const sr = std.sin(heel);
      spot = d.vec3f(spot.x * cr - spot.y * sr, spot.x * sr + spot.y * cr, spot.z);
      normal = d.vec3f(normal.x * cr - normal.y * sr, normal.x * sr + normal.y * cr, normal.z);
      const c = std.cos(prop.pose.x);
      const s = std.sin(prop.pose.x);
      spot = d.vec3f(spot.x * c + spot.z * s, spot.y, spot.z * c - spot.x * s);
      normal = d.vec3f(normal.x * c + normal.z * s, normal.y, normal.z * c - normal.x * s);
      const world = foot.xyz + spot;
      let color = d.vec3f(COLORS.$[stuff]);
      let glow = d.f32(0);
      if (stuff === STUFF.leaf) {
        color = std.mix(color, d.vec3f(0.2, 0.27, 0.03), prop.pose.z * prop.pose.z);
      }
      if (stuff === STUFF.hull) {
        color = std.mix(color, d.vec3f(0.03, 0.12, 0.3), std.step(0.62, prop.pose.z));
      }
      const its = day.uniform.$;
      if (stuff === STUFF.sail) {
        // Sails let the sun through
        normal = std.normalize(normal * std.sign(std.dot(normal, its.sun) + 1e-4) + its.sun);
      }
      if (stuff === STUFF.window) {
        glow = its.night * day.lit(foot.xz) * 3.2;
      }
      if (stuff === STUFF.lantern) {
        glow = 0.4 + its.beam * 14;
      }
      return Body({ position: cameras.toClip(world), world, normal, color, glow, foot: foot.xz });
    },
    pixelOf: (body) => {
      'use gpu';
      const its = day.uniform.$;
      const normal = std.normalize(body.normal);
      const light = surface.lightAt(body.foot);
      const facing = std.saturate(std.dot(normal, its.sun) * 0.85 + 0.15);
      const sky = std.mix(its.horizon, its.zenith, 0.5 + 0.5 * normal.y) * (0.45 + 0.35 * normal.y);
      const lamp = LAMP * (its.night * day.lit(body.foot) * 0.2);
      const beam = d.vec3f(1, 0.86, 0.6) * (day.beamAt(body.foot) * 1.2);
      const lit = its.sunColor * (facing * std.max(light.x, 0.12)) + sky + lamp + beam;
      return d.vec4f(body.color * lit + LAMP * body.glow, 1);
    },
    draw: (pass) => {
      for (const name of names) {
        const { first, count } = models.spans[name];
        pass.draw(count, CAST[name].count, first, firsts[name]);
      }
    },
  });

  /** Soft shadows that lie along the ground, away from the sun. */
  const shadows = passes.drawing({
    label: 'prop shadows',
    Vertex: Card,
    at: (vertex, instance) => {
      'use gpu';
      const prop = Prop(seen.$[instance]);
      const foot = footOf(prop);
      const uv = cornerOf(vertex);
      const sun = d.vec3f(day.uniform.$.sun);
      const flat = std.length(sun.xz);
      const away = (sun.xz / flat) * -1;
      const side = d.vec2f(-away.y, away.x);
      const long = std.min(flat / sun.y, 2.4) * foot.w * 0.5 + foot.w * 0.45;
      const p =
        foot.xz + away * (uv.y * long + long - foot.w * 0.45) + side * (uv.x * foot.w * 0.5);
      const shape = surface.shapeAt(p);
      const world = d.vec3f(p.x, std.max(shape.x, shape.y) * day.tall(p) + 0.006, p.y);
      // A shadow that runs over a cliff's edge would hang in the air
      const drop = std.smoothstep(0.1, 0.03, foot.y - world.y);
      const light =
        surface.lightAt(foot.xz).x * std.saturate(sun.y * 6) * (1 - day.uniform.$.night) * drop;
      return Card({ position: cameras.toClip(world), uv, light });
    },
    pixelOf: ({ uv, light }) => {
      'use gpu';
      return d.vec4f(0, 0, 0, std.smoothstep(1, 0.45, std.length(uv)) * light * 0.62);
    },
    blend: {
      color: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'zero', dstFactor: 'one' },
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
    draw: (pass) => pass.draw(6, CASTED),
  });

  /** Lamps along the crests, never smaller than a pixel, so from high up they draw the print. */
  const lamps = passes.drawing({
    label: 'lamps',
    Vertex: Card,
    at: (vertex, instance) => {
      'use gpu';
      const prop = Prop(seen.$[instance]);
      const foot = footOf(prop);
      const uv = cornerOf(vertex);
      const clip = cameras.toClip(foot.xyz + d.vec3f(0, 0.03, 0));
      const view = passes.viewport.$;
      const least = (3 * view.pixelRatio) / view.size.y;
      const size = std.max(0.05 / clip.w, least) * foot.w;
      const spread = d.vec2f((size * view.size.y) / view.size.x, size) * clip.w;
      const warmth = 0.6 + prop.pose.z * 0.8;
      const light = day.lit(foot.xz) * day.uniform.$.night * warmth;
      return Card({
        position: d.vec4f(clip.xy + uv * spread, clip.z - 0.0004 * clip.w, clip.w),
        uv,
        light,
      });
    },
    pixelOf: ({ uv, light }) => {
      'use gpu';
      const far = std.dot(uv, uv);
      const glow = std.max(0, std.exp(-far * 7) + std.exp(-far * 60) * 2 - 0.002);
      return d.vec4f(LAMP * (glow * light * 2.4), 0);
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one' },
      alpha: { srcFactor: 'zero', dstFactor: 'one' },
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
    draw: (pass) => pass.draw(6, LAMPS, 0, CASTED),
  });

  /** The lighthouse's beam, a flat fan in the haze over the water. */
  const beam = passes.drawing({
    label: 'beam',
    Vertex: Card,
    at: (vertex) => {
      'use gpu';
      const uv = cornerOf(vertex);
      const foot = footOf(Prop(seen.$[firsts.lighthouse]));
      const turn = day.uniform.$.swept - 0.72 * Math.PI * 2;
      const along = d.vec2f(std.cos(turn), std.sin(turn));
      const far = (uv.y * 0.5 + 0.5) * 4.6;
      const lantern = foot.xyz + d.vec3f(0, LANTERN * foot.w, 0);
      // It dips, to land where it lights the country
      const line = std.normalize(d.vec3f(along.x, -0.34, along.y));
      // Turned about its own line to face the eye
      const broad = std.normalize(std.cross(line, cameras.current.$.position - lantern));
      const world = lantern + line * far + broad * uv.x;
      return Card({
        position: cameras.toClip(world),
        uv,
        light: day.uniform.$.beam * (1 - day.uniform.$.kindled),
      });
    },
    pixelOf: ({ uv, light }) => {
      'use gpu';
      const far = uv.y * 0.5 + 0.5;
      // The card is as wide as the beam's far end, and the beam narrows to the lantern in it
      const across = std.exp(-((uv.x / (0.012 + far * 0.36)) ** 2));
      const fade = (1 - far) ** 1.5 * across * (0.1 / (0.06 + far));
      return d.vec4f(d.vec3f(1, 0.66, 0.3) * (fade * light * 0.36), 0);
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one' },
      alpha: { srcFactor: 'zero', dstFactor: 'one' },
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
    draw: (pass) => pass.draw(6),
  });

  return {
    drawings: [shadows, bodies, lamps, beam],
    /** Sets everything on a newly laid print. */
    place(pass: TgpuComputePass, its: number) {
      seed.write(its);
      place.with(pass).dispatchWorkgroups(Math.ceil(TOTAL / 64));
    },
    record(pass: TgpuComputePass, dt: number) {
      pace.write(dt);
      sail.with(pass).dispatchWorkgroups(Math.ceil(CAST.boat.count / 16));
    },
  };
}

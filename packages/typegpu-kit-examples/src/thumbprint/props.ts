// Woods, farms, flocks, lamps and boats, drawn small, with their shadows and the lighthouse's beam

import { cameras, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { type Cast, CAST, CASTED, firsts, LAMPS, names, Prop } from './cast.ts';
import type { DayLight } from './day.ts';
import { CORE, cornerOf } from './grid.ts';
import { buildModels, Corner, LANTERN, STUFF } from './models.ts';
import type { LandSurface } from './surface.ts';
import { LAMP } from './terrain.ts';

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

/** How far the lighthouse's beam shows, and how it dips. */
const BEAM = { reach: 2.2, dip: 0.2 };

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
  { cast, surface, day }: { cast: Cast; surface: LandSurface; day: DayLight },
) {
  const models = buildModels();
  const corners = root.createReadonly(d.arrayOf(Corner, models.corners.length), models.corners);
  const { seen } = cast;
  let [shown, lamplit, beaming] = [true, false, false];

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
      const beam = d.vec3f(1, 0.72, 0.4) * (day.beamAt(body.foot) * 1.2);
      const lit = its.sunColor * (facing * std.max(light.x, 0.12)) + sky + lamp + beam;
      return d.vec4f(body.color * lit + LAMP * body.glow, 1);
    },
    draw: (pass) => {
      if (!shown) return;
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
    draw: (pass) => {
      if (shown) pass.draw(6, CASTED);
    },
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
      const size = std.max(0.038 / clip.w, least) * foot.w;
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
    draw: (pass) => {
      if (shown && lamplit) pass.draw(6, LAMPS, 0, CASTED);
    },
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
      const far = (uv.y * 0.5 + 0.5) * BEAM.reach;
      const lantern = foot.xyz + d.vec3f(0, LANTERN * foot.w, 0);
      // It dips towards the country, and ends before it would cut into it
      const line = std.normalize(d.vec3f(along.x, -BEAM.dip, along.y));
      // Turned about its own line to face the eye
      const broad = std.normalize(std.cross(line, cameras.current.$.position - lantern));
      const world = lantern + line * far + broad * uv.x;
      return Card({
        position: cameras.toClip(world),
        uv,
        light: day.uniform.$.beam * (1 - day.kindled(CORE)),
      });
    },
    pixelOf: ({ uv, light }) => {
      'use gpu';
      const far = uv.y * 0.5 + 0.5;
      // The card is as wide as the beam's far end, and the beam narrows to the lantern in it
      const across = std.exp(-((uv.x / (0.012 + far * 0.17)) ** 2));
      const fade = (1 - far * far) ** 2 * across * (0.13 / (0.09 + far * 0.45));
      return d.vec4f(d.vec3f(1, 0.66, 0.3) * (fade * light), 0);
    },
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one' },
      alpha: { srcFactor: 'zero', dstFactor: 'one' },
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
    draw: (pass) => {
      if (shown && beaming) pass.draw(6);
    },
  });

  return {
    drawings: [shadows, bodies, lamps, beam],
    /** Whether any of it stands on the land, which it does not while the glyph lies flat. */
    show(value: boolean) {
      shown = value;
    },
    /** Whether the lamps and the beam are on. */
    light(street: boolean, house: boolean) {
      [lamplit, beaming] = [street, house];
    },
  };
}

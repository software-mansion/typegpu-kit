// The donut, marched as one distance field: the dough, the film of icing over it, the stream that
// lands on it, the bites out of it, and the planet it becomes on the way

import { cameras, passes } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { RING, type Icing } from './icing.ts';
import { painted } from './stage.ts';

/** The most bites a donut takes. */
export const BITES = 8;
const STEPS = 72;
/** How far icing and dough reach from the centre. */
const REACH = 1.85;
/** World height of the counter the shadow falls on. */
export const COUNTER = -0.95;

/** Where the donut is and what has happened to it. */
export const Body = d.struct({
  /** Its own axes in the world. */
  right: d.vec3f,
  up: d.vec3f,
  ahead: d.vec3f,
  centre: d.vec3f,
  scale: d.f32,
  /** The tube's radius: the old donut's is thinner than one that has risen. */
  tube: d.f32,
  /** 1 for the donut-shaped planet. */
  planet: d.f32,
  /** How dark its shadow on the counter is, and 1 when the shadow has a hole. */
  shadow: d.f32,
  hollow: d.f32,
  /** The part that is left: a sphere's centre and radius, in the donut's space. */
  left: d.vec4f,
  bitten: d.u32,
  bites: d.arrayOf(d.vec4f, BITES),
  /** The stream's ends in the world, and its radius, 0 for none. */
  spout: d.vec3f,
  landing: d.vec3f,
  stream: d.f32,
  pouring: d.vec3f,
  seconds: d.f32,
});

const DOUGH = { pale: d.vec3f(0.99, 0.84, 0.55), brown: d.vec3f(0.86, 0.5, 0.17) };
const INSIDE = { crumb: d.vec3f(1, 0.9, 0.62), hole: d.vec3f(0.95, 0.68, 0.3) };
const LAND = {
  grass: d.vec3f(0.55, 0.83, 0.46),
  park: d.vec3f(0.47, 0.78, 0.44),
  water: d.vec3f(0.42, 0.78, 0.92),
  street: d.vec3f(1, 0.96, 0.86),
  route: d.vec3f(1, 0.27, 0.53),
};
/** Where the route runs, as an angle round the tube, and half its width in radians. */
export const ROUTE = { tube: 1.32, half: 0.075 };

const Hit = d.struct({ color: d.vec4f, depth: d.f32 });

/** Angles round the ring and the tube of a point in the donut's space. */
const anglesOf = (own: d.v3f) => {
  'use gpu';
  return d.vec2f(std.atan2(own.z, own.x), std.atan2(own.y, std.length(own.xz) - RING));
};

const planet = (angles: d.v2f) => {
  'use gpu';
  const block = d.vec2f(angles.x * 1.9099, angles.y * 0.9549 + 0.2);
  const id = std.floor(block);
  const within = std.abs(std.fract(block) - 0.5);
  const kind = std.fract(std.abs(id.x * 0.37 + id.y * 0.61 + 0.1));
  let color = d.vec3f(LAND.grass);
  if (kind > 0.62) color = d.vec3f(LAND.park);
  if (kind > 0.86) color = d.vec3f(LAND.water);
  if (within.x > 0.44 || within.y > 0.45) color = d.vec3f(LAND.street);
  const route = std.abs(angles.y - ROUTE.tube);
  if (route < ROUTE.half * 1.7) color = d.vec3f(LAND.street);
  if (route < ROUTE.half) color = d.vec3f(LAND.route);
  return color;
};

/** The colour of the dough where nothing covers it: pale round the middle, where it floated. */
const dough = (own: d.v3f) => {
  'use gpu';
  const waist = std.exp(-own.y * own.y * 55) * std.step(RING, std.length(own.xz));
  const baked = perlin3d.sample(own * 3.4) * 0.16;
  return std.mix(DOUGH.brown, DOUGH.pale, std.saturate(waist * 0.9 + baked + 0.12));
};

export function createDonut(root: TgpuRoot, icing: Icing) {
  const body = root.createUniform(Body);

  const toOwn = (point: d.v3f) => {
    'use gpu';
    const from = (point - body.$.centre) / body.$.scale;
    return d.vec3f(
      std.dot(from, body.$.right),
      std.dot(from, body.$.up),
      std.dot(from, body.$.ahead),
    );
  };

  /** Distance to the nearest bite, below 0 where the donut is gone. */
  const eaten = (own: d.v3f) => {
    'use gpu';
    let near = d.f32(1e3);
    for (let i = d.u32(0); i < body.$.bitten; i++) {
      const bite = body.$.bites[i];
      const from = own - bite.xyz;
      // Teeth
      const teeth = std.abs(std.sin(std.atan2(from.z, from.x) * 5 + 0.4));
      const jaw = std.length(d.vec3f(from.x, from.y * 0.35, from.z));
      near = std.min(near, jaw - bite.w * (0.93 + 0.07 * teeth));
    }
    return near;
  };

  /** Distance to the donut in its own space. */
  const field = (own: d.v3f) => {
    'use gpu';
    const bare = std.length(d.vec2f(std.length(own.xz) - RING, own.y)) - body.$.tube;
    let near = bare;
    if (body.$.planet < 0.5 && bare < 0.24) {
      const angles = anglesOf(own);
      near = bare - icing.at(angles.x, angles.y).w;
    } else if (body.$.planet < 0.5) {
      near = bare - 0.17;
    }
    near = std.max(near, std.length(own - body.$.left.xyz) - body.$.left.w);
    if (body.$.bitten > 0) near = std.max(near, -eaten(own));
    return near;
  };

  /** Distance to the falling icing, wobbling as it goes. */
  const stream = (point: d.v3f) => {
    'use gpu';
    if (body.$.stream <= 0) return d.f32(1e3);
    const end = body.$.landing;
    const fall = std.saturate((body.$.spout.y - point.y) / (body.$.spout.y - end.y));
    const sway = d.vec2f(
      std.sin(point.y * 5 + body.$.seconds * 17),
      std.cos(point.y * 4.2 + body.$.seconds * 14),
    );
    const off = point.xz - end.xz - sway * 0.03 * fall;
    const radius =
      body.$.stream * (1.15 - 0.4 * fall + 0.09 * std.sin(point.y * 11 + body.$.seconds * 24));
    // It spreads where it lands
    const foot = std.exp(-std.max(point.y - end.y, 0) * 9) * body.$.stream * 0.9;
    const side = std.length(off) - radius - foot;
    const ends = std.max(end.y - 0.05 - point.y, point.y - body.$.spout.y);
    return std.max(side * 0.8, ends);
  };

  const scene = (point: d.v3f) => {
    'use gpu';
    const donut = field(toOwn(point)) * body.$.scale;
    if (body.$.stream <= 0) return donut;
    const poured = stream(point);
    const h = std.max(0.14 - std.abs(donut - poured), 0) / 0.14;
    return std.min(donut, poured) - h * h * 0.035;
  };

  const normalAt = (point: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.006;
    return std.normalize(
      e.xyy * scene(point + e.xyy) +
        e.yyx * scene(point + e.yyx) +
        e.yxy * scene(point + e.yxy) +
        e.xxx * scene(point + e.xxx),
    );
  };

  const surface = (point: d.v3f, eye: d.v3f) => {
    'use gpu';
    const own = toOwn(point);
    const angles = anglesOf(own);
    const normal = normalAt(point);
    const open = std.saturate(scene(point + normal * 0.16) / 0.16);
    if (body.$.planet > 0.5) return painted(planet(angles), normal, eye, d.f32(0), open);

    if (stream(point) < 0.03 && body.$.stream > 0) {
      // Marked, for the terminal to print in colour
      return painted(body.$.pouring, normal, eye, d.f32(1), open) + d.vec4f(0, 0, 0, 2);
    }
    const film = icing.at(angles.x, angles.y);
    const bitten = body.$.bitten > 0 && eaten(own) < 0.015;
    const torn = std.length(own - body.$.left.xyz) > body.$.left.w - 0.015;
    if (bitten || torn) {
      const holes = std.smoothstep(0.05, 0.35, perlin3d.sample(own * 8));
      const crust = std.length(d.vec2f(std.length(own.xz) - RING, own.y)) - body.$.tube;
      if (crust > 0.012 && film.w > 0.02) {
        return painted(film.xyz / film.w, normal, eye, 0.3, open);
      }
      const inside = std.mix(INSIDE.crumb, INSIDE.hole, holes);
      const edge = std.smoothstep(-0.07, -0.01, crust);
      return painted(std.mix(inside, DOUGH.brown, edge), normal, eye, d.f32(0), d.f32(1));
    }
    if (film.w > 0.02) return painted(film.xyz / film.w, normal, eye, d.f32(1), open);
    return painted(dough(own), normal, eye, 0.12, open);
  };

  const drawing = passes.drawing({
    label: 'donut',
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      const ray = cameras.rayOf(cameras.current.$, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
      const from = ray.origin - body.$.centre;
      const near = std.dot(from, ray.direction);
      const reach = REACH * body.$.scale;
      const inside = near * near - std.dot(from, from) + reach * reach;
      const half = std.sqrt(std.max(inside, 0));
      let t = -near - half;
      let last = -near + half;
      if (body.$.stream > 0) {
        t = -near - 3;
        last = std.max(last, -near + 1.5);
      }

      let hit = false;
      if (inside > 0 || body.$.stream > 0) {
        for (let i = d.u32(0); i < STEPS; i++) {
          const gap = scene(ray.origin + ray.direction * t);
          if (gap < 0.003) {
            hit = true;
            break;
          }
          t += gap * 0.78;
          if (t > last) break;
        }
      }
      if (hit) {
        const point = ray.origin + ray.direction * t;
        const clip = cameras.current.$.viewProjection * d.vec4f(point, 1);
        return Hit({ color: surface(point, ray.direction * -1), depth: clip.z / clip.w });
      }

      // The counter, for the shadow on it
      const down = (COUNTER - ray.origin.y) / ray.direction.y;
      const spot = (ray.origin + ray.direction * down).xz - body.$.centre.xz - d.vec2f(0.2, 0.05);
      const out = std.length(spot) / body.$.scale;
      const ring = std.select(out - RING - 0.5, std.abs(out - RING) - 0.5, body.$.hollow > 0.5);
      const under = toOwn(d.vec3f(spot.x, 0, spot.y) + body.$.centre);
      const gap = std.select(d.f32(-1), -eaten(d.vec3f(under.x, 0, under.z)), body.$.bitten > 0);
      const shade = std.smoothstep(0.32, -0.42, std.max(ring, gap)) * body.$.shadow;
      return Hit({ color: d.vec4f(0, 0, 0, shade * 0.95), depth: 1 });
    },
    depthOf: (pixel) => {
      'use gpu';
      return pixel.depth;
    },
    depthStencil: { depthWriteEnabled: true, depthCompare: 'always' },
  });

  return { body, drawing };
}

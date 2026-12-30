// The bowl on its table: every pixel folds into one hexagon and draws the two lanes nearest

import { perlin2d, perlin3d } from '@typegpu/noise';
import { common, d, std, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import { fishAt, MEAN, nearest, shadowAt } from './fish.ts';
import type { createTag } from './tag.ts';
import { fold, laneAt, moved, SIDE, strip, turned } from './plane.ts';

/** The most fish out of their lanes at once, and food and rings on the water. */
export const FEEDERS = 5;
export const DROPS = 6;
/** Way to the sun, up and left on the screen. */
const SUN = std.normalize(d.vec2f(-0.62, 0.78));
/** How far a fish's shadow falls on the bottom, in hyperbolic units. */
const DEPTH = 0.13;
const GLASS = 1.055;
/** The tag's tilt on the table, as a cosine and sine. */
const TILT = d.vec2f(Math.cos(0.1), Math.sin(0.1));

export const Feeder = d.struct({
  /** Takes the disk to the fish: where it is, and where its lane has kept its place. */
  now: d.vec4f,
  home: d.vec4f,
  name: d.u32,
  beat: d.f32,
});

export const Water = d.struct({
  /** The first `Move` of every pixel, and the reflections counted before it. */
  view: d.vec4f,
  sides: d.u32,
  feeders: d.u32,
  /** How far the trains have swum, below one side. */
  swum: d.f32,
  beat: d.f32,
  time: d.f32,
  lanes: d.f32,
  /** Position on the disk, seconds since it fell and the pellet's size. */
  drops: d.arrayOf(d.vec4f, DROPS),
  fish: d.arrayOf(Feeder, FEEDERS),
});

export const Frame2d = d.struct({
  size: d.vec2f,
  centre: d.vec2f,
  radius: d.f32,
  /** The tag's middle on the table, in radii, and half its width, 0 for none. */
  tag: d.vec3f,
});

const over = (under: d.v3f, top: d.v4f) => {
  'use gpu';
  return under * (1 - top.w) + top.xyz;
};

export function createBowl(
  root: TgpuRoot,
  options: { format: GPUTextureFormat; tag: ReturnType<typeof createTag> },
) {
  const { format, tag } = options;
  const water = root.createUniform(Water);
  const layout = root.createUniform(Frame2d);

  /** Whether a lane's fish has left to feed: its place is then a feeder's home. */
  const away = (z: d.v2f, at: d.v2f, name: number, shadow: number) => {
    'use gpu';
    for (let i = d.u32(0); i < water.$.feeders; i++) {
      if (water.$.fish[i].name !== name) continue;
      const place = water.$.fish[i].home;
      const home = strip(moved(place, z)) + turned(place, z, SUN) * shadow;
      if (std.distance(home, at) < 0.05) return true;
    }
    return false;
  };

  /** The water at a point of the disk, and all that swims in it. */
  const swim = (point: d.v2f, pixel: number) => {
    'use gpu';
    // A ring runs out from each drop at a constant hyperbolic speed, and bends what is under it
    let z = d.vec2f(point);
    let crest = d.f32(0);
    for (let i = 0; i < DROPS; i++) {
      const drop = water.$.drops[i];
      if (drop.z > 3) continue;
      const u = moved(
        d.vec4f(d.vec2f(1, 0), drop.xy * -1) / std.sqrt(1 - std.dot(drop.xy, drop.xy)),
        point,
      );
      const far = 2 * std.atanh(std.min(std.length(u), 0.9999));
      const ring = far - drop.z * 1.5;
      const wave = std.exp(-ring * ring * 26) * std.sin(ring * 17) * std.exp(-drop.z * 1.1);
      z = z + std.normalize(point - drop.xy + 1e-5) * wave * 0.02 * (1 - std.dot(point, point));
      crest = crest + wave;
    }
    const size = std.dot(z, z);
    // A pixel's hyperbolic width, from the disk's metric
    const soft = (pixel * 2) / std.max(1 - size, 1e-4);
    const w = moved(water.$.view, z);
    const start = d.vec2f(w);
    const light = turned(water.$.view, z, SUN);
    const odd = d.f32(std.countOneBits(water.$.sides) & 1);
    const flip = d.vec2f(1, 1 - 2 * odd);
    const folded = fold(start * flip, light * flip, water.$.sides);

    const deep = std.smoothstep(0.15, 1, size);
    let color = std.mix(d.vec3f(0.07, 0.56, 0.58), d.vec3f(0.006, 0.16, 0.25), deep);
    // Caustics live in the hexagon, so its mirrors join them without a seam
    const warp = perlin3d.sample(d.vec3f(folded.at * 5, water.$.time * 0.25));
    const net = perlin3d.sample(d.vec3f(folded.at * 9 + warp * 1.2, water.$.time * 0.4 + 7));
    const caustic =
      std.pow(std.saturate(1 - std.abs(net) * 2.1), 5) * (1 - std.smoothstep(0.03, 0.2, soft));
    color =
      color + d.vec3f(0.3, 0.75, 0.62) * caustic * (0.16 + 0.3 * std.saturate(0.5 + warp * 1.6));

    const angle = std.atan2(folded.at.y, folded.at.x) / (Math.PI / 3);
    const side = d.i32(std.round(angle) + 6) % 6;
    const beside = (side + std.select(d.i32(-1), d.i32(1), angle > std.round(angle)) + 6) % 6;
    const first = laneAt(folded, side);
    const second = laneAt(folded, beside);
    // Lanes that cross are half a length apart, so their trains pass through each other's gaps
    const lead = water.$.swum + d.f32(side % 2) * SIDE * 0.5;
    const other = water.$.swum + d.f32(beside % 2) * SIDE * 0.5;

    // The lanes, faint on the bottom, as Escher drew the backbones of Circle Limit III
    const trace = std.smoothstep(0.012 + soft, 0.004, std.abs(first.at.y));
    color = color + d.vec3f(0.25, 0.4, 0.36) * trace * water.$.lanes * 0.6;

    const blur = soft + 0.045;
    let shade = d.f32(0);
    let p = nearest(first.at + first.light * DEPTH, lead);
    let q = nearest(second.at + second.light * DEPTH, other);
    if (!away(z, p, first.name, DEPTH)) shade = shadowAt(p, first.name, water.$.beat, blur);
    if (!away(z, q, second.name, DEPTH)) {
      shade = std.max(shade, shadowAt(q, second.name, water.$.beat, blur));
    }
    for (let i = d.u32(0); i < water.$.feeders; i++) {
      const fish = water.$.fish[i];
      const at = strip(moved(fish.now, z)) + turned(fish.now, z, SUN) * DEPTH * 1.3;
      if (std.dot(at, at) < 1) shade = std.max(shade, shadowAt(at, fish.name, fish.beat, blur));
    }
    color = color * (1 - shade * d.vec3f(0.78, 0.62, 0.52));

    p = nearest(first.at, lead);
    q = nearest(second.at, other);
    const pAway = away(z, p, first.name, d.f32(0));
    const qAway = away(z, q, second.name, d.f32(0));
    // Even lanes swim above odd ones, all along
    if (side % 2 === 1) {
      if (!pAway && std.abs(p.y) < 0.45)
        color = over(color, fishAt(p, first.name, water.$.beat, soft, first.light));
      if (!qAway && std.abs(q.y) < 0.45)
        color = over(color, fishAt(q, second.name, water.$.beat, soft, second.light));
    } else {
      if (!qAway && std.abs(q.y) < 0.45)
        color = over(color, fishAt(q, second.name, water.$.beat, soft, second.light));
      if (!pAway && std.abs(p.y) < 0.45)
        color = over(color, fishAt(p, first.name, water.$.beat, soft, first.light));
    }
    for (let i = d.u32(0); i < water.$.feeders; i++) {
      const fish = water.$.fish[i];
      const at = strip(moved(fish.now, z));
      if (std.dot(at, at) > 0.75) continue;
      color = over(color, fishAt(at, fish.name, fish.beat, soft, turned(fish.now, z, SUN)));
    }
    for (let i = 0; i < DROPS; i++) {
      const drop = water.$.drops[i];
      if (drop.w <= 0) continue;
      const u =
        moved(d.vec4f(d.vec2f(1, 0), drop.xy * -1) / std.sqrt(1 - std.dot(drop.xy, drop.xy)), z) *
        2;
      // It lands from above, smaller as it falls
      const wide = drop.w * (1 + 1.1 * std.pow(std.saturate(1 - drop.z / 0.28), 2));
      const cover = std.smoothstep(1 + soft / wide, 1 - soft / wide, std.length(u) / wide);
      const lit = std.saturate(1 - std.length(u / wide - SUN * 0.4) * 0.62);
      const glint = std.smoothstep(0.24, 0.16, std.length(u / wide - SUN * 0.45));
      const pellet = d.vec3f(0.2, 0.075, 0.02) * (0.25 + lit * 1.7) + glint * 0.9;
      color = std.mix(color, pellet, cover);
    }

    // Below a few pixels a fish, the water and its fish become one colour
    const mean = std.mix(d.vec3f(0.006, 0.13, 0.19), MEAN * 0.5, 0.26);
    color = std.mix(color, mean, std.smoothstep(0.035, 0.24, soft));
    return color + d.vec3f(0.5, 0.7, 0.7) * std.max(crest, 0) * 0.5;
  };

  const table = (at: d.v2f, outside: number) => {
    'use gpu';
    const grain =
      perlin2d.sample(at * d.vec2f(3, 22)) * 0.5 + perlin2d.sample(at * d.vec2f(9, 90)) * 0.5;
    let color = d.vec3f(0.92, 0.62, 0.42) * (0.93 + 0.1 * grain);
    color = color * (1.02 + 0.13 * std.dot(at, SUN));
    // The shadow falls away from the sun, with the light the water gathers inside it
    const fallen = at + SUN * 0.17;
    const dark = std.smoothstep(1.17, 0.93, std.length(fallen));
    const near = std.exp(-outside * 16);
    color = color * (1 - dark * d.vec3f(0.5, 0.56, 0.56)) * (1 - near * 0.4);
    const spot = std.length(at + SUN * 0.13);
    const arc =
      std.exp(-(spot - 1.0) * (spot - 1.0) * 420) *
      std.smoothstep(0.7, 1, std.dot(std.normalize(at), SUN * -1));
    color = color + d.vec3f(0.9, 0.95, 0.7) * arc * 0.7;
    const half = layout.$.tag.z;
    if (half <= 0) return color;
    const p = (at - layout.$.tag.xy) / half;
    const tilted = d.vec2f(p.x * TILT.x + p.y * TILT.y, p.y * TILT.x - p.x * TILT.y);
    return tag.over(color, tilted, 1 / (layout.$.radius * half));
  };

  const paint = ({ uv }: { uv: d.v2f }) => {
    'use gpu';
    const at = ((uv * layout.$.size - layout.$.centre) / layout.$.radius) * d.vec2f(1, -1);
    const pixel = 1 / layout.$.radius;
    const far = std.length(at);
    const out = at / std.max(far, 1e-4);
    const inside = std.smoothstep(1 + pixel, 1 - pixel, far);
    const facing = std.dot(out, SUN);

    let color = d.vec3f(0);
    if (far > 1 - pixel) {
      color = table(at, std.max(far - GLASS, 0));
      // The thick rim, dark at its edges and lit on both sides of the sun
      const t = std.saturate((far - 1) / (GLASS - 1));
      const wall = std.smoothstep(GLASS + pixel, GLASS - pixel, far);
      // Clear glass: the table shows through its middle, and its edges bend the light away
      const edge = std.pow(std.abs(t * 2 - 1), 3);
      let glass = std.mix(
        color * d.vec3f(0.72, 0.95, 0.93) + d.vec3f(0.05, 0.1, 0.1),
        d.vec3f(0.02, 0.2, 0.23),
        edge,
      );
      const line = std.exp(-(t - 0.32) * (t - 0.32) * 90);
      const lip = std.exp(-(t - 0.72) * (t - 0.72) * 160);
      const angle = std.atan2(out.y, out.x);
      glass = glass + d.vec3f(1.5) * line * std.smoothstep(0.35, 0.95, facing) + d.vec3f(0.5) * lip;
      glass = glass + d.vec3f(1.2, 1.1, 0.8) * lip * std.smoothstep(0.72, 1, -facing);
      glass = glass + d.vec3f(0.35, 0.45, 0.45) * line * (0.5 + 0.5 * std.sin(angle * 5 + 1));
      color = std.mix(color, glass, wall);
    }
    if (inside > 0) {
      let wet = swim(at * std.min(1, 0.9995 / std.max(far, 1e-4)), pixel);
      wet = wet * (1 - 0.45 * std.smoothstep(0.93, 1, far) * std.saturate(0.4 + facing));
      // The sky's window on the surface, still while the water moves
      const pane = d.vec2f(std.atan2(at.y, at.x) - 2.25, far - 0.885);
      const box = std.max(std.abs(pane.x) - 0.34, (std.abs(pane.y) - 0.022) * 8);
      const bar = std.smoothstep(0.008, 0.016, std.abs(pane.x));
      wet =
        wet +
        d.vec3f(0.95, 1, 1) *
          std.smoothstep(0.02, -0.02, box) *
          bar *
          (0.42 - std.abs(pane.x + 0.12));
      color = std.mix(color, wet, inside);
    }
    return d.vec4f(color, 1);
  };

  const pipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: paint,
    targets: { format },
  });

  return {
    water,
    layout,
    draw(pass: TgpuRenderCommands) {
      pipeline.with(pass).draw(3);
    },
  };
}

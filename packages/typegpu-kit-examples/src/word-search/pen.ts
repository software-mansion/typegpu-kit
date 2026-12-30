// The red pen nobody holds: a turned barrel, lit by the page's sun, and its shadow

import { cameras, passes, pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { RED } from './ink.ts';
import { SUN, type Sheet } from './sheet.ts';

/** Sides of the barrel. */
const SIDES = 32;
/** From the tip up: how far along, how thick, and what it is made of there. */
const PROFILE = [
  [0, 0.004, 0],
  [0.05, 0.026, 0],
  [0.16, 0.034, 0],
  [0.17, 0.052, 1],
  [0.44, 0.1, 1],
  [0.46, 0.112, 1],
  [0.98, 0.122, 1],
  [0.98, 0.128, 2],
  [2.5, 0.128, 2],
  [2.5, 0.136, 3],
  [2.62, 0.136, 3],
  [2.62, 0.122, 1],
  [2.98, 0.112, 1],
  [3.05, 0.09, 1],
  [3.08, 0.0, 1],
] as const;
const LENGTH = 3.08;
const profile = tgpu.const(
  d.arrayOf(d.vec3f, PROFILE.length),
  PROFILE.map(([along, thick, stuff]) => d.vec3f(along, thick, stuff)),
);

const Pose = d.struct({ tip: d.vec3f, size: d.f32, way: d.vec3f, shown: d.f32 });
const Vertex = d.struct({
  position: d.vec4f,
  normal: d.vec3f,
  world: d.vec3f,
  stuff: d.f32,
  along: d.f32,
});
const Shade = d.struct({ position: d.vec4f, at: d.vec2f });

export function createPen(root: TgpuRoot, sheet: Sheet) {
  const pose = root.createUniform(Pose);

  const drawing = passes.drawing({
    label: 'pen',
    Vertex,
    primitive: { cullMode: 'back' },
    interpolate: { stuff: 'flat' },
    draw: (pass) => pass.draw(6 * SIDES, PROFILE.length - 1),
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const corner = vertexIndex % 6;
      const right = d.u32(corner === 1 || corner === 2 || corner === 4);
      const high = d.u32(corner === 2 || corner === 4 || corner === 5);
      const angle = (d.f32(std.intdiv(vertexIndex, 6) + right) / SIDES) * Math.PI * -2;
      const low = profile.$[instanceIndex];
      const top = profile.$[instanceIndex + 1];
      const point = std.mix(low, top, d.f32(high));
      const way = pose.$.way;
      const side = std.normalize(std.cross(way, d.vec3f(0.3, 1, 0.2)));
      const other = std.cross(side, way);
      const out = side * std.cos(angle) + other * std.sin(angle);
      const flare = std.normalize(d.vec2f(top.x - low.x + 1e-4, top.y - low.y));
      const world = pose.$.tip + (way * point.x + out * point.y) * pose.$.size;
      return Vertex({
        position: cameras.toClip(world),
        normal: std.normalize(out * flare.x - way * flare.y),
        world,
        stuff: low.z,
        along: point.x,
      });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const normal = std.normalize(vertex.normal);
      const eye = std.normalize(cameras.current.$.position - vertex.world);
      const sun = std.saturate(std.dot(normal, SUN));
      const mirror = std.saturate(std.dot(normal, std.normalize(eye + SUN)));
      let color = d.vec3f(0.62, 0.58, 0.5);
      let shine = d.f32(0.9);
      let tight = d.f32(40);
      if (vertex.stuff > 0.5) {
        color = d.vec3f(0.085, 0.075, 0.08);
        shine = 0.35;
        tight = 24;
      }
      if (vertex.stuff > 1.5) {
        color = RED * 1.25;
        shine = 0.75;
        tight = 90;
      }
      if (vertex.stuff > 2.5) {
        color = d.vec3f(0.9, 0.83, 0.66);
        shine = 0.8;
      }
      const fill = 0.36 + 0.2 * std.saturate(normal.z);
      // Paper lights it from below
      const bounce = std.saturate(-normal.z * 0.5 + 0.4) * 0.16;
      const lit = color * (fill + sun * 0.78 + bounce) + std.pow(mirror, tight) * shine;
      return d.vec4f(lit * pose.$.shown, pose.$.shown);
    },
    blend: pipelines.blend.over,
  });

  const shadow = passes.drawing({
    label: 'pen shadow',
    Vertex: Shade,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4),
    at: (vertexIndex: number) => {
      'use gpu';
      const tip = pose.$.tip;
      const end = tip + pose.$.way * LENGTH * pose.$.size;
      const drop = SUN.xy / SUN.z;
      const a = tip.xy - drop * std.max(tip.z, 0);
      const b = end.xy - drop * std.max(end.z, 0);
      const t = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
      const low = std.min(a, b) - 0.7;
      const high = std.max(a, b) + 0.7;
      const at = std.mix(low, high, t);
      return Shade({ position: cameras.toClip(sheet.place(at, d.f32(0))), at });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const tip = pose.$.tip;
      const end = tip + pose.$.way * LENGTH * pose.$.size;
      const drop = SUN.xy / SUN.z;
      const a = tip.xy - drop * std.max(tip.z, 0);
      const b = end.xy - drop * std.max(end.z, 0);
      const along = b - a;
      const h = std.saturate(std.dot(vertex.at - a, along) / std.max(std.dot(along, along), 1e-4));
      const thick = std.mix(0.02, 0.125, std.smoothstep(0, 0.25, h)) * pose.$.size;
      const high = std.max(std.mix(tip.z, end.z, h), 0);
      const blur = 0.012 + high * 0.13;
      const away = std.length(vertex.at - a - along * h) - thick;
      const dark = std.smoothstep(blur, -blur, away) * 0.55 * std.saturate(1.25 - high * 0.22);
      const alpha = dark * pose.$.shown;
      return d.vec4f(d.vec3f(0.13, 0.1, 0.14) * alpha, alpha);
    },
    blend: pipelines.blend.over,
  });

  return { pose, drawing, shadow };
}

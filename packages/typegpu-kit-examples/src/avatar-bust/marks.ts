// What lies flat over the wall: each ring's presence badge, the wall's own cursor, and marble dust

import { passes, pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import type { Look } from './print.ts';

/** A mark: its place in pixels and size in points, a ripple's age, 0 to 1, or the
 * cursor's turn, and its kind, 0 for none. */
export const Mark = d.struct({ place: d.vec3f, age: d.f32, kind: d.align(16, d.u32) });
export const ONLINE = 1;
export const BUSY = 2;
export const CURSOR = 3;
/** A click's ring, whose size grows as it fades. */
export const RIPPLE = 4;

/** One sneeze: the mouth's place in pixels, pixels per head unit, and when it went off. */
export const Sneeze = d.struct({ at: d.vec2f, unit: d.f32, since: d.f32 });
/** The rings a grain of dust can be over, which decides its ink. */
export const Ring = d.struct({ at: d.vec2f, radius: d.f32 });

/** Grains a sneeze throws, how long they fly in seconds, and how fast they fall. */
const GRAINS = 640;
export const FLIGHT = 1.9;
const GRAVITY = 5.2;
const DRAG = 2.4;

const Flat = d.struct({ position: d.vec4f, local: d.vec2f, index: d.u32 });
const Grain = d.struct({ position: d.vec4f, local: d.vec2f, tone: d.f32, pixels: d.f32 });

/** An arrow cursor's outline, 1 high from its tip at the origin, y down. */
const ARROW = tgpu.const(d.arrayOf(d.vec2f, 7), [
  d.vec2f(0, 0),
  d.vec2f(0, 0.84),
  d.vec2f(0.195, 0.655),
  d.vec2f(0.325, 0.96),
  d.vec2f(0.475, 0.895),
  d.vec2f(0.345, 0.6),
  d.vec2f(0.61, 0.6),
]);

/** Distance to the arrow, negative inside. */
const arrow = (p: d.v2f) => {
  'use gpu';
  let near = d.f32(1e3);
  let sign = d.f32(1);
  for (let i = d.u32(0); i < 7; i++) {
    const a = ARROW.$[i];
    const b = ARROW.$[(i + 1) % 7];
    const edge = b - a;
    const to = p - a;
    const off = to - edge * std.saturate(std.dot(to, edge) / std.dot(edge, edge));
    near = std.min(near, std.dot(off, off));
    const above = p.y >= a.y;
    const under = p.y < b.y;
    const left = edge.x * to.y > edge.y * to.x;
    if ((above && under && left) || (!above && !under && !left)) {
      sign = -sign;
    }
  }
  return sign * std.sqrt(near);
};

export function createMarks(options: {
  readonly marks: TgpuUniform<d.WgslArray<typeof Mark>>;
  readonly count: number;
  readonly look: TgpuUniform<typeof Look>;
}) {
  const { marks, count, look } = options;
  return passes.drawing({
    label: 'badges and cursor',
    Vertex: Flat,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const mark = marks.$[instanceIndex];
      const flat = (d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1) * 1.45;
      const angle = std.select(d.f32(0), mark.age, mark.kind === CURSOR);
      const c = std.cos(angle);
      const s = std.sin(angle);
      const local = d.vec2f(flat.x * c + flat.y * s, flat.y * c - flat.x * s);
      const drawn = std.select(d.f32(0), mark.place.z * look.$.scale, mark.kind > 0);
      const clip = ((mark.place.xy + flat * drawn) / look.$.size) * 2 - 1;
      return Flat({ position: d.vec4f(clip.x, -clip.y, 0, 1), local, index: instanceIndex });
    },
    pixelOf: ({ local, index }) => {
      'use gpu';
      const mark = marks.$[index];
      const pixels = mark.place.z * look.$.scale;
      if (mark.kind === RIPPLE) {
        const wave = std.abs(std.length(local) - 0.9) * pixels - (1 - mark.age) * 3 * look.$.scale;
        return d.vec4f(look.$.accent.rgb, 1) * std.saturate(0.5 - wave) * std.step(mark.age, 0.99);
      }
      if (mark.kind === CURSOR) {
        const shape = arrow(local) * pixels;
        const c = std.cos(mark.age);
        const s = std.sin(mark.age);
        const fall = d.vec2f(0.1 * c + 0.13 * s, 0.13 * c - 0.1 * s);
        const cast = arrow(local - fall) * pixels;
        const line = 0.055 * pixels;
        const body = std.saturate(0.5 - shape);
        const rim = std.saturate(0.5 - shape + line);
        const under = std.saturate(0.5 - cast + line);
        const top = d.vec4f(std.mix(look.$.marble.rgb, look.$.accent.rgb, body), 1);
        return std.mix(d.vec4f(look.$.ink.rgb, 1) * under, top, rim);
      }
      // A dot in a gap of wall: whole for present, with a bar for do not disturb
      const from = std.length(local);
      const gap = std.saturate((1 - from) * pixels + 0.5);
      const dot = std.saturate((0.72 - from) * pixels + 0.5);
      const bar = std.max(std.abs(local.x) - 0.36, std.abs(local.y) - 0.1);
      const busy = std.select(d.f32(0), std.saturate(0.5 - bar * pixels), mark.kind === BUSY);
      const fill = std.select(look.$.present.rgb, look.$.accent.rgb, mark.kind === BUSY);
      const color = std.mix(look.$.wall.rgb, std.mix(fill, look.$.wall.rgb, busy), dot);
      return d.vec4f(color, 1) * gap;
    },
    interpolate: { local: 'linear' },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (pass) => pass.draw(4, count),
  });
}

/** Marble dust: dots thrown from a sneeze, in marble over the niches and in ink over the wall. */
export function createDust(options: {
  readonly sneezes: TgpuUniform<d.WgslArray<typeof Sneeze>>;
  readonly rings: TgpuUniform<d.WgslArray<typeof Ring>>;
  readonly count: number;
  readonly look: TgpuUniform<typeof Look>;
  /** Whether any of the sneezes is still in the air. */
  readonly flying: () => boolean;
}) {
  const { sneezes, rings, count, look, flying } = options;
  return passes.drawing({
    label: 'marble dust',
    Vertex: Grain,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const sneeze = sneezes.$[std.intdiv(instanceIndex, GRAINS)];
      if (sneeze.since > FLIGHT) {
        return Grain({ position: d.vec4f(2, 2, 0, 1), local: d.vec2f(), tone: 0, pixels: 0 });
      }
      randf.seed2(d.vec2f(d.f32(instanceIndex), 7));
      const t = sneeze.since - randf.sample() * 0.09;
      const life = FLIGHT * (0.35 + 0.65 * randf.sample());
      // Down, and in toward the middle of the wall, so that none of it is lost
      const inward = (look.$.size / 2 - sneeze.at) * d.vec2f(1, -1) * (0.35 / sneeze.unit);
      const angle = std.atan2(inward.y - 1, inward.x) + randf.normal(0, 0.5);
      const speed = 0.8 + 10 * randf.sample() ** 1.6;
      const weight = 0.25 + 1.1 * randf.sample();
      // Air stops them, then they sink
      const glide = (1 - std.exp(-DRAG * t)) / DRAG;
      const sink = (GRAVITY / DRAG) * (t - glide);
      const flown =
        d.vec2f(std.cos(angle), std.sin(angle)) * speed * glide - d.vec2f(0, sink * weight);
      const at = sneeze.at + d.vec2f(flown.x, -flown.y) * sneeze.unit;
      let tone = d.f32(0);
      for (let i = d.u32(0); i < count; i++) {
        const ring = rings.$[i];
        tone = std.max(tone, std.step(std.distance(at, ring.at), ring.radius));
      }
      const grown =
        std.saturate(t * 20) * std.saturate((life - t) * 4) * (0.7 + 2 * randf.sample() ** 3);
      const local = (d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1) * 1.6;
      const clip = ((at + local * look.$.dot * grown) / look.$.size) * 2 - 1;
      return Grain({
        position: d.vec4f(clip.x, -clip.y, 0, 1),
        local,
        tone,
        pixels: look.$.dot * grown,
      });
    },
    pixelOf: ({ local, tone, pixels }) => {
      'use gpu';
      const color = std.mix(look.$.ink.rgb, look.$.marble.rgb, tone);
      return d.vec4f(color, 1) * std.saturate((1 - std.length(local)) * pixels + 0.5);
    },
    interpolate: { tone: 'flat', pixels: 'flat' },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (pass) => {
      if (flying()) pass.draw(4, sneezes.buffer.dataType.elementCount * GRAINS);
    },
  });
}

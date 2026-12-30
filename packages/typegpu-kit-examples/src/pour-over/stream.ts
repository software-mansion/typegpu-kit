import { cameras, passes, pipelines, type Taa } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { seenFrom, SUNLIGHT } from './air.ts';
import { hex, RIM, SUN, uvOf } from './relief.ts';
import type { Water } from './water.ts';

/** Radius of the falling water. */
const RADIUS = 0.027;
/** Drops thrown up around the place where it lands, and seconds each one flies. */
const DROPS = 12;
const FLIGHT = 0.42;
const SPILT = hex(0x7a3410);

/** The stream: where it lands, its flow from 0 to 1, its lower and upper end, and the time. */
const Falling = d.struct({ at: d.vec2f, flow: d.f32, front: d.f32, tail: d.f32, time: d.f32 });

const Seen = d.struct({ color: d.vec4f, depth: d.f32 });

/**
 * Draws the water that falls from the kettle, and the drops it throws up. Add it after the
 * picture and what floats in it: it bends no light, but tints and mirrors over what is behind.
 */
export function createStream(root: TgpuRoot, water: Water, aa: Taa) {
  const stream = root.createUniform(Falling);

  /** The rope of water where a ray passes nearest to it, where across it, how it spreads, the height and
   * the way there. */
  const ropeAt = (origin: d.v3f, direction: d.v3f) => {
    'use gpu';
    const none = d.vec4f(0, 0, 0, -1);
    const from = origin.xz - stream.$.at;
    const nearest = -std.dot(from, direction.xz) / std.dot(direction.xz, direction.xz);
    const height = origin.y + direction.y * nearest;
    if (height < stream.$.front || height > stream.$.tail) return none;
    const time = stream.$.time;
    // It spreads as it plunges in
    const shape = water.shapeAt(uvOf(stream.$.at));
    const flare = std.exp(-std.max(0, height - std.max(shape.x, shape.y)) / 0.03);
    const beads = std.sin(height * 15 + time * 29) * 0.09 + std.sin(height * 37 + time * 53) * 0.05;
    const neck = 1.3 - 0.25 * std.saturate(height);
    const radius = RADIUS * std.sqrt(stream.$.flow) * (1 + beads) * neck * (1 + flare * 1.1);
    const side = from + direction.xz * nearest;
    const across = (side.x * direction.z - side.y * direction.x) / std.length(direction.xz);
    const x = across / std.max(radius, 0.0001);
    if (std.abs(x) >= 1) return none;
    return d.vec4f(x, flare, height, nearest);
  };

  /** The nearest drop that a ray meets: which way it faces there, and how far off it is. */
  const dropAt = (origin: d.v3f, direction: d.v3f) => {
    'use gpu';
    let found = d.vec4f(0, 1, 0, -1);
    const at = stream.$.at;
    const shape = water.shapeAt(uvOf(at));
    const base = d.vec3f(at.x, std.max(shape.x, shape.y), at.y);
    const middle = base + d.vec3f(0, 0.12, 0) - origin;
    const passing = std.length(middle - direction * std.dot(middle, direction));
    if (passing > 0.42) return found;
    for (let k = 0; k < DROPS; k++) {
      const clock = stream.$.time / FLIGHT + d.f32(k) * 0.618;
      const t = std.fract(clock);
      randf.seed2(d.vec2f(std.floor(clock), d.f32(k)));
      const turn = randf.sample() * 2 * Math.PI;
      const reach = 0.08 + randf.sample() * 0.2;
      const rise = 0.35 + randf.sample() * 0.65;
      const way = d.vec2f(std.cos(turn), std.sin(turn)) * (0.03 + reach * t);
      const center = base + d.vec3f(way.x, rise * t * (1 - t), way.y);
      const radius = (0.006 + randf.sample() * 0.009) * (1 - t * 0.3);
      const off = origin - center;
      const b = std.dot(off, direction);
      const inside = b * b - std.dot(off, off) + radius * radius;
      if (inside > 0) {
        const along = -b - std.sqrt(inside);
        if (found.w < 0 || along < found.w) {
          found = d.vec4f((off + direction * along) / radius, along);
        }
      }
    }
    return found;
  };

  const drawing = passes.drawing({
    ...passes.fullScreen,
    label: 'stream',
    blend: pipelines.blend.over,
    pixelOf: (corner) => {
      'use gpu';
      const nothing = Seen({ color: d.vec4f(), depth: 1 });
      if (stream.$.flow <= 0) return nothing;
      const uv = aa.unjitter(corner.uv);
      const camera = cameras.current.$;
      const ray = cameras.rayOf(camera, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
      const origin = ray.origin;
      const direction = ray.direction;
      let along = d.f32(-1);
      let color = d.vec4f();

      const rope = ropeAt(origin, direction);
      if (rope.w > 0) {
        along = rope.w;
        const edge = std.abs(rope.x);
        // The rope twists as it falls, so no line runs down all of it
        const twist = rope.z * 9 + stream.$.time * 13;
        const glancing = 0.5 + 0.5 * std.sin(twist) * std.sin(rope.z * 4.3 + stream.$.time * 7);
        const dark = std.smoothstep(0.5, 1, edge) * (0.14 + 0.24 * glancing);
        // A bright line down one side, where the window bends through it, and its echo
        const line = std.smoothstep(0.42, 0, std.abs(rope.x + 0.3 + 0.16 * std.sin(twist * 0.7)));
        const echo = std.smoothstep(0.2, 0, std.abs(rope.x - 0.6));
        const light =
          SUNLIGHT * (line * (0.1 + 0.24 * glancing) + echo * 0.05) + d.vec3f(0.08, 0.07, 0.06);
        color = d.vec4f(d.vec3f(0.1, 0.075, 0.055) * dark + light, 0.07 + dark * 0.9 + line * 0.14);
      }
      color *= 1 - std.max(0, rope.y) * 0.85;
      if (stream.$.front <= 0.1 && stream.$.tail > 0.1) {
        const drop = dropAt(origin, direction);
        if (drop.w > 0 && (along < 0 || drop.w < along)) {
          along = drop.w;
          const facing = std.saturate(-std.dot(direction, drop.xyz));
          const mirrored = std.reflect(direction, drop.xyz);
          const point = d.vec3f(stream.$.at.x, RIM * 0.5, stream.$.at.y);
          const shine = seenFrom(point, mirrored, 0.05) * (0.05 + 0.5 * std.pow(1 - facing, 3));
          // Light gathers on the far side of a drop
          const gathered = std.pow(std.saturate(-std.dot(drop.xyz, SUN) * 0.5 + 0.5), 3);
          const alpha = std.mix(0.45, 0.8, 1 - facing);
          color = d.vec4f(SPILT * (0.5 + gathered * 3) * alpha + shine, alpha);
        }
      }
      if (along < 0) return nothing;
      const clip = camera.viewProjection * d.vec4f(origin + direction * along, 1);
      return Seen({ color, depth: std.saturate(clip.z / clip.w) });
    },
    depthOf: (seen) => {
      'use gpu';
      return seen.depth;
    },
  });

  return { drawing, stream };
}

export type Stream = ReturnType<typeof createStream>;

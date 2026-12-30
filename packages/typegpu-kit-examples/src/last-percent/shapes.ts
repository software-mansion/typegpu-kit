// What stands in the room, as distances: the glass battery, its terminal, the plug and the cable

import { sdBezier, sdRoundedBox2d, sdRoundedBox3d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';

/** The battery: its middle, half its size, and half the size of the picture inside. */
export const BATTERY = { x: -0.58, y: 1.13 };
export const OUTER = d.vec3f(2.34, 1.1, 0.42);
export const CORNER = 0.52;
const BEVEL = 0.13;
export const INNER = d.vec2f(2.16, 0.9);
export const INNER_CORNER = 0.36;
/** The picture stands this far behind the battery's middle. */
export const BACK = -0.22;

export const Room = d.struct({
  eye: d.vec3f,
  right: d.vec3f,
  up: d.vec3f,
  forward: d.vec3f,
  /** Tangents of half the view's width and height. */
  lens: d.vec2f,
  plug: d.vec3f,
  /** The battery's shove to the side. */
  shove: d.f32,
  /** The sun's place on the picture in the room, and the picture's exposure. */
  sun: d.vec2f,
  exposure: d.f32,
  /** The rim's own light as the charge runs out. */
  ember: d.vec3f,
  /** The plug's own light: a glimmer on its way, and 1 as it goes home. */
  spark: d.f32,
  /** The whole rim's red pulse on the last per cent. */
  alarm: d.f32,
  /** Where the surge runs along the rim, from the terminal to the left. */
  surge: d.f32,
  /** The number's paint, and how much of it glows by itself. */
  paint: d.vec4f,
  /** The number's corner on the wall, and its height. */
  number: d.vec3f,
  /** How much of the number shows, and its mip level. */
  ink: d.vec2f,
  charging: d.f32,
  /** A pixel's size at the battery. */
  pixel: d.f32,
  time: d.f32,
});

const Solid = d.struct({ distance: d.f32, kind: d.f32 });
export const [METAL, PLUG, COLLAR, CABLE] = [0, 1, 2, 3];

const nearer = tgpu.fn(
  [Solid, d.f32, d.f32],
  Solid,
)((a, distance, kind) => {
  'use gpu';
  if (distance < a.distance) {
    return Solid({ distance, kind });
  }
  return Solid(a);
});

export const glassAt = (p: d.v3f) => {
  'use gpu';
  const flat = sdRoundedBox2d(p.xy, OUTER.xy - BEVEL, CORNER - BEVEL);
  const q = d.vec2f(flat, std.abs(p.z) - OUTER.z + BEVEL);
  return std.min(std.max(q.x, q.y), 0) + std.length(std.max(q, d.vec2f())) - BEVEL;
};

export const glassNormal = (p: d.v3f) => {
  'use gpu';
  const e = d.vec2f(1, -1) * 0.002;
  return std.normalize(
    e.xyy * glassAt(p + e.xyy) +
      e.yyx * glassAt(p + e.yyx) +
      e.yxy * glassAt(p + e.yxy) +
      e.xxx * glassAt(p + e.xxx),
  );
};

export function createShapes(room: TgpuUniform<typeof Room>) {
  const centre = () => {
    'use gpu';
    return d.vec3f(BATTERY.x + room.$.shove, BATTERY.y, 0);
  };

  const solids = (p: d.v3f) => {
    'use gpu';
    const c = centre();
    const terminal = p - c - d.vec3f(OUTER.x + 0.1, 0, 0);
    let hit = Solid({
      distance: sdRoundedBox3d(terminal, d.vec3f(0.17, 0.4, 0.27), 0.08),
      kind: METAL,
    });
    const at = room.$.plug;
    const q = p - at;
    // The plug's face takes the terminal; ribs for the fingers
    const ribs =
      0.012 *
      std.smoothstep(-0.4, 0.4, std.sin(q.x * 52)) *
      std.smoothstep(0.02, 0.08, q.x) *
      std.smoothstep(0.34, 0.28, q.x);
    hit = nearer(hit, sdRoundedBox3d(q, d.vec3f(0.34, 0.46, 0.32), 0.13) + ribs, PLUG);
    hit = nearer(
      hit,
      sdRoundedBox3d(q + d.vec3f(0.33, 0, 0), d.vec3f(0.055, 0.455, 0.305), 0.05),
      COLLAR,
    );
    const neck = std.length(q.yz) - std.mix(0.17, 0.095, std.saturate((q.x - 0.34) / 0.34));
    hit = nearer(hit, std.max(neck + 0.01 * std.sin(q.x * 75), std.abs(q.x - 0.5) - 0.19), PLUG);
    // The cable falls to the table in the plug's own plane, and runs off
    const tail = at.xy + d.vec2f(0.62, 0);
    const reach = 0.5 + at.y * 0.35;
    const middle = d.vec2f(tail.x + reach + 0.14, std.mix(0.075, at.y, 0.5));
    const line = sdBezier(p.xy, tail, d.vec2f(tail.x + reach, at.y + 0.001), middle);
    const far = sdBezier(
      p.xy,
      middle,
      d.vec2f(tail.x + reach + 0.28, 0.074),
      d.vec2f(tail.x + reach + 3, 0.075),
    );
    const cable = std.length(d.vec2f(std.min(line, far), p.z - at.z)) - 0.075;
    hit = nearer(hit, cable, CABLE);
    return hit;
  };

  const solidNormal = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.002;
    return std.normalize(
      e.xyy * solids(p + e.xyy).distance +
        e.yyx * solids(p + e.yyx).distance +
        e.yxy * solids(p + e.yxy).distance +
        e.xxx * solids(p + e.xxx).distance,
    );
  };

  return { centre, solids, solidNormal };
}

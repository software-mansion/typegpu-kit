import { srgbToLinear } from '@typegpu/color';
import { d, std, tgpu } from 'typegpu';

const linear = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const unit = (x: number, y: number, z: number) => {
  const length = Math.hypot(x, y, z);
  return d.vec3f(x / length, y / length, z / length);
};

/** Direction to the low sun, and its light. */
export const SUN = unit(0.4, 0.2, -0.88);
export const SUNLIGHT = d.vec3f(3.3, 1.9, 0.86);
/** Light of the open sky from above, and of the lit meadow from below. */
export const SKYLIGHT = d.vec3f(0.26, 0.34, 0.56);
export const BOUNCE = d.vec3f(0.2, 0.17, 0.09);

const ZENITH = linear(0.16, 0.31, 0.5);
const HIGH = linear(0.36, 0.52, 0.66);
const LOW = linear(0.88, 0.66, 0.62);
const RIM = linear(1, 0.72, 0.5);

/** Clear evening air in a direction: gold round the sun, rose along the horizon, blue above. */
export const clearSky = (direction: d.v3f) => {
  'use gpu';
  const up = std.max(direction.y, 0);
  const sun = std.max(std.dot(direction, SUN), 0);
  const flat = std.normalize(d.vec2f(direction.x, direction.z));
  const side = std.dot(flat, std.normalize(d.vec2f(SUN.x, SUN.z))) * 0.5 + 0.5;
  let color = std.mix(HIGH, ZENITH, std.smoothstep(0.12, 0.62, up));
  const warm = std.mix(LOW * 0.72, RIM * 1.35, side ** 3);
  color = std.mix(warm, color, std.smoothstep(-0.02, 0.2 + 0.1 * side, up) ** 0.75);
  color += d.vec3f(1.1, 0.5, 0.16) * (std.pow(sun, 7) * 0.38);
  color += d.vec3f(1.5, 0.85, 0.36) * (std.pow(sun, 60) * 0.7);
  return color;
};

/** The sky in a direction, with its clouds: `clearSky` until the scene fills it with its own. */
export const skyOf = tgpu.slot<(direction: d.v3f) => d.v3f>(clearSky);

/** Light of a surface at `world` once it has crossed the air to `eye`. */
export const hazed = (color: d.v3f, world: d.v3f, eye: d.v3f) => {
  'use gpu';
  const toward = world - eye;
  const far = std.length(toward);
  const ray = toward / std.max(far, 1e-3);
  // The air is thicker low over the land
  const height = std.max((world.y + eye.y) * 0.5, 0);
  const thick = 0.0027 * std.exp(-height * 0.02) + 0.0004;
  const through = std.exp(-far * thick);
  const level = std.normalize(d.vec3f(ray.x, std.max(ray.y, 0.03), ray.z));
  const air = clearSky(level) * d.vec3f(0.7, 0.68, 0.84);
  return std.mix(
    air,
    color,
    d.vec3f(std.pow(through, 1), std.pow(through, 1.15), std.pow(through, 1.4)),
  );
};

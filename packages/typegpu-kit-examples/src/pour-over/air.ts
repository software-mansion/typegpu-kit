import { d, std } from 'typegpu';
import { hex, RIM, RIM_RADIUS, SUN } from './relief.ts';

// The kitchen's light: a sash window behind the filter, a pale ceiling and the paper's own glow

export const SUNLIGHT = d.vec3f(4.2, 3.57, 2.77);
const CEILING = d.vec3f(0.62, 0.58, 0.54);
const COUNTER = d.vec3f(0.3, 0.22, 0.16);
export const PAPER = hex(0xf3e6cf);

/** The window: its way from the filter, half its size at one unit away, and its light. */
const WINDOW = std.normalize(d.vec3f(-0.24, 0.8, -0.6));
const ACROSS = std.normalize(std.cross(d.vec3f(0, 1, 0), WINDOW));
const UPWARDS = std.cross(WINDOW, ACROSS);
const PANE = d.vec2f(0.3, 0.36);
const PANE_LIGHT = d.vec3f(9, 8.46, 7.56);
/** Half the width of the bars between its panes. */
const BAR = 0.018;

/** Light that arrives from a direction. `blur` softens the window for rougher surfaces. */
export const roomFrom = (direction: d.v3f, blur: number) => {
  'use gpu';
  const wall = std.mix(COUNTER, CEILING, std.smoothstep(-0.3, 0.8, direction.y));
  const facing = std.dot(direction, WINDOW);
  if (facing <= 0.05) return wall;
  const at = d.vec2f(std.dot(direction, ACROSS), std.dot(direction, UPWARDS)) / facing;
  const inside = std.min(PANE.x - std.abs(at.x), PANE.y - std.abs(at.y));
  const bars = std.min(std.abs(at.x), std.abs(at.y + 0.05)) - BAR;
  const lit = std.smoothstep(-blur, blur, inside);
  const barred = std.mix(1, std.smoothstep(-blur, blur, bars), std.saturate(1.2 - blur * 5));
  return wall + PANE_LIGHT * (lit * barred);
};

/** What a point inside the filter sees along `direction`: the room, or the lit paper wall. */
export const seenFrom = (point: d.v3f, direction: d.v3f, blur: number) => {
  'use gpu';
  const rise = std.max(0.001, direction.y);
  const out = std.length(point.xz + direction.xz * ((RIM - point.y) / rise));
  const wall = PAPER * std.mix(0.42, 0.95, std.saturate(direction.z * 0.5 + 0.5));
  return std.mix(
    roomFrom(direction, blur),
    wall,
    std.smoothstep(-0.02 - blur * 0.3, 0.02 + blur * 0.3, out - RIM_RADIUS),
  );
};

/** Soft light from all around on a surface facing `normal`. */
export const softLight = (normal: d.v3f) => {
  'use gpu';
  const up = std.saturate(normal.y * 0.5 + 0.5);
  const side = std.saturate(std.dot(normal, SUN) * 0.5 + 0.5);
  return std.mix(d.vec3f(0.42, 0.32, 0.24), d.vec3f(0.78, 0.72, 0.66), up) * (0.55 + 0.45 * side);
};

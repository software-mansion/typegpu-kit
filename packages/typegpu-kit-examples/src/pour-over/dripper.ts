import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { PAPER, roomFrom, softLight, SUNLIGHT } from './air.ts';
import { hex, RIM, RIM_RADIUS, SLOPE, SUN } from './relief.ts';

// The dripper and the page it stands on, seen round the outside of the filter. All of it is
// turned about the middle, so distances are measured in a slice: radius across, height up

/** Height of the page under the dripper. */
export const PAGE = -0.92;
export const PAGE_COLOR = hex(0xe9dcc6);
const GLAZE = hex(0xd93a14);
/** The glazed lip round the paper: its middle, half its size and its rounding. */
const LIP = { at: d.vec2f(1.475, 0.3), half: d.vec2f(0.115, 0.04), round: 0.036 };
/** The saucer it stands on. */
const FOOT = { at: d.vec2f(1.05, PAGE + 0.05), half: d.vec2f(0.62, 0.035), round: 0.03 };
/** The handle, a ring standing on its edge out along this way. */
const HANDLE = {
  way: std.normalize(d.vec2f(0.86, 0.5)),
  out: 1.72,
  y: -0.02,
  ring: 0.27,
  tube: 0.075,
};
const STEPS = 72;
/** Radius of a drum that holds all of it. */
const REACH = 2.1;

/** Distance to a rounded box in a slice. */
const boxAt = (at: d.v2f, half: d.v2f, round: number) => {
  'use gpu';
  const q = std.abs(at) - half + round;
  return std.length(std.max(q, d.vec2f())) + std.min(0, std.max(q.x, q.y)) - round;
};

/** Distance to the paper's shell in a slice. */
const shellAt = (at: d.v2f) => {
  'use gpu';
  const along = std.normalize(d.vec2f(1, SLOPE));
  const from = at - d.vec2f(RIM_RADIUS, RIM);
  const down = std.min(0, std.dot(from, along));
  return std.length(from - along * down) - 0.008;
};

/** Distance to the glazed parts. */
const glazeAt = (point: d.v3f) => {
  'use gpu';
  const slice = d.vec2f(std.length(point.xz), point.y);
  const lip = boxAt(slice - LIP.at, LIP.half, LIP.round);
  const wall = shellAt(slice + d.vec2f(-0.045, 0.3)) - 0.02;
  const foot = boxAt(slice - FOOT.at, FOOT.half, FOOT.round);
  const along = std.dot(point.xz, HANDLE.way) - HANDLE.out;
  const across = std.dot(point.xz, d.vec2f(-HANDLE.way.y, HANDLE.way.x));
  const round = std.length(d.vec2f(along, point.y - HANDLE.y)) - HANDLE.ring;
  const handle = std.length(d.vec2f(round, across * 0.75)) - HANDLE.tube;
  const joined = std.min(lip, wall);
  const near = std.max(0.07 - std.abs(joined - handle), 0) / 0.07;
  return std.min(std.min(joined, handle) - near * near * 0.0175, foot);
};

const outsideAt = (point: d.v3f) => {
  'use gpu';
  const paper = shellAt(d.vec2f(std.length(point.xz), point.y));
  return std.min(paper, std.min(glazeAt(point), point.y - PAGE));
};

const normalAt = (point: d.v3f) => {
  'use gpu';
  const e = d.vec2f(1, -1) * 0.0015;
  return std.normalize(
    e.xyy * outsideAt(point + e.xyy) +
      e.yyx * outsideAt(point + e.yyx) +
      e.yxy * outsideAt(point + e.yxy) +
      e.xxx * outsideAt(point + e.xxx),
  );
};

/** The nearest a ray comes to the middle's axis on its way over a stretch. */
const nearestOf = (point: d.v3f, direction: d.v3f, most: number) => {
  'use gpu';
  const flat = std.dot(direction.xz, direction.xz);
  const along = std.clamp(-std.dot(point.xz, direction.xz) / flat, 0, most);
  return std.length(point.xz + direction.xz * along);
};

/** The sun's share at a point outside, with a penumbra as wide as the window makes it. */
const shadeAt = (point: d.v3f) => {
  'use gpu';
  if (nearestOf(point, SUN, (RIM - point.y) / SUN.y) > REACH + 0.3) return d.f32(1);
  let light = d.f32(1);
  // Each pixel starts elsewhere, so that the steps show as grain and not as bands
  randf.seed3(point * 61.3);
  let along = 0.02 + 0.13 * randf.sample();
  for (let i = 0; i < 26; i++) {
    const near = std.min(
      glazeAt(point + SUN * along),
      shellAt(d.vec2f(std.length(point.xz + SUN.xz * along), point.y + SUN.y * along)),
    );
    light = std.min(light, 0.5 + (0.5 * near) / (0.09 * along + 0.004));
    along += std.clamp(near * 0.8, 0.035, 0.22);
    if (light < 0.01 || along > 3.4) break;
  }
  const s = std.saturate(light);
  return s * s * (3 - 2 * s);
};

/** The way along a ray to what stands outside the filter. */
export const reachOutside = (origin: d.v3f, direction: d.v3f, start: number) => {
  'use gpu';
  const from = origin + direction * start;
  const down = (PAGE - from.y) / direction.y;
  // Most of the page lies clear of the dripper
  if (nearestOf(from, direction, down) > REACH) return start + down;
  let along = start;
  for (let i = 0; i < STEPS; i++) {
    const near = outsideAt(origin + direction * along);
    along += near;
    if (near < 0.0007 * along) break;
  }
  return along;
};

/** Colour of the paper's cut edge, the glaze or the page at a point. */
export const colorOutside = (point: d.v3f, direction: d.v3f) => {
  'use gpu';
  const slice = d.vec2f(std.length(point.xz), point.y);
  const glaze = glazeAt(point);
  const paper = shellAt(slice);
  const page = point.y - PAGE;
  if (page < std.min(glaze, paper)) {
    // The page is flat print: only the shadows of what stands on it darken it
    const near = std.saturate(glazeAt(point + d.vec3f(0, 0.16, 0)) / 0.3);
    const shade = std.mix(0.42, 1, shadeAt(point + d.vec3f(0, 0.01, 0))) * std.mix(0.72, 1, near);
    return PAGE_COLOR * std.mix(d.vec3f(0.86, 0.72, 0.62) * shade, d.vec3f(1), shade);
  }
  const normal = normalAt(point);
  const sun = std.saturate(std.dot(normal, SUN)) * shadeAt(point + normal * 0.012);
  if (paper < glaze) {
    return PAPER * (SUNLIGHT * (sun * 0.24) + softLight(normal) * 0.72);
  }
  const mirrored = std.reflect(direction, normal);
  const facing = std.saturate(-std.dot(direction, normal));
  const fresnel = 0.04 + 0.96 * std.pow(1 - facing, 5);
  const inside = std.saturate(glazeAt(point + normal * 0.1) / 0.1);
  const lifted = std.smoothstep(-0.75, 0.25, point.y);
  const body =
    GLAZE * (SUNLIGHT * (sun * 0.26) + softLight(normal) * (0.8 * inside)) * (0.35 + 0.65 * lifted);
  return body + std.min(roomFrom(mirrored, 0.012), d.vec3f(2.4)) * (fresnel * inside * lifted);
};

import * as sdf from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { APPEARANCE, NOTIFICATIONS, REFRESH, VOLUME } from './layout.ts';

/** Distance to the part of a ring of `radius` whose angle from `aim` stays under `cos`'s. */
const arc = (q: d.v2f, radius: number, width: number, aim: d.v2f, cos: number) => {
  'use gpu';
  const away = std.length(q);
  const ring = std.abs(away - radius) - width;
  const wedge = (cos - std.dot(q, aim) / std.max(away, 0.001)) * away;
  return std.max(ring, wedge);
};

/** A triangle pointing along `aim`, `size` from its middle to its tip. */
const arrow = (q: d.v2f, aim: d.v2f, size: number) => {
  'use gpu';
  const along = std.dot(q, aim);
  const across = std.abs(q.x * aim.y - q.y * aim.x);
  return std.max(-along - size * 0.5, along * 0.5 + across * 0.87 - size * 0.5);
};

const refresh = (q: d.v2f) => {
  'use gpu';
  const flipped = q * std.sign(q.y + 0.0001);
  const half = arc(flipped, 0.48, 0.085, d.vec2f(0.17, 0.985), 0.12);
  return std.min(half, arrow(flipped - d.vec2f(-0.47, 0.02), d.vec2f(-0.1, -0.995), 0.26));
};

const bell = (q: d.v2f) => {
  'use gpu';
  const dome = sdf.sdDisk(q - d.vec2f(0, -0.16), 0.36);
  const body = sdf.sdBox2d(q - d.vec2f(0, 0.07), d.vec2f(0.36, 0.23));
  const brim = sdf.sdRoundedBox2d(q - d.vec2f(0, 0.32), d.vec2f(0.55, 0.075), 0.07);
  const clapper = sdf.sdDisk(q - d.vec2f(0, 0.52), 0.12);
  const knob = sdf.sdDisk(q - d.vec2f(0, -0.55), 0.09);
  return std.min(std.min(std.min(dome, body), brim), std.min(clapper, knob));
};

const speaker = (q: d.v2f) => {
  'use gpu';
  const box = sdf.sdBox2d(q - d.vec2f(-0.44, 0), d.vec2f(0.15, 0.18));
  const cone = std.max(
    std.abs(q.y) * 0.8 - (q.x + 0.55) * 0.6 - 0.02,
    std.max(q.x + 0.06, -q.x - 0.5),
  );
  const east = d.vec2f(1, 0);
  const near = arc(q - d.vec2f(-0.08, 0), 0.33, 0.065, east, 0.62);
  const far = arc(q - d.vec2f(-0.08, 0), 0.62, 0.065, east, 0.62);
  return std.min(std.min(box, cone), std.min(near, far));
};

const contrast = (q: d.v2f) => {
  'use gpu';
  const away = std.length(q);
  return std.min(std.abs(away - 0.5) - 0.075, std.max(away - 0.5, -q.x));
};

const airplane = (q: d.v2f) => {
  'use gpu';
  const side = d.vec2f(std.abs(q.x), q.y);
  const body = sdf.sdLine(q, d.vec2f(0, -0.56), d.vec2f(0, 0.5)) - 0.105;
  const wing = sdf.sdLine(side, d.vec2f(0, -0.06), d.vec2f(0.58, 0.2)) - 0.1;
  const tail = sdf.sdLine(side, d.vec2f(0, 0.42), d.vec2f(0.24, 0.56)) - 0.07;
  return std.min(body, std.min(wing, tail));
};

/** Distance to the symbol of row `k`, for `q` from -1 to 1 across its tile, y down. */
export const symbolOf = (q: d.v2f, k: number) => {
  'use gpu';
  if (k === REFRESH) {
    return refresh(q);
  }
  if (k === NOTIFICATIONS) {
    return bell(q);
  }
  if (k === VOLUME) {
    return speaker(q);
  }
  if (k === APPEARANCE) {
    return contrast(q);
  }
  return airplane(q);
};

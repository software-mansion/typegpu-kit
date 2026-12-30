// The robot from above, and the cat asleep on it: shapes by distance, in units of the robot's radius

import { d, std } from 'typegpu';
import { cover } from './flat.ts';

const BODY = d.vec3f(0.17, 0.19, 0.33);
const RIM = d.vec3f(0.3, 0.33, 0.52);
const LAMP = d.vec3f(0.45, 1, 0.82);
const CRUMBS = d.vec3f(0.5, 0.42, 0.38);
const FUR = d.vec3f(1, 0.62, 0.22);
const STRIPE = d.vec3f(0.87, 0.41, 0.1);
const CREAM = d.vec3f(1, 0.94, 0.84);
const INK = d.vec3f(0.26, 0.13, 0.14);
const BLUSH = d.vec3f(1, 0.47, 0.47);

/** How the pair looks now. */
export const Pose = d.struct({
  heading: d.f32,
  /** The tail's swing and the head's tilt, which lag behind the turns. */
  tail: d.f32,
  /** How far one eye is open, 0 to 1. */
  peek: d.f32,
  /** How dusty the floor ahead is, 0 to 1, and seconds for the brushes. */
  dust: d.f32,
  time: d.f32,
  /** The cat's breathing, 0 to 1. */
  breath: d.f32,
  /** Whether the cat came along. */
  cat: d.f32,
});

const ellipse = (p: d.v2f, r: d.v2f) => {
  'use gpu';
  return (std.length(p / r) - 1) * std.min(r.x, r.y);
};

const segment = (p: d.v2f, a: d.v2f, b: d.v2f) => {
  'use gpu';
  const along = b - a;
  return std.length(p - a - along * std.saturate(std.dot(p - a, along) / std.dot(along, along)));
};

/** An ear: a rounded triangle on both sides of the head, `grow` larger. */
const ears = (p: d.v2f, grow: number) => {
  'use gpu';
  const q = d.vec2f(std.abs(p.x) - 0.27, p.y - 0.27);
  const side = std.max(std.abs(q.x + q.y * 0.08) * 0.88 + q.y * 0.46 - 0.16, -q.y - 0.1);
  return side - grow;
};

const turned = (p: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(p.x * c + p.y * s, p.y * c - p.x * s);
};

/** The cat over `under`, at `p` with y up the screen. */
const cat = (under: d.v3f, p: d.v2f, pose: d.Infer<typeof Pose>, size: number) => {
  'use gpu';
  let color = d.vec3f(under);

  // The tail hangs over the edge and swings after the turns
  const swing = pose.tail;
  const root = d.vec2f(0.45, -0.5);
  const bend = root + d.vec2f(std.cos(0.15 + swing), std.sin(0.15 + swing)) * 0.4;
  const tip = bend + d.vec2f(std.cos(1.1 + swing * 2), std.sin(1.1 + swing * 2)) * 0.36;
  const tail = std.min(segment(p, root, bend), segment(p, bend, tip)) - 0.105;

  const swell = 0.018 * pose.breath;
  const loaf = ellipse(p - d.vec2f(0, -0.26), d.vec2f(0.68 + swell, 0.5 + swell));
  const h = turned(
    p - d.vec2f(0, 0.12 + swell + 0.07 * pose.peek),
    swing * 0.14 - 0.12 * pose.peek,
  );
  const skull = ellipse(h, d.vec2f(0.52, 0.41));
  const head = std.min(skull, ears(h, d.f32(0)));

  // A dark line round the whole cat, then fur
  const line = 0.05;
  color = std.mix(
    color,
    INK,
    cover(std.min(std.min(tail, loaf), std.min(skull, ears(h, 0.01))) - line, size),
  );
  color = std.mix(
    color,
    std.mix(FUR, STRIPE, cover(std.length(p - tip) - 0.17, size)),
    cover(tail, size),
  );
  color = std.mix(color, FUR, cover(loaf, size));
  const flank = std.abs(std.fract(std.abs(p.x) * 5 + p.y * 1.2) - 0.5) / 5 - 0.032;
  const sides = std.max(std.max(flank, loaf + 0.02), 0.36 - std.abs(p.x));
  color = std.mix(color, STRIPE, cover(sides, size));
  // Paws tucked in under the chin
  const paw = ellipse(d.vec2f(std.abs(p.x) - 0.17, p.y + 0.6), d.vec2f(0.15, 0.1));
  color = std.mix(color, INK, cover(paw - 0.025, size));
  color = std.mix(color, CREAM, cover(paw, size));

  color = std.mix(color, INK, cover(head - line * 0.75, size));
  color = std.mix(color, FUR, cover(head, size));
  color = std.mix(color, BLUSH, cover(ears(h, -0.055), size));
  color = std.mix(color, FUR, cover(skull, size));
  const brow =
    std.max(segment(d.vec2f(std.abs(h.x), h.y), d.vec2f(0.1, 0.38), d.vec2f(0.075, 0.24)), skull) -
    0.026;
  const middle = segment(h, d.vec2f(0, 0.4), d.vec2f(0, 0.22)) - 0.026;
  color = std.mix(color, STRIPE, cover(std.min(brow, middle), size));
  const muzzle = ellipse(d.vec2f(std.abs(h.x) - 0.08, h.y + 0.17), d.vec2f(0.13, 0.1));
  color = std.mix(color, CREAM, cover(muzzle, size));
  color = std.mix(
    color,
    BLUSH,
    cover(ellipse(d.vec2f(std.abs(h.x) - 0.34, h.y + 0.12), d.vec2f(0.08, 0.05)), size) * 0.6,
  );

  // Asleep: two closed lids. One opens a little when a room is done
  const e = d.vec2f(std.abs(h.x) - 0.22, h.y - 0.02);
  const lid = std.max(std.abs(std.length(e - d.vec2f(0, 0.06)) - 0.1) - 0.024, e.y - 0.03);
  const open = pose.peek * std.step(0, h.x);
  color = std.mix(color, INK, cover(lid, size) * (1 - std.step(0.15, open)));
  const eye = ellipse(e, d.vec2f(0.15, 0.15 * std.max(open, 0.05)));
  const seen = std.step(0.15, open);
  color = std.mix(color, INK, cover(eye - 0.022, size) * seen);
  color = std.mix(color, d.vec3f(0.72, 0.95, 0.4), cover(eye, size) * seen);
  color = std.mix(color, INK, cover(std.max(ellipse(e, d.vec2f(0.045, 0.12)), eye), size) * seen);

  color = std.mix(color, INK, cover(ellipse(h + d.vec2f(0, 0.1), d.vec2f(0.05, 0.034)), size));
  const smile = d.vec2f(std.abs(h.x) - 0.055, h.y + 0.15);
  color = std.mix(
    color,
    INK,
    cover(std.max(std.abs(std.length(smile) - 0.055) - 0.014, smile.y), size),
  );
  return color;
};

/** The robot and its cat over `under`, at `p` with y up the screen and pixels `size` wide. */
export const pair = (under: d.v3f, p: d.v2f, pose: d.Infer<typeof Pose>, size: number) => {
  'use gpu';
  let color = d.vec3f(under);
  const shadow = std.length(p - d.vec2f(0.12, -0.17));
  color = std.mix(color, color * d.vec3f(0.35, 0.3, 0.5), std.smoothstep(1.2, 0.85, shadow) * 0.6);

  // The robot, turned to where it drives, with crumbs ahead of its two spinning brushes
  const r = std.length(p);
  const q = turned(p, pose.heading);
  const side = d.vec2f(q.x, std.abs(q.y));
  for (let i = 0; i < 7; i++) {
    const k = d.f32(i);
    const run = std.fract(pose.time * 1.6 + k * 0.39);
    const spread = (std.fract(k * 0.618) - 0.5) * 1.5 * (1 - run * 0.5);
    const crumb = d.vec2f(std.cos(spread), std.sin(spread)) * std.mix(1.65, 0.95, run * run);
    const grain = std.length(q - crumb) - 0.055 * (1 - run * 0.4);
    color = std.mix(color, CRUMBS, cover(grain, size) * pose.dust * std.smoothstep(0, 0.2, run));
  }
  const hub = turned(side - d.vec2f(0.68, 0.74), pose.time * 9);
  const petal = std.atan2(hub.y, hub.x) * (3 / (Math.PI * 2));
  const arm = (std.fract(petal + 0.5) - 0.5) * ((Math.PI * 2) / 3);
  const bristle = std.length(hub) * d.vec2f(std.cos(arm), std.sin(arm));
  const brush = std.length(bristle - d.vec2f(std.clamp(bristle.x, 0, 0.27), 0)) - 0.035;
  color = std.mix(color, BODY, cover(brush - 0.03, size));
  color = std.mix(color, d.vec3f(1), cover(brush, size));
  color = std.mix(color, d.vec3f(1), cover(r - 1.06, size));
  color = std.mix(color, RIM, cover(r - 1, size));
  color = std.mix(color, BODY, cover(std.length(q + d.vec2f(0.07, 0)) - 0.88, size));
  const lamp = segment(side, d.vec2f(0.9, 0.18), d.vec2f(0.78, 0.48)) - 0.065;
  color = std.mix(color, LAMP, std.max(cover(lamp, size), std.exp(-std.max(lamp, 0) * 14) * 0.35));
  const button = std.abs(std.length(q + d.vec2f(0.1, 0)) - 0.5) - 0.02;
  color = std.mix(color, RIM, cover(button, size));

  if (pose.cat < 0.5) {
    const dot = std.length(q + d.vec2f(0.1, 0)) - 0.16;
    return std.mix(color, LAMP, cover(dot, size));
  }

  // The cat is a little larger than its seat, and sits up when a room is done
  const near = p / (1.06 + 0.07 * pose.peek) - d.vec2f(0, 0.05);
  return cat(color, near, pose, size / 1.06);
};

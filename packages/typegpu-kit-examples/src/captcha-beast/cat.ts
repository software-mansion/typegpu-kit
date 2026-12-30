// The cat's body as one smooth distance field over its joints, and the ink it leaves on a ray

import { opSmoothUnion } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

/** Joints from the hips to the chest, and to the top of the neck. */
export const BACK = 8;
export const SPINE = BACK + 2;
export const TAIL = 10;
/** How far beside the cat its cover fades out, about two texels. */
const FADE = 0.02;
/** From one dark band of its coat to the next, in board units. */
const BAND = 0.23;
const STEPS = 40;
const LIGHT = std.normalize(d.vec3f(-0.45, 0.8, 0.5));

/** The cat's joints in board units, each with its radius in w. */
export const Body = d.struct({
  /** From the hips to the top of the neck. */
  spine: d.arrayOf(d.vec4f, SPINE),
  /** From the hips to the tip. */
  tail: d.arrayOf(d.vec4f, TAIL),
  /** Four legs, front ones first: where each leaves the body, its middle joint and its paw. */
  legs: d.arrayOf(d.vec4f, 12),
  /** The head's middle, and its radius. */
  head: d.vec4f,
  right: d.vec3f,
  up: d.vec3f,
  ahead: d.vec3f,
  /** Where the pupils sit in the eyes, across and up from -1 to 1. */
  gaze: d.vec2f,
  /** How far the lids are down, 0 to 1. */
  lid: d.f32,
  /** How far the eye on our right is shut beyond that. */
  wink: d.f32,
  /** How wide the pupils are, 0 to 1. */
  pupil: d.f32,
  /** How far the ears lie back, 0 to 1. */
  ears: d.f32,
  /** What a ray must pass through to meet the cat: left, bottom, right and top on the board. */
  bounds: d.vec4f,
  /** The farthest and nearest z of the cat. */
  depth: d.vec2f,
});

interface Fitted {
  readonly spine: readonly d.v4f[];
  readonly legs: readonly d.v4f[];
  readonly tail: readonly d.v4f[];
  readonly head: d.v4f;
  readonly bounds: d.v4f;
  readonly depth: d.v2f;
}
/** Fits the board's rectangle that rays must hit to every joint, as the eye sees it. */
export const fit = (body: Fitted, eye: d.v3f) => {
  const box = [1e3, 1e3, -1e3, -1e3];
  const deep = [1e3, -1e3];
  const add = (point: d.v4f, r: number) => {
    // Its near and its far side lie apart on the board
    for (const z of [point.z - r, point.z + r]) {
      const near = eye.z / (eye.z - z);
      const x = eye.x + (point.x - eye.x) * near;
      const y = eye.y + (point.y - eye.y) * near;
      const reach = r * near + 0.02;
      box[0] = Math.min(box[0]!, x - reach);
      box[1] = Math.min(box[1]!, y - reach);
      box[2] = Math.max(box[2]!, x + reach);
      box[3] = Math.max(box[3]!, y + reach);
    }
    deep[0] = Math.min(deep[0]!, point.z - r);
    deep[1] = Math.max(deep[1]!, point.z + r);
  };
  for (const point of body.spine) add(point, point.w * 1.3);
  for (const point of body.legs) add(point, point.w * 1.6);
  for (const point of body.tail) add(point, point.w * 1.2);
  add(body.head, body.head.w * 1.75);
  body.bounds.x = box[0]!;
  body.bounds.y = box[1]!;
  body.bounds.z = box[2]!;
  body.bounds.w = box[3]!;
  body.depth.x = deep[0]!;
  body.depth.y = deep[1]!;
};

/** What a ray leaves in the source picture. */
export const Mark = d.struct({
  /** Light on black fur, which its characters are lit by. */
  light: d.f32,
  eye: d.f32,
  nose: d.f32,
  covered: d.f32,
  /** How far the cat's surface is in front of the bars. */
  z: d.f32,
});

/** Distance to a bone whose joints hold their radii in w. */
const bone = (p: d.v3f, a: d.v4f, b: d.v4f) => {
  'use gpu';
  const along = b.xyz - a.xyz;
  const from = p - a.xyz;
  const h = std.saturate(std.dot(from, along) / std.max(std.dot(along, along), 1e-5));
  return std.length(from - along * h) - std.mix(a.w, b.w, h);
};

export function createCat(root: TgpuRoot) {
  const body = root.createUniform(Body);

  /** A point in the head's own space, in its radii: x to the right, y up and z out of the face. */
  const inHead = (p: d.v3f) => {
    'use gpu';
    const from = p - body.$.head.xyz;
    return (
      d.vec3f(std.dot(from, body.$.right), std.dot(from, body.$.up), std.dot(from, body.$.ahead)) /
      body.$.head.w
    );
  };

  const headAt = (p: d.v3f) => {
    'use gpu';
    const q = inHead(p);
    const skull = std.length(q * d.vec3f(0.86, 1.05, 1)) - 0.97;
    // Cheeks and muzzle push the face wider and forward
    const side = d.vec3f(std.abs(q.x), q.yz);
    const cheek = std.length(side - d.vec3f(0.5, -0.34, 0.4)) - 0.5;
    const muzzle = std.length(side - d.vec3f(0.16, -0.4, 0.86)) - 0.22;
    let near = opSmoothUnion(skull, cheek, 0.25);
    near = opSmoothUnion(near, muzzle, 0.14);
    const back = body.$.ears;
    const base = d.vec3f(0.62, 0.62, -0.05);
    const tip = d.vec3f(0.9 + back * 0.45, 1.5 - back * 0.55, -0.12 - back * 0.3);
    const along = tip - base;
    const from = side - base;
    const h = std.saturate(std.dot(from, along) / std.dot(along, along));
    const off = from - along * h;
    const ear = std.length(off * d.vec3f(1, 1, 1.5)) - std.mix(0.4, 0.04, h);
    near = opSmoothUnion(near, ear * 0.75, 0.1);
    return near * body.$.head.w * 0.9;
  };

  /** Distance to the cat. */
  const catAt = (p: d.v3f) => {
    'use gpu';
    let trunk = d.f32(1e3);
    for (const i of tgpu.unroll(std.range(SPINE - 1))) {
      trunk = opSmoothUnion(trunk, bone(p, body.$.spine[i]!, body.$.spine[i + 1]!), 0.05);
    }
    for (const i of tgpu.unroll(std.range(4))) {
      const top = body.$.legs[i * 3]!;
      const middle = body.$.legs[i * 3 + 1]!;
      const paw = body.$.legs[i * 3 + 2]!;
      const leg = std.min(bone(p, top, middle), bone(p, middle, paw));
      const toes =
        std.length((p - paw.xyz - d.vec3f(0, 0.004, 0.012)) * d.vec3f(0.85, 1.2, 1)) - paw.w * 1.28;
      trunk = opSmoothUnion(trunk, std.min(leg, toes), 0.045);
    }
    let tail = d.f32(1e3);
    for (const i of tgpu.unroll(std.range(TAIL - 1))) {
      tail = std.min(tail, bone(p, body.$.tail[i]!, body.$.tail[i + 1]!));
    }
    trunk = opSmoothUnion(trunk, tail, 0.03);
    return opSmoothUnion(trunk, headAt(p), 0.05);
  };

  /** Whether an eye is at a point of the face, its iris in x, its pupil in y and its socket in z. */
  const eyesAt = (q: d.v3f) => {
    'use gpu';
    const at = d.vec2f((std.abs(q.x) - 0.46) / 0.37, (q.y - 0.06) / 0.42);
    const tilted = at.y - (at.x - 0.1) * 0.12;
    const round = 1 - std.smoothstep(0.86, 1.02, std.length(d.vec2f(at.x, tilted)));
    const lid = std.max(body.$.lid, body.$.wink * 1.1 * std.step(0, q.x));
    // The upper lid comes down, and slants inwards when the cat is pleased with itself
    const open = std.step(tilted, 1 - lid * 2 - at.x * 0.12 * lid);
    const look = d.vec2f(at.x * std.sign(q.x) - body.$.gaze.x * 0.3, tilted - body.$.gaze.y * 0.28);
    const wide = std.mix(0.2, 0.62, body.$.pupil);
    const slit = 1 - std.smoothstep(0.85, 1.1, std.length(look / d.vec2f(wide, 0.82)));
    // Shut, it is a line that curves down, for a cat that sleeps or is content
    const line = std.abs(tilted + 0.3 - at.x * at.x * 0.55) - 0.2;
    const shut = std.smoothstep(0.85, 1, lid) * std.step(std.abs(at.x), 0.95);
    const closed = shut * (1 - std.smoothstep(0, 0.08, line));
    const eye = std.max(round * open, closed) * std.step(0.1, q.z);
    return d.vec3f(eye, eye * slit * (1 - closed), std.max(eye, round * shut));
  };

  /** How dark the bands across the back are at a point of the body. */
  const bandsAt = (p: d.v3f) => {
    'use gpu';
    let nearest = d.f32(1e3);
    let along = d.f32(0);
    let before = d.f32(0);
    for (const i of tgpu.unroll(std.range(BACK - 1))) {
      const from = body.$.spine[i]!.xyz;
      const way = body.$.spine[i + 1]!.xyz - from;
      const long = std.max(std.length(way), 1e-4);
      const h = std.saturate(std.dot(p - from, way) / (long * long));
      const off = std.distance(p, from + way * h);
      if (off < nearest) {
        nearest = off;
        along = before + h * long;
      }
      before += long;
    }
    const band = std.abs(std.fract(along / BAND) - 0.5) * 2;
    return std.smoothstep(0.62, 0.74, band) * std.smoothstep(0.24, 0.2, nearest);
  };

  /** Follows a ray from the eye to the cat. */
  const meet = (from: d.v3f, way: d.v3f, board: d.v2f) => {
    'use gpu';
    const bounds = body.$.bounds;
    if (board.x < bounds.x || board.y < bounds.y || board.x > bounds.z || board.y > bounds.w) {
      return Mark();
    }
    let t = (body.$.depth.y - from.z) / way.z;
    const last = (body.$.depth.x - from.z) / way.z;
    let hit = false;
    let closest = d.f32(1);
    let beside = d.f32(0);
    for (let i = d.u32(0); i < STEPS; i++) {
      const near = catAt(from + way * t);
      if (near < 0.0025) {
        hit = true;
        break;
      }
      if (near < closest) {
        closest = near;
        beside = from.z + way.z * t;
      }
      t += near;
      if (t > last) {
        break;
      }
    }
    if (!hit) {
      // Rays that pass close fade out, so that the outline is smooth between texels
      return Mark({
        light: 0,
        eye: 0,
        nose: 0,
        covered: std.saturate(1 - closest / FADE),
        z: beside,
      });
    }
    const p = from + way * t;
    const e = d.vec2f(1, -1) * 0.004;
    const normal = std.normalize(
      e.xyy * catAt(p + e.xyy) +
        e.yyx * catAt(p + e.yyx) +
        e.yxy * catAt(p + e.yxy) +
        e.xxx * catAt(p + e.xxx),
    );
    // Black fur shines along the back and the edges, so its characters thin out over the belly
    const facing = std.saturate(-std.dot(normal, way));
    const lit = std.saturate(std.dot(normal, LIGHT) * 0.6 + 0.4);
    let light = 0.1 + 0.62 * lit ** 3 + 0.42 * std.smoothstep(0.5, 0.1, facing) * lit;

    let eye = d.f32(0);
    let nose = d.f32(0);
    const q = inHead(p);
    const face = headAt(p) < 0.006;
    if (!face) {
      light *= 1 - bandsAt(p) * 0.85;
    }
    if (face && q.z > 0) {
      const eyes = eyesAt(q);
      eye = eyes.x - eyes.y;
      light *= 1 - eyes.z;
      nose = std.smoothstep(0.03, -0.02, std.length(d.vec2f(q.x, (q.y + 0.27) * 1.3)) - 0.13);
      const mouth = std.abs(std.length(d.vec2f(std.abs(q.x) - 0.17, q.y + 0.45)) - 0.17);
      if (q.y < -0.45) {
        light = std.max(light * 0.4, std.smoothstep(0.08, 0.03, mouth));
      }
    }
    return Mark({ light, eye, nose, covered: 1, z: p.z });
  };

  return { body, meet };
}
export type Cat = ReturnType<typeof createCat>;

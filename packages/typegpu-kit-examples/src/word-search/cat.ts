// CAT: black, with a white bib and socks, that sits up out of the page and minds the pen

import { opSmoothUnion } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { pose, type Creature, type Pose } from './figures.ts';
import { blob, capsule, turnX, turnY, turnZ } from './shapes.ts';

const [FUR, EYE, NOSE] = [0, 1, 2];
const HEAD = d.vec3f(0, 0.38, 0.2);
/** How far in front of it a raised paw is. */
const REACHES = 0.62;
/** Less than no ink, for what stays bare paper even in the shade. */
const CLEAN = -0.45;
/** How much bigger its head is than a cat's, for the face to be read in letters. */
const BIG = 1.36;

/** How a cat holds itself, as `field` reads it. */
export const catPose = (held: {
  /** Where it looks, across and up. */
  look: readonly [number, number];
  /** How far its pupils slide after what it watches, from -1 to 1. */
  gaze: number;
  tail: number;
  /** Where its paw goes, across and up, and how far it is raised. */
  paw: readonly [number, number];
  raised: number;
  /** How low its head is. */
  crouch: number;
}): Pose => ({
  a: [...held.look, held.tail, held.gaze],
  b: [...held.paw, held.raised, held.crouch],
});

/** Where its raised paw is, across and up, and how far in front of it. */
export const pawOf = ({ b: [x, y] }: Pose) => [x, y, REACHES] as const;

/** A point in the frame of its head, which turns to look. */
const inHead = (p: d.v3f) => {
  'use gpu';
  const look = pose.$.a.xy;
  let q = p - HEAD - d.vec3f(look.x * 0.05, look.y * 0.03 - pose.$.b.w * 0.07, 0);
  q = turnZ(q, look.x * 0.1);
  q = turnY(q, look.x * 0.34);
  return turnX(q, look.y * 0.35) / BIG;
};

const field = (p: d.v3f) => {
  'use gpu';
  const bound = std.length(p * d.vec3f(0.9, 0.86, 1)) - 1.15;
  if (bound > 0.3) return d.vec2f(bound, 0);
  const swing = pose.$.a.z;
  const low = pose.$.b.w * 0.14;
  const two = d.vec3f(std.abs(p.x), p.y, p.z);
  let body = blob(p - d.vec3f(0, -0.46, -0.04), d.vec3f(0.36, 0.44, 0.32));
  body = opSmoothUnion(
    body,
    blob(p - d.vec3f(0, -0.12 - low, 0.08), d.vec3f(0.25, 0.34, 0.22)),
    0.14,
  );
  body = opSmoothUnion(
    body,
    blob(two - d.vec3f(0.29, -0.68, 0.06), d.vec3f(0.2, 0.22, 0.28)),
    0.06,
  );
  body = opSmoothUnion(body, blob(two - d.vec3f(0.3, -0.86, 0.3), d.vec3f(0.12, 0.06, 0.16)), 0.04);

  // Front legs: one stands, the other reaches
  body = opSmoothUnion(
    body,
    capsule(p, d.vec3f(-0.13, -0.25, 0.22), d.vec3f(-0.14, -0.84, 0.36), 0.105, 0.085),
    0.05,
  );
  const paw = std.mix(d.vec3f(0.14, -0.84, 0.36), d.vec3f(pose.$.b.xy, REACHES), pose.$.b.z);
  const elbow = std.mix(d.vec3f(0.14, -0.5, 0.3), d.vec3f(0.3, -0.2, 0.5), pose.$.b.z);
  body = opSmoothUnion(body, capsule(p, d.vec3f(0.14, -0.2, 0.2), elbow, 0.105, 0.09), 0.05);
  body = opSmoothUnion(body, capsule(p, elbow, paw, 0.09, 0.105), 0.04);

  // A tail that hooks round
  const t1 = d.vec3f(0.62, -0.72 + 0.06 * swing, -0.05);
  const t2 = d.vec3f(0.82 + 0.05 * swing, -0.34 + 0.05 * swing, -0.05);
  const t3 = d.vec3f(0.7 + 0.2 * swing, -0.02, -0.02);
  body = opSmoothUnion(body, capsule(p, d.vec3f(0.2, -0.78, -0.1), t1, 0.08, 0.075), 0.05);
  body = opSmoothUnion(body, capsule(p, t1, t2, 0.075, 0.07), 0.05);
  body = opSmoothUnion(body, capsule(p, t2, t3, 0.07, 0.06), 0.05);

  const q = inHead(p);
  const half = d.vec3f(std.abs(q.x), q.y, q.z);
  let head = blob(q, d.vec3f(0.345, 0.275, 0.26));
  head = opSmoothUnion(
    head,
    blob(half - d.vec3f(0.17, -0.09, 0.08), d.vec3f(0.17, 0.14, 0.16)),
    0.05,
  );
  head = opSmoothUnion(
    head,
    blob(half - d.vec3f(0.06, -0.12, 0.23), d.vec3f(0.095, 0.07, 0.08)),
    0.03,
  );
  // Ears stand like two As
  const ear = capsule(
    d.vec3f(half.x, half.y, half.z * 1.7),
    d.vec3f(0.2, 0.17, 0),
    d.vec3f(0.29, 0.46, 0),
    0.13,
    0.012,
  );
  head = opSmoothUnion(head, ear * 0.8, 0.03);
  let near = d.vec2f(opSmoothUnion(body, head * BIG, 0.05), FUR);
  const eye = std.length(half - d.vec3f(0.16, 0.05, 0.14)) * BIG - 0.148 * BIG;
  if (eye < near.x) near = d.vec2f(eye, EYE);
  const nose = blob(q - d.vec3f(0, -0.055, 0.3), d.vec3f(0.062, 0.044, 0.04)) * BIG;
  if (nose < near.x) near = d.vec2f(nose, NOSE);
  return near;
};

const ink = (p: d.v3f, _normal: d.v3f, part: number) => {
  'use gpu';
  const q = inHead(p);
  const half = d.vec2f(std.abs(q.x), q.y);
  if (part > 1.5) return 1;
  if (part > 0.5) {
    // Round pupils, wide with interest, that slide toward what it watches
    const side = std.sign(q.x);
    const from =
      q.xy - d.vec2f(0.162 * side + pose.$.a.w * 0.04, 0.064) - pose.$.a.xy * d.vec2f(0.026, 0.026);
    const pupil = std.smoothstep(0.069, 0.06, std.length(from * d.vec2f(1.12, 0.9)));
    const glint = std.smoothstep(0.022, 0.014, std.length(from - d.vec2f(-0.03, 0.034)));
    return std.mix(CLEAN, 1, pupil * (1 - glint));
  }
  let dark = d.f32(0.88);
  if (q.y > -0.29 && std.length(q) < 0.6) {
    // White from the brow down round the mouth, the inside of the ears pale
    const blaze = std.smoothstep(0.01, -0.02, half.x - 0.03 - std.max(-0.02 - q.y, 0) * 1.5);
    dark = std.mix(
      dark,
      -0.2,
      blaze * std.smoothstep(0.05, 0.02, q.y) * std.smoothstep(0, 0.1, q.z),
    );
    const inner = std.abs(half.x - 0.24 - (q.y - 0.24) * 0.22) - 0.055 + (q.y - 0.24) * 0.2;
    dark = std.mix(
      dark,
      0.25,
      std.smoothstep(0.01, -0.01, inner) *
        std.smoothstep(0.2, 0.24, q.y) *
        std.smoothstep(-0.05, 0, q.z),
    );
    const mouth = std.abs(std.length(half - d.vec2f(0.05, -0.1)) - 0.05) - 0.016;
    const lip = std.smoothstep(0.012, 0, mouth) * std.smoothstep(-0.095, -0.11, q.y);
    dark = std.max(dark, lip * 0.9 * std.smoothstep(0.1, 0.2, q.z));
    return dark;
  }
  const bib = std.length((p.xy - d.vec2f(0, -0.1)) * d.vec2f(1, 0.55)) - 0.15;
  dark = std.mix(dark, 0, std.smoothstep(0.02, -0.02, bib) * std.smoothstep(0.1, 0.16, p.z));
  const socks = std.smoothstep(-0.68, -0.72, p.y) * std.smoothstep(0.18, 0.24, p.z);
  dark = std.mix(dark, 0.02, socks);
  const tip = std.smoothstep(-0.16, -0.1, p.y) * std.smoothstep(0.5, 0.56, p.x);
  return std.mix(dark, 0.02, tip * std.smoothstep(0.35, 0.3, p.z));
};

export const cat: Creature = { field, ink };

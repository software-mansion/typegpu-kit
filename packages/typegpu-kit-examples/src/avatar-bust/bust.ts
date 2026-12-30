// How a bust is held and where its marble is: the head on its shoulders, bent by its mood, with
// lids, an open mouth and sunglasses added as it is marched

import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import type { createAtlas } from './atlas.ts';
import { BODIES, BODY_BOX, CAST, HEAD_BOX } from './cast.ts';

/** How one bust is held this frame, in pixels, head units and radians. */
export const Bust = d.struct({
  /** The ring's centre in pixels from the top left, pixels per head unit, and how far it draws. */
  place: d.vec4f,
  /** How far the head has come from its rest, and whose it is. */
  shift: d.vec3f,
  who: d.u32,
  /** The head's axes, and how deeply its forehead creases. */
  right: d.vec4f,
  up: d.vec4f,
  front: d.vec4f,
  /** Where the eyes look, in the head's axes, and the pupils' radius. */
  gaze: d.vec4f,
  /** The upper lids' edges, left and right, the lower lids', and the brows' slant. */
  lids: d.vec4f,
  /** The brows' lift, left and right, how far the mouth's corners sink, and the cheeks' puff. */
  brows: d.vec4f,
  /** How open the mouth is, whether it has glasses on, their height, and the ring's highlight. */
  extra: d.vec4f,
});
export const Busts = d.arrayOf(Bust, CAST.length);

/** The ring's radius, how far in front of the wall it is looked at from, and how far a bust comes
 * out of it, in head units. */
export const RING = 1.32;
export const EYE = 6.5;
export const OUT = 3.3;
/** Where a head rests from its ring's centre. */
export const REST = d.vec3f(0, 0.24, -0.1);
/** The joint a head turns about, from its middle. */
export const JOINT = d.vec3f(0, -0.62, -0.2);
/** How far the marble of the neck blends into the head's. */
const NECK = 0.07;
/** The shoulders follow the head out of the ring by these shares. */
export const FOLLOW = d.vec3f(0.7, 0.7, 0.92);
/** The lids' thickness over the eye. */
const LID = 0.022;
/** How far a step may trust the field while the marble is bent. */
export const TRUST = 0.85;

export const Eyes = tgpu.const(
  d.arrayOf(d.vec4f, CAST.length),
  CAST.map(({ eye }) => d.vec4f(eye.at, eye.radius)),
);
const Mouths = tgpu.const(
  d.arrayOf(d.vec4f, CAST.length),
  CAST.map(({ mouth: [x, y, z, wide] }) => d.vec4f(x, y, z, wide)),
);
/** Which of the three pupils a member has, and its shoulders' place in the atlas. */
export const Kinds = tgpu.const(
  d.arrayOf(d.vec4f, CAST.length),
  CAST.map(({ pupil, body }) =>
    d.vec4f(
      pupil === 'round' ? 1 : 0,
      pupil === 'slit' ? 1 : 0,
      pupil === 'bar' ? 1 : 0,
      CAST.length + BODIES[body],
    ),
  ),
);

/** The bell curve every bend of the face fades by. */
const bell = (v: d.v3f) => {
  'use gpu';
  return std.exp(-std.dot(v, v));
};

/** The marble of the bust a pixel draws, posed by `busts`. `choose` it before anything else. */
export function createModel(
  atlas: ReturnType<typeof createAtlas>,
  busts: TgpuUniform<typeof Busts>,
) {
  /** The bust a pixel draws. */
  const chosen = tgpu.privateVar(d.u32);

  const choose = (which: number) => {
    'use gpu';
    chosen.$ = which;
  };

  /** A direction of the wall's space along the head's axes. */
  const turned = (v: d.v3f) => {
    'use gpu';
    const b = busts.$[chosen.$];
    return d.vec3f(std.dot(b.right.xyz, v), std.dot(b.up.xyz, v), std.dot(b.front.xyz, v));
  };

  /** A point of the wall's space in the head's. */
  const headward = (p: d.v3f) => {
    'use gpu';
    return turned(p - REST - JOINT - busts.$[chosen.$].shift) + JOINT;
  };

  /** How far the brow over `x` is raised. */
  const liftAt = (x: number) => {
    'use gpu';
    const b = busts.$[chosen.$];
    return std.mix(b.brows.x, b.brows.y, std.smoothstep(-0.16, 0.16, x));
  };

  /** Undoes the play of the face: where in the still marble a point of the bent face came from. */
  const relaxed = (h: d.v3f) => {
    'use gpu';
    const b = busts.$[chosen.$];
    const eye = Eyes.$[b.who];
    const mouth = Mouths.$[b.who];
    const q = d.vec3f(std.abs(h.x), h.y, h.z);
    const lift = liftAt(h.x);
    const aside = std.clamp((q.x - eye.x) / eye.w, -1, 1);
    const over = q - eye.xyz - d.vec3f(0, eye.w * 1.5, 0.15);
    const brow = (lift + b.lids.w * aside * eye.w * 0.5) * bell(over / (eye.w * 1.5));
    const corner = q - d.vec3f(mouth.w, mouth.yz);
    const sink = b.brows.z * bell(corner / 0.17);
    return d.vec3f(h.x, h.y - brow + sink, h.z);
  };

  /** The sunglasses: lenses, a bridge and arms, as a distance in the head's space. */
  const glassesAt = (h: d.v3f) => {
    'use gpu';
    const b = busts.$[chosen.$];
    const eye = Eyes.$[b.who];
    const g = d.vec3f(std.abs(h.x), h.y - b.extra.z, h.z) - eye.xyz;
    // The lenses wrap a little round the face, their outer corners swept up
    const front = eye.w + 0.075 - 0.3 * g.x * std.max(eye.x, 0.1) - 0.25 * g.x * g.x;
    const wide = d.vec2f(eye.w * 1.22, eye.w * 0.92);
    const sweep = g.y - 0.12 * g.x - 0.02;
    const face = std.abs(d.vec2f(g.x, sweep)) - wide + 0.09;
    const lens = std.length(std.max(face, d.vec2f())) + std.min(std.max(face.x, face.y), 0) - 0.09;
    const slab = std.max(lens, std.abs(g.z - front) - 0.03);
    const bridge = std.length(d.vec2f(g.y - 0.07, g.z - front)) - 0.028;
    const bar = std.max(bridge, g.x);
    const reach = std.clamp(h.z, -0.15, eye.z + eye.w);
    const spread = std.mix(d.f32(0.74), eye.x + eye.w * 1.2, std.saturate(h.z / 0.6));
    const arm = std.length(d.vec3f(std.abs(h.x) - spread, g.y - 0.07, h.z - reach)) - 0.03;
    return std.min(std.min(slab, bar), arm) - 0.012;
  };

  /** The head at a point of its space: the distance to it, and how open the marble there is. */
  const headAt = (h: d.v3f) => {
    'use gpu';
    const b = busts.$[chosen.$];
    const m = relaxed(h);
    const q = d.vec3f(std.abs(m.x), m.y, m.z);
    const outside = std.length(std.max(std.max(HEAD_BOX.low - q, q - HEAD_BOX.high), d.vec3f()));
    if (outside > 0.05) {
      return d.vec2f(outside, 1);
    }
    const marble = atlas.read(b.who, (q - HEAD_BOX.low) / (HEAD_BOX.high - HEAD_BOX.low));
    const eye = Eyes.$[b.who];
    const mouth = Mouths.$[b.who];
    let distance = marble.x + outside;
    let open = marble.y;
    distance -= b.brows.w * bell((q - d.vec3f(mouth.w + 0.22, mouth.y + 0.14, 0.42)) / 0.26);

    // A raised brow folds the skin over it
    const folds = std.max(liftAt(h.x), 0) * b.right.w;
    if (folds > 0.01 && h.z > 0) {
      const over = (h.y - eye.y - eye.w * 1.5 - 0.2) / 0.17;
      const rows = std.sin((h.y - 0.1 * q.x * q.x) * 44);
      distance += folds * 0.1 * rows * std.exp(-over * over) * std.smoothstep(0.62, 0.3, q.x);
    }

    // The mouth opens as a hollow in the marble
    if (b.extra.x > 0.02) {
      const gape = d.vec3f(0.11, 0.13, 0.2) * b.extra.x;
      const hollow = std.length((q - mouth.xyz + d.vec3f(0, 0.02, -0.08)) / gape) - 1;
      distance = std.max(distance, -hollow * gape.x);
    }

    // The eyes, and the lids that close over them like visors
    const e = d.vec3f(std.abs(h.x), h.y, h.z) - eye.xyz;
    const away = std.length(e);
    if (away < eye.w + 0.2) {
      const lift = std.select(b.lids.x, b.lids.y, h.x >= 0);
      const upper = e.y * std.cos(lift) - e.z * std.sin(lift);
      const lower = -e.y * std.cos(b.lids.z) - e.z * std.sin(b.lids.z);
      // Skin drawn up under a raised brow, where the socket would gape
      const raised = std.max(liftAt(h.x), 0);
      const skin = std.length(e - d.vec3f(0, raised * 0.95, -0.03)) - eye.w * 1.04;
      const fold = std.max(skin, 0.035 - upper);
      const share =
        std.saturate(0.5 + (0.5 * (distance - fold)) / 0.07) * std.saturate(raised * 12);
      distance = std.mix(distance, fold, share) - 0.07 * share * (1 - share);
      open = std.mix(open, 0.9, share);
      const lids = std.max(away - eye.w - LID, -std.max(upper, lower));
      distance = std.min(std.min(distance, lids), away - eye.w);
    }
    return d.vec2f(distance, open);
  };

  const bodyAt = (p: d.v3f) => {
    'use gpu';
    const b = busts.$[chosen.$];
    const q = p - REST - b.shift * FOLLOW;
    const m = d.vec3f(std.abs(q.x), q.y, q.z);
    const outside = std.length(std.max(std.max(BODY_BOX.low - m, m - BODY_BOX.high), d.vec3f()));
    if (outside > 0.05) {
      return d.vec2f(outside, 1);
    }
    const at = (m - BODY_BOX.low) / (BODY_BOX.high - BODY_BOX.low);
    const marble = atlas.read(d.u32(Kinds.$[b.who].w), at);
    return d.vec2f(marble.x + outside, marble.y);
  };

  /** The whole bust: the distance to it, how open it is there, and how much of it is the head. */
  const bustAt = (p: d.v3f) => {
    'use gpu';
    const h = headward(p);
    const head = headAt(h);
    const body = bodyAt(p);
    const share = std.saturate(0.5 + (0.5 * (body.x - head.x)) / NECK);
    const both = std.mix(body, head, share);
    let distance = both.x - NECK * share * (1 - share);
    if (busts.$[chosen.$].extra.y > 0.5) {
      distance = std.min(distance, glassesAt(h));
    }
    return d.vec3f(distance, both.y, share);
  };

  const normalAt = (p: d.v3f, step: number) => {
    'use gpu';
    const e = d.vec2f(1, -1) * step;
    return std.normalize(
      e.xyy * bustAt(p + e.xyy).x +
        e.yyx * bustAt(p + e.yyx).x +
        e.yxy * bustAt(p + e.yxy).x +
        e.xxx * bustAt(p + e.xxx).x,
    );
  };

  return { chosen, choose, turned, headward, relaxed, glassesAt, bustAt, normalAt };
}

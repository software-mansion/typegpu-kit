// The sitter: a toad in a powdered wig as a distance field, and the grain its engraver follows

import { opSmoothUnion, sdSphere } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

/** What the sitter is made of. Each part has a tone and a grain of its own. */
export const PART = { skin: 0, eye: 1, lid: 2, hair: 3, curl: 4, coat: 5, lace: 6, sash: 7 };

/** A frame of the head or the wig: its axes in the sitter's space. */
const Frame = d.struct({ right: d.vec3f, up: d.vec3f, forward: d.vec3f });

export const Pose = d.struct({
  head: Frame,
  wig: Frame,
  /** Where the wig sits, from the head's centre. */
  wigAt: d.vec3f,
  /** Where the eyes look, in radians right and up of the head's front. */
  gaze: d.vec2f,
  /** How far each eye looks out to its own side, in radians. */
  splay: d.f32,
  /** How far the hat is above its place on the wig. Past `HATLESS` there is none. */
  hat: d.f32,
  /** How much of the wig is cut away round the right eye, 0 to 1. */
  bared: d.f32,
  /** How far the lids of its right and left eye are closed. */
  lids: d.vec2f,
  /** Girth of the body, breadth of the cheeks, and how full the throat is. */
  girth: d.f32,
  cheeks: d.f32,
  throat: d.f32,
  /** -1 for a frown, 1 for a smile. */
  smile: d.f32,
  /** Slant of the brows, in radians, down toward the nose. */
  scowl: d.f32,
});

/** Eye centre on the right side, and the radii of the ball and of the lids over it. */
const EYE = d.vec3f(0.57, 0.5, 0.3);
const BALL = 0.28;
const LID = 0.31;
/** How far from an eye's middle its lids' inner side ends and their outer side begins. */
export const LID_RIM = LID + 0.01;
/** Height past which the hat is out of the picture. */
export const HATLESS = 2;
/** Where the hat sits on the wig, and the way it stands there. */
const HAT = { at: d.vec3f(-0.45, 1.17, 0.02), up: std.normalize(d.vec3f(-0.38, 0.92, 0.08)) };
/** The wig's rolls: the middle of the top one, the drop to the next, and their size. */
const ROLL = { top: d.vec3f(1.03, 0.3, -0.3), drop: 0.42, radius: 0.205, half: 0.12 };
/** Field units a roll's spiral gains a turn, a power of two so every level of lines closes. */
export const TURN = 0.5;
const TAU = Math.PI * 2;

/** Warts on the right side of the head, mirrored on the left: a point near each, and its size. */
const WARTS = tgpu.const(d.arrayOf(d.vec4f, 9), [
  d.vec4f(0.2, 0.3, 0.74, 0.06),
  d.vec4f(0.46, 0.12, 0.8, 0.075),
  d.vec4f(0.74, 0.1, 0.6, 0.1),
  d.vec4f(0.92, -0.06, 0.34, 0.09),
  d.vec4f(0.68, -0.12, 0.74, 0.055),
  d.vec4f(0.04, 0.44, 0.6, 0.05),
  d.vec4f(0.78, -0.44, 0.52, 0.09),
  d.vec4f(0.5, -0.52, 0.7, 0.06),
  d.vec4f(0.3, -0.62, 0.74, 0.05),
]);

const ellipsoid = (p: d.v3f, radii: d.v3f) => {
  'use gpu';
  const near = std.length(p / radii);
  return (near * (near - 1)) / std.max(std.length(p / (radii * radii)), 1e-4);
};

/** `p` in the axes of a frame. */
const inFrame = (p: d.v3f, right: d.v3f, up: d.v3f, forward: d.v3f) => {
  'use gpu';
  return d.vec3f(std.dot(p, right), std.dot(p, up), std.dot(p, forward));
};

/** `h` from the middle of the eye on its side, as if that were the right one. */
const toEye = (h: d.v3f) => {
  'use gpu';
  return d.vec3f(std.abs(h.x), h.y, h.z) - EYE;
};

const hair = (w: d.v3f) => {
  'use gpu';
  // Waves pressed in with an iron, across the way it is combed
  const wave = std.sin(std.length(w - d.vec3f(0, 0.1, 0.3)) * 26) * 0.016;
  const crown = ellipsoid(w - d.vec3f(0, 0.36, -0.42), d.vec3f(1.04, 0.86, 0.74));
  // Combed up high from the brow
  const front = ellipsoid(w - d.vec3f(0, 0.84, -0.14), d.vec3f(0.84, 0.48, 0.44));
  return opSmoothUnion(crown, front, 0.16) + wave;
};

/** The wig's tail, down the back of the neck. */
const tail = (w: d.v3f) => {
  'use gpu';
  const wave = std.sin(w.y * 24) * 0.012;
  return ellipsoid(w - d.vec3f(0, -0.46, -1.02), d.vec3f(0.17, 0.5, 0.16)) + wave;
};

/** The ribbon tied round the tail. */
const bow = (w: d.v3f) => {
  'use gpu';
  const m = d.vec3f(std.abs(w.x), w.y + 0.12, w.z + 1.13);
  const wide = std.abs(m.y - m.x * 0.12) - 0.05 - m.x * 0.34;
  const loop = std.max(std.abs(m.x - 0.21) - 0.17, wide, std.abs(m.z + m.x * 0.15) - 0.05);
  // Two ends hang from the knot
  const fallen = std.abs(m.x - 0.05 + m.y * 0.32) - 0.055;
  const ends = std.max(fallen, std.abs(m.y + 0.26) - 0.24, std.abs(m.z + 0.02) - 0.025);
  return std.min(loop, ends, sdSphere(m, 0.1)) * 0.8 - 0.012;
};

/** `w` on the hat: how high above its brim, and how far from its middle line. */
const onHat = (w: d.v3f, lifted: number) => {
  'use gpu';
  const q = w - HAT.at;
  const height = std.dot(q, HAT.up);
  return d.vec2f(height - lifted, std.length(q - HAT.up * height));
};

/** A very small hat. */
const hat = (w: d.v3f, lifted: number) => {
  'use gpu';
  const q = onHat(w, lifted);
  const brim = std.max(std.abs(q.x) - 0.012, q.y - 0.28);
  const crown = std.max(q.y - 0.15 - q.x * 0.1, std.abs(q.x - 0.18) - 0.18);
  return std.min(brim, crown) * 0.95 - 0.012;
};

/** `w` from the middle of the nearest roll, as if on the right side. */
const toRoll = (w: d.v3f) => {
  'use gpu';
  const from = d.vec3f(std.abs(w.x), w.y, w.z) - ROLL.top;
  const row = std.clamp(std.round(-from.y / ROLL.drop), 0, 2);
  return from + d.vec3f(row * -0.03, row * ROLL.drop, 0);
};

/** How far round the knot of the cravat `p` lies, in radians from straight down. */
const fan = (p: d.v3f) => {
  'use gpu';
  return std.atan2(p.x, -0.72 - p.y);
};

const rolls = (w: d.v3f) => {
  'use gpu';
  const q = toRoll(w);
  const along = std.max(std.abs(q.z) - ROLL.half, 0);
  const round = std.length(q.xy);
  return std.length(d.vec2f(round, along)) - ROLL.radius;
};

/**
 * The sitter, in units of about half its head's width, with the head's centre at the origin,
 * y up and its front toward +z.
 */
export function createToad(root: TgpuRoot) {
  const pose = root.createUniform(Pose);

  const toHead = (p: d.v3f) => {
    'use gpu';
    return inFrame(p, pose.$.head.right, pose.$.head.up, pose.$.head.forward);
  };

  const toWig = (p: d.v3f) => {
    'use gpu';
    return inFrame(p, pose.$.wig.right, pose.$.wig.up, pose.$.wig.forward) - pose.$.wigAt;
  };

  /** How far above the line of the mouth `h` lies. */
  const mouthAt = (h: d.v3f) => {
    'use gpu';
    const reach = h.x / pose.$.cheeks;
    return h.y + 0.26 - pose.$.smile * (reach * reach * 0.5 - 0.08);
  };

  const skin = (h: d.v3f) => {
    'use gpu';
    const wide = pose.$.cheeks;
    const full = pose.$.throat;
    const m = d.vec3f(std.abs(h.x), h.y, h.z);
    let shape = ellipsoid(h, d.vec3f(0.94, 0.56, 0.76));
    shape = opSmoothUnion(
      shape,
      ellipsoid(m - d.vec3f(0.4 * wide, -0.27, 0.26), d.vec3f(0.54 * wide, 0.36, 0.52)),
      0.16,
    );
    shape = opSmoothUnion(
      shape,
      ellipsoid(h - d.vec3f(0, -0.14, 0.42), d.vec3f(0.62, 0.36, 0.52)),
      0.14,
    );
    const throat = d.vec3f(0.56, 0.3, 0.5) + d.vec3f(0.42, 0.34, 0.36) * full;
    shape = opSmoothUnion(shape, ellipsoid(h - d.vec3f(0, -0.62 - full * 0.1, 0.16), throat), 0.16);
    shape = opSmoothUnion(shape, sdSphere(m - EYE + d.vec3f(0, 0.06, 0.1), 0.29), 0.12);
    if (shape > 0.12) {
      return shape;
    }

    const line = mouthAt(h);
    const open = std.smoothstep(1.05, 0.55, m.x / wide) * std.smoothstep(-0.1, 0.15, h.z);
    const lips = std.exp(-line * line * 160) * 0.03;
    shape += open * (std.exp(-line * line * 1800) * 0.05 - lips);
    // Nostrils
    const nose = m - d.vec3f(0.12, 0.1, 0.9);
    shape += std.exp(-std.dot(nose, nose) * 700) * 0.06;
    for (const wart of WARTS.$) {
      const from = m - wart.xyz;
      shape -= std.exp(-std.dot(from, from) / (wart.w * wart.w * 0.55)) * wart.w * 0.8;
    }
    return shape;
  };

  const ball = (h: d.v3f) => {
    'use gpu';
    return std.length(toEye(h)) - BALL;
  };

  const lids = (h: d.v3f) => {
    'use gpu';
    const q = toEye(h);
    const shut = std.select(pose.$.lids.x, pose.$.lids.y, h.x < 0);
    const upper = std.mix(0.95, -0.3, shut);
    const lower = std.mix(0.85, 0.36, shut);
    const slant = pose.$.scowl;
    const above = d.vec3f(-std.sin(slant), std.cos(slant) * std.cos(upper), -std.sin(upper));
    const below = d.vec3f(0, -std.cos(lower), -std.sin(lower));
    const cut = std.min(-std.dot(q, above), -std.dot(q, below));
    return std.max(std.abs(std.length(q) - LID) - 0.024, cut);
  };

  /** The hair, less what would hang over the right eye. */
  const wig = (h: d.v3f, w: d.v3f) => {
    'use gpu';
    const from = h - EYE - d.vec3f(0.1, 0.02, 0.42);
    const clear = 0.57 * pose.$.bared - std.length(from);
    return std.min(-opSmoothUnion(-hair(w), -clear, 0.1), tail(w));
  };

  const coat = (p: d.v3f) => {
    'use gpu';
    const g = pose.$.girth;
    const m = d.vec3f(std.abs(p.x), p.y, p.z);
    let shape = ellipsoid(p - d.vec3f(0, -2.1, -0.2), d.vec3f(1.15 * g, 1.2, 0.86 * g));
    const shoulder = ellipsoid(m - d.vec3f(0.82 * g, -1.62, -0.25), d.vec3f(0.6, 0.5, 0.5));
    shape = opSmoothUnion(shape, shoulder, 0.2);
    // A high collar, open at the front
    const ring = d.vec2f(std.length(p.xz - d.vec2f(0, -0.05)) - 0.68, p.y + 1.08);
    const collar = std.length(ring * d.vec2f(1, 0.55)) - 0.12;
    return opSmoothUnion(shape, std.max(collar, p.z - 0.3), 0.08);
  };

  const sash = (p: d.v3f) => {
    'use gpu';
    const across = std.dot(p - d.vec3f(0, -1.9, 0), d.vec3f(0.66, 0.75, 0));
    return std.max(coat(p) - 0.035, std.abs(across) - 0.15);
  };

  const lace = (p: d.v3f) => {
    'use gpu';
    const lean = pose.$.girth * 0.14;
    const knot = ellipsoid(p - d.vec3f(0, -1.0, 0.56), d.vec3f(0.25, 0.15, 0.2));
    const from = std.length(p.xy - d.vec2f(0, -0.72));
    const pleat = std.cos(fan(p) * 19) * 0.05 * std.smoothstep(0.25, 0.7, from);
    const fall = ellipsoid(p - d.vec3f(0, -1.38, 0.5 + lean), d.vec3f(0.46, 0.5, 0.2));
    const hem = from - 0.98 - std.cos(fan(p) * 19) * 0.03;
    return std.min(knot, std.max(fall + pleat, hem) * 0.8);
  };

  /** Distance from `p` to the sitter. */
  const distance = (p: d.v3f) => {
    'use gpu';
    const w = toWig(p);
    let near = std.length(p - d.vec3f(0, 0.1, -0.1)) - 1.65;
    if (near < 0.3) {
      const h = toHead(p);
      near = std.min(skin(h), ball(h), lids(h), wig(h, w), rolls(w), bow(w));
    }
    if (pose.$.hat < HATLESS) {
      near = std.min(near, hat(w, pose.$.hat));
    }
    const below = p.y + 0.6;
    if (below > 0.3) {
      return std.min(near, below);
    }
    return std.min(near, coat(p), sash(p), lace(p));
  };

  /** The part whose surface is nearest `p`, and the distance from `p` to the next nearest. */
  const partAt = (p: d.v3f) => {
    'use gpu';
    const h = toHead(p);
    const w = toWig(p);
    const all = d.arrayOf(
      d.f32,
      8,
    )([
      skin(h),
      ball(h),
      lids(h),
      wig(h, w),
      rolls(w),
      coat(p),
      lace(p),
      std.min(sash(p), bow(w), hat(w, pose.$.hat)),
    ]);
    let part = d.f32(0);
    let near = d.f32(1e3);
    let next = d.f32(1e3);
    for (const i of std.range(8)) {
      if (all[i] < near) {
        next = near;
        near = all[i];
        part = d.f32(i);
      } else {
        next = std.min(next, all[i]);
      }
    }
    return d.vec2f(part, next);
  };

  /** Where `h` lies on the eye it is on: right and up of the pupil, and toward its front. */
  const onEye = (h: d.v3f) => {
    'use gpu';
    const side = std.select(d.f32(1), d.f32(-1), h.x < 0);
    const q = (h - EYE * d.vec3f(side, 1, 1)) / BALL;
    const yaw = pose.$.gaze.x + side * pose.$.splay;
    const level = d.vec3f(
      q.x * std.cos(yaw) - q.z * std.sin(yaw),
      q.y,
      q.x * std.sin(yaw) + q.z * std.cos(yaw),
    );
    const pitch = pose.$.gaze.y;
    return d.vec3f(
      level.x,
      level.y * std.cos(pitch) - level.z * std.sin(pitch),
      level.y * std.sin(pitch) + level.z * std.cos(pitch),
    );
  };

  /**
   * Three fields over a part, whose level sets are its hatches. They are taken in the part at
   * rest, so the lines turn, swell and sag with it.
   */
  const grain = (part: number, p: d.v3f) => {
    'use gpu';
    if (part === PART.sash && p.y > -0.95) {
      const w = toWig(p);
      const lifted = pose.$.hat;
      if (hat(w, lifted) < bow(w)) {
        const q = onHat(w, lifted);
        return d.vec3f(q.x - q.y, w.x, w.z);
      }
      return d.vec3f(w.x + w.y * 0.3, w.y, w.x - w.y);
    }
    if (part === PART.coat || part === PART.sash) {
      const q = p / d.vec3f(pose.$.girth, 1, pose.$.girth);
      return d.vec3f(
        std.dot(q, d.vec3f(0.3, 0.86, 0.42)),
        std.dot(q, d.vec3f(-0.75, 0.55, -0.35)),
        std.dot(q, d.vec3f(0.9, 0.4, 0.1)),
      );
    }
    if (part === PART.lace) {
      return d.vec3f(fan(p) * 0.6, p.y + p.z * 0.5, p.x + p.y);
    }
    if (part === PART.hair || part === PART.curl) {
      const w = toWig(p);
      if (part === PART.curl) {
        const q = toRoll(w);
        const spiral = (std.atan2(q.y, q.x) / TAU) * TURN;
        return d.vec3f(q.z - std.length(q.xy) + spiral, q.z * 0.5 + q.y, q.y - q.x);
      }
      const turn = std.atan2(w.x, w.y + 0.25);
      return d.vec3f(
        turn * 0.8 + std.sin(std.length(w - d.vec3f(0, 0.1, 0.3)) * 13) * 0.03,
        w.z + turn * 0.3,
        w.y,
      );
    }
    const h = toHead(p);
    if (part === PART.eye) {
      const e = onEye(h);
      return d.vec3f(std.acos(std.clamp(e.z, -1, 1)) * BALL, e.x * BALL, e.y * BALL);
    }
    if (part === PART.lid) {
      const q = toEye(h);
      return d.vec3f(q.y - q.z * 0.2, q.x + q.y, q.x - q.y);
    }
    // Lines round the muzzle, bowed over the cheeks
    const q = d.vec3f(h.x / pose.$.cheeks, h.y, h.z);
    return d.vec3f(
      std.dot(q, d.vec3f(0, 0.91, 0.4)),
      std.dot(q, d.vec3f(0.74, 0.55, -0.4)),
      std.dot(q, d.vec3f(0.86, -0.45, 0.25)),
    );
  };

  /** How far `p` lies inside the band round the hat, below 0 off it. */
  const inBand = (p: d.v3f) => {
    'use gpu';
    const q = onHat(toWig(p), pose.$.hat);
    return std.min(0.055 - std.abs(q.x - 0.075), 0.24 - q.y);
  };

  return { pose, distance, inBand, partAt, grain, toHead, toEye, onEye, mouthAt };
}

export type Toad = ReturnType<typeof createToad>;

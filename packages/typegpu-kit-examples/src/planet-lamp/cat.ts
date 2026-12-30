import { perlin3d } from '@typegpu/noise';
import { opSmoothUnion, sdCapsule, sdSphere } from '@typegpu/sdf';
import { d, std, type TgpuUniform } from 'typegpu';
import type { Stage } from './stage.ts';

/** Where the cat lies, and a sphere round all of it but its reaching paw. */
export const CAT = d.vec3f(-2.5, 0, -0.85);
const MIDDLE = d.vec3f(-2.55, 0.85, -0.75);
const REACH = 1.75;
/** The shoulder its paw reaches from. */
const SHOULDER = d.vec3f(-1.66, 0.6, -0.3);

/** Distance past which a rough bound stands in for a shape, far enough to leave shadows alone. */
const BOUND = 0.28;

const COAT = d.vec3f(0.66, 0.5, 0.36);
const STRIPE = d.vec3f(0.2, 0.115, 0.07);
const BIB = d.vec3f(0.86, 0.8, 0.72);
const NOSE = d.vec3f(0.6, 0.22, 0.2);
const IRIS = d.vec3f(0.62, 0.72, 0.16);

const ellipsoid = (p: d.v3f, size: d.v3f) => {
  'use gpu';
  const near = std.length(p / size);
  const steep = std.length(p / (size * size));
  return (near * (near - 1)) / std.max(steep, 1e-4);
};

/** A capsule whose radius runs from `from` to `to`. */
const taper = (p: d.v3f, a: d.v3f, b: d.v3f, from: number, to: number) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.dot(along, along));
  return std.length(p - a - along * t) - std.mix(from, to, t);
};

/** A tabby in a loaf beside the lamp: its distance field, and its coat and face. */
export function createCat(stage: TgpuUniform<typeof Stage>) {
  /** A point in the head's own frame, with the face towards +Z. */
  const toHead = (p: d.v3f) => {
    'use gpu';
    const q = p - stage.$.head;
    const cy = std.cos(stage.$.turn);
    const sy = std.sin(stage.$.turn);
    const a = d.vec3f(q.x * cy - q.z * sy, q.y, q.x * sy + q.z * cy);
    const cx = std.cos(stage.$.nod);
    const sx = std.sin(stage.$.nod);
    return d.vec3f(a.x, a.y * cx + a.z * sx, a.z * cx - a.y * sx);
  };

  const head = (p: d.v3f) => {
    'use gpu';
    const q = toHead(p);
    const side = d.vec3f(std.abs(q.x), q.yz);
    let shape = ellipsoid(q, d.vec3f(0.53, 0.44, 0.45));
    shape = opSmoothUnion(
      shape,
      ellipsoid(side - d.vec3f(0.24, -0.12, 0.16), d.vec3f(0.24, 0.2, 0.24)),
      0.12,
    );
    shape = opSmoothUnion(
      shape,
      ellipsoid(side - d.vec3f(0.085, -0.13, 0.38), d.vec3f(0.12, 0.09, 0.1)),
      0.05,
    );
    const flick = std.select(d.f32(0), stage.$.ear, q.x > 0);
    const tip = d.vec3f(0.42 + flick * 0.1, 0.68 - flick * 0.08, -0.06);
    let ear = taper(side, d.vec3f(0.3, 0.27, -0.02), tip, 0.19, 0.025);
    // Hollow in front
    ear = std.max(
      ear,
      -taper(side, d.vec3f(0.3, 0.25, 0.14), tip + d.vec3f(0, -0.06, 0.09), 0.15, 0.02),
    );
    return opSmoothUnion(shape, ear, 0.05);
  };

  const arm = (p: d.v3f) => {
    'use gpu';
    const hand = stage.$.paw;
    // The elbow sags below a bent arm
    const middle = (SHOULDER + hand) * 0.5;
    const slack = std.max(1.02 - std.length(hand - SHOULDER) * 0.5, 0);
    const elbow = middle + d.vec3f(0.12 * slack, -0.42 * slack, 0.45 * slack);
    let shape = opSmoothUnion(
      taper(p, SHOULDER, elbow, 0.27, 0.165),
      taper(p, elbow, hand, 0.17, 0.15),
      0.08,
    );
    shape = opSmoothUnion(shape, ellipsoid(p - hand, d.vec3f(0.215, 0.185, 0.21)), 0.07);
    // Two toes at its front
    const along = std.normalize(hand - elbow);
    const side = std.normalize(std.cross(along, d.vec3f(0, 1, 0.3))) * 0.085;
    const tip = p - hand - along * 0.13;
    const toes = std.min(sdSphere(tip - side, 0.105), sdSphere(tip + side, 0.105));
    return opSmoothUnion(shape, toes, 0.035);
  };

  const body = (p: d.v3f) => {
    'use gpu';
    const q = p - CAT;
    const full = 1 + stage.$.breath * 0.025;
    let shape = ellipsoid(q - d.vec3f(-0.42, 0.6, -0.02), d.vec3f(1.02, 0.68 * full, 0.72 * full));
    shape = opSmoothUnion(
      shape,
      ellipsoid(q - d.vec3f(-0.85, 0.5, 0.18), d.vec3f(0.6, 0.55, 0.66)),
      0.18,
    );
    shape = opSmoothUnion(
      shape,
      ellipsoid(q - d.vec3f(0.4, 0.55, 0.16), d.vec3f(0.52, 0.56, 0.55)),
      0.25,
    );
    // A tucked paw, and the tail round the front
    shape = opSmoothUnion(
      shape,
      ellipsoid(q - d.vec3f(0.42, 0.14, 0.72), d.vec3f(0.26, 0.15, 0.2)),
      0.07,
    );
    const lift = stage.$.tail;
    const a = d.vec3f(-1.2, 0.2, 0.35);
    const b = d.vec3f(-0.8, 0.14, 0.88);
    const c = d.vec3f(-0.18, 0.13, 1);
    const e = d.vec3f(0.12, 0.16 + lift * 0.4, 1.04 + lift * 0.1);
    const tail = std.min(
      std.min(sdCapsule(q, a, b, 0.17), sdCapsule(q, b, c, 0.155)),
      taper(q, c, e, 0.155, 0.12),
    );
    return opSmoothUnion(shape, tail, 0.06);
  };

  /** Distance to the cat, or a bound on it from afar. */
  const field = (p: d.v3f) => {
    'use gpu';
    const away = std.min(sdSphere(p - MIDDLE, REACH), sdCapsule(p, SHOULDER, stage.$.paw, 0.55));
    if (away > 0.35) return away;
    const near = std.min(body(p), 10);
    // The head and the arm, only where they can be nearest or soften a shadow
    const skull = std.length(p - stage.$.head) - 0.8;
    let shape = std.min(near, std.max(skull, BOUND));
    if (skull < BOUND) shape = opSmoothUnion(near, head(p), 0.12);
    const reach = sdCapsule(p, SHOULDER, stage.$.paw, 0.55);
    if (reach > BOUND) return std.min(shape, reach);
    return std.min(shape, arm(p));
  };

  /** Colour of the coat at a point: tabby bands, a pale bib and paws, and the face. */
  const paint = (p: d.v3f) => {
    'use gpu';
    const q = p - CAT;
    const h = toHead(p);
    const inHead = std.smoothstep(0.06, -0.02, head(p));
    const wave = perlin3d.sample(p * 2.6) * 0.8;
    // Bands round the body, and over the brow
    const round = std.sin(q.x * 11 + std.abs(q.z) * 2 + wave * 3);
    const brow = std.sin(h.x * 24 + std.sin(h.y * 9)) * std.smoothstep(0.08, 0.3, h.y);
    const cheek = std.sin(h.y * 26 + std.abs(h.x) * 9) * std.smoothstep(0.28, 0.45, std.abs(h.x));
    const band = std.mix(round * std.smoothstep(0.25, 0.8, q.y), std.max(brow, cheek), inHead);
    let color = std.mix(COAT, STRIPE, std.smoothstep(0.05, 0.6, band) * 0.85);

    // The bib, the muzzle and the paws are pale
    const muzzle = std.smoothstep(
      0.24,
      0.13,
      std.length((h.xy - d.vec2f(0, -0.17)) * d.vec2f(0.8, 1)),
    );
    const chest = std.smoothstep(0.5, 0.25, std.length(q - d.vec3f(0.62, 0.5, 0.62)));
    const hand = std.smoothstep(0.34, 0.2, std.length(p - stage.$.paw));
    const foot = std.smoothstep(0.34, 0.24, std.length(q - d.vec3f(0.42, 0.14, 0.78)));
    const front = std.step(0, h.z);
    const pale = std.max(
      std.max(muzzle * inHead * front, chest * (1 - inHead)),
      std.max(hand, foot),
    );
    color = std.mix(color, BIB, pale);
    // Toes
    const toe = p - stage.$.paw;
    const gap = std.smoothstep(0.018, 0.004, std.abs(std.abs(toe.y + toe.x * 0.3) - 0.045)) * hand;
    color *= 1 - gap * std.smoothstep(0.08, 0.16, std.length(toe.xz)) * 0.6;

    if (inHead > 0.5 && h.z > 0) {
      const side = d.vec2f(std.abs(h.x), h.y);
      // Pink inside the ears
      const inner =
        std.smoothstep(0.13, 0.05, std.abs(side.x - 0.34)) * std.smoothstep(0.34, 0.42, h.y);
      color = std.mix(color, NOSE * 1.2, inner * std.step(-0.02, h.z) * 0.7);
      // Nose, and the mouth under it
      const n = h.xy - d.vec2f(0, -0.075);
      const nose = std.max(std.abs(n.x) * 0.9 + n.y * -0.55, n.y) - 0.035;
      color = std.mix(color, NOSE, std.smoothstep(0.012, -0.006, nose));
      const lip = std.abs(std.length(side - d.vec2f(0.055, -0.135)) - 0.055);
      const smile = std.smoothstep(0.014, 0.004, lip) * std.step(h.y, -0.14);
      color = std.mix(color, STRIPE * 0.4, smile * 0.9);
    }
    return color;
  };

  /**
   * The eyes, over the coat: colour in xyz, and in w 0 for fur up to 1 for a wet eye. A shut eye is
   * a dark curve.
   */
  const eyes = (p: d.v3f) => {
    'use gpu';
    const h = toHead(p);
    if (h.z < 0.1 || std.abs(h.y) > 0.3 || head(p) > 0.02) return d.vec4f();
    const open = std.select(stage.$.eyes.x, stage.$.eyes.y, h.x > 0);
    const e = d.vec2f(std.abs(h.x) - 0.2, h.y - 0.045);
    const slant = e.y - e.x * 0.22;
    // Lids: two arcs that close on the lower one
    const lower = slant + 0.075 - e.x * e.x * 6;
    const upper = -slant - 0.075 + open * 0.165 - e.x * e.x * (6 + open * 5);
    const seam =
      std.smoothstep(0.02, 0.006, std.abs(lower)) * std.smoothstep(0.125, 0.09, std.abs(e.x));
    const inside = std.smoothstep(-0.004, 0.008, std.min(lower, upper));
    const look = d.vec2f(h.x - std.sign(h.x) * 0.2, h.y - 0.045) - stage.$.gaze * 0.035;
    const slit = std.smoothstep(0.012, 0, std.length(look * d.vec2f(2.3, 1)) - 0.062);
    const rim = std.smoothstep(0.02, 0.09, std.length(look));
    let color = std.mix(IRIS * 1.3, IRIS * 0.45, rim) * (1 - slit);
    const glint = std.smoothstep(0.02, 0.008, std.length(look - d.vec2f(0.03, 0.035)));
    color += glint * 2;
    const line = std.max(seam, std.smoothstep(0.02, 0.004, std.abs(upper)) * inside);
    color = std.mix(color, STRIPE * 0.15, line * (1 - inside));
    return d.vec4f(color, std.max(inside, line));
  };

  return { field, paint, eyes };
}

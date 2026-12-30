// The beaver's shape: a distance field of simple shapes in a fur coat, which the CPU poses

import { passes } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { opSmoothUnion, sdSphere } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

/** Its height in world units, without the hat. */
export const TALL = 1.92;
/** How much larger its head is than a real beaver's. */
export const HEAD = 1.3;
export const Pose = d.struct({
  /** From the world into its own frame, a unit tall, feet on y = 0 and facing +z. */
  body: d.mat4x4f,
  /** From its own frame into the head's and the tail's. */
  head: d.mat4x4f,
  tail: d.mat4x4f,
  /** Hips and chest, with their radii. */
  hips: d.vec4f,
  chest: d.vec4f,
  /** Shoulder, elbow and hand, left on the screen first. */
  arms: d.arrayOf(d.vec4f, 6),
  feet: d.arrayOf(d.vec4f, 2),
  /** Lids down, mouth open, brows down or up, and cheeks up. */
  face: d.vec4f,
  /** Where the eyes look, across and up; then the hat's lift, and how wet its coat is. */
  look: d.vec4f,
});

/** What a point belongs to: distance, which part, and where on that part. */
const Part = d.struct({ away: d.f32, kind: d.i32, at: d.vec3f });

export const FUR = 0;
export const PAW = 1;
export const TAIL = 2;
export const TOOTH = 3;
export const EYE = 4;
export const NOSE = 5;
export const HAT = 6;
export const MOUTH = 7;
export const BROW = 8;

const capsule = (p: d.v3f, a: d.v3f, b: d.v3f, radius: number) => {
  'use gpu';
  const pa = p - a;
  const ba = b - a;
  const h = std.saturate(std.dot(pa, ba) / std.max(std.dot(ba, ba), 1e-6));
  return std.length(pa - ba * h) - radius;
};

/** Close to an ellipsoid's distance. */
const ellipsoid = (p: d.v3f, size: d.v3f) => {
  'use gpu';
  const k0 = std.length(p / size);
  const k1 = std.length(p / (size * size));
  return (k0 * (k0 - 1)) / std.max(k1, 1e-4);
};

/** How far a strand of the coat stands out at a point, from about -1 to 1. */
export const strandsAt = (p: d.v3f, h: d.v3f) => {
  'use gpu';
  // The coat hangs down, so its strands are long that way
  const q = std.select(p, h * HEAD + d.vec3f(3, 0, 0), h.y > -0.17);
  return (
    perlin3d.sample(q * d.vec3f(38, 11, 38)) * 0.65 +
    perlin3d.sample(q * d.vec3f(80, 24, 80)) * 0.35
  );
};

const tailOf = (t: d.v3f) => {
  'use gpu';
  // A paddle, narrow at the root and round at the end, that thins towards its rim
  const along = std.saturate(-t.z / 0.62);
  const wide = std.mix(0.075, 0.185, std.smoothstep(0, 0.55, along));
  const q = d.vec3f(t.x, t.y, t.z + 0.34);
  const plate = ellipsoid(q, d.vec3f(wide, 0.042, 0.36));
  return plate * 0.7;
};

export function createBody(root: TgpuRoot) {
  const pose = root.createUniform(Pose);

  const headAt = (p: d.v3f) => {
    'use gpu';
    return (pose.$.head * d.vec4f(p, 1)).xyz;
  };
  const tailAt = (p: d.v3f) => {
    'use gpu';
    return (pose.$.tail * d.vec4f(p, 1)).xyz;
  };

  /** Everything under fur, without the fur. */
  const skinOf = (p: d.v3f, h: d.v3f) => {
    'use gpu';
    const hips = pose.$.hips;
    const chest = pose.$.chest;
    let body = ellipsoid(p - hips.xyz, d.vec3f(1.06, 1.05, 0.98) * hips.w);
    body = opSmoothUnion(body, sdSphere(p - chest.xyz, chest.w), 0.14);
    for (const k of tgpu.unroll([0, 1])) {
      const foot = pose.$.feet[k].xyz;
      const knee = std.mix(foot, hips.xyz, 0.42) + d.vec3f(foot.x * 0.42, 0.03, 0.07);
      body = opSmoothUnion(body, sdSphere(p - knee, 0.115), 0.07);
      const shoulder = pose.$.arms[k * 3].xyz;
      const elbow = pose.$.arms[k * 3 + 1].xyz;
      const hand = pose.$.arms[k * 3 + 2].xyz;
      const arm = std.min(capsule(p, shoulder, elbow, 0.066), capsule(p, elbow, hand, 0.052));
      body = opSmoothUnion(body, arm, 0.05);
    }
    const m = d.vec3f(std.abs(h.x), h.yz);
    let head = ellipsoid(m - d.vec3f(0, 0.045, 0), d.vec3f(0.212, 0.19, 0.195));
    // Cheeks, which rise when it smiles, and a blunt muzzle
    const cheek = d.vec3f(0.088, -0.045 + pose.$.face.w * 0.018, 0.105);
    head = opSmoothUnion(head, sdSphere(m - cheek, 0.098 + pose.$.face.w * 0.008), 0.05);
    head = opSmoothUnion(
      head,
      ellipsoid(m - d.vec3f(0, -0.012, 0.165), d.vec3f(0.08, 0.066, 0.075)),
      0.04,
    );
    // The chin drops as the mouth opens
    const chin = d.vec3f(0, -0.085 - pose.$.face.y * 0.095, 0.128);
    head = opSmoothUnion(head, ellipsoid(m - chin, d.vec3f(0.072, 0.042, 0.07)), 0.035);
    head = opSmoothUnion(head, sdSphere(m - d.vec3f(0.186, 0.125, -0.035), 0.043), 0.03);
    return opSmoothUnion(body, head * HEAD, 0.055);
  };

  const furry = (p: d.v3f, h: d.v3f) => {
    'use gpu';
    let skin = skinOf(p, h);
    if (skin < 0.025) {
      skin -= strandsAt(p, h) * 0.0125 * (1 - pose.$.look.w * 0.6);
    }
    return skin;
  };

  /** Hat: a dome over a brim, with three ribs. */
  const hatOf = (h: d.v3f) => {
    'use gpu';
    const p = h - d.vec3f(0, 0.17 + pose.$.look.z, -0.012);
    const dome = std.max(ellipsoid(p, d.vec3f(0.205, 0.165, 0.215)), -p.y);
    const brim = ellipsoid(p - d.vec3f(0, 0.004, 0.035), d.vec3f(0.243, 0.019, 0.275));
    const beside = std.min(std.abs(p.x), std.abs(std.abs(p.x) - 0.095));
    // Rounded over, so the ribs swell out of the dome
    const rib = std.max(
      opSmoothUnion(ellipsoid(p, d.vec3f(0.22, 0.184, 0.23)) * -1, 0.014 - beside, 0.016) * -1,
      -p.y,
    );
    return opSmoothUnion(opSmoothUnion(dome, brim, 0.02), rib, 0.012);
  };

  /** The nearest part that has no fur. */
  const partsOf = (p: d.v3f, h: d.v3f) => {
    'use gpu';
    const part = Part({ away: 10, kind: FUR, at: h });
    for (const k of tgpu.unroll([0, 1])) {
      const hand = pose.$.arms[k * 3 + 2].xyz;
      const q = p - hand;
      const palm = opSmoothUnion(
        sdSphere(q, 0.055),
        std.min(
          sdSphere(q - d.vec3f(-0.034, 0.028, 0.03), 0.024),
          std.min(
            sdSphere(q - d.vec3f(0, 0.036, 0.036), 0.024),
            sdSphere(q - d.vec3f(0.034, 0.028, 0.03), 0.024),
          ),
        ),
        0.018,
      );
      if (palm < part.away) {
        part.away = palm;
        part.kind = PAW;
      }
      // Webbed feet, scalloped at the toes
      const f = p - pose.$.feet[k].xyz;
      const toes = 1 - 0.13 * std.abs(std.sin(f.x * 46)) * std.smoothstep(0.02, 0.12, f.z);
      const foot =
        ellipsoid(f - d.vec3f(0, 0.004, 0.05), d.vec3f(0.098, 0.036, 0.145 * toes)) * 0.8;
      if (foot < part.away) {
        part.away = foot;
        part.kind = PAW;
      }
    }
    const t = tailAt(p);
    const tail = tailOf(t);
    if (tail < part.away) {
      part.away = tail;
      part.kind = TAIL;
      part.at = d.vec3f(t);
    }

    const m = d.vec3f(std.abs(h.x), h.yz);
    const jaw = pose.$.face.y;
    const gape =
      ellipsoid(
        m - d.vec3f(0, -0.092 - jaw * 0.05, 0.176),
        d.vec3f(0.05 + pose.$.face.w * 0.018, 0.014 + jaw * 0.062, 0.036),
      ) * HEAD;
    if (gape < part.away) {
      part.away = gape;
      part.kind = MOUTH;
      part.at = d.vec3f(h);
    }
    // Two proud incisors, a hair apart
    const b = std.abs(m - d.vec3f(0.0265, -0.108, 0.224)) - d.vec3f(0.018, 0.037, 0.004);
    const tooth =
      (std.length(std.max(b, d.vec3f())) + std.min(std.max(b.x, std.max(b.y, b.z)), 0) - 0.0065) *
      HEAD;
    if (tooth < part.away) {
      part.away = tooth;
      part.kind = TOOTH;
      part.at = d.vec3f(h);
    }
    const nose = ellipsoid(m - d.vec3f(0, 0.024, 0.236), d.vec3f(0.041, 0.028, 0.026)) * HEAD;
    if (nose < part.away) {
      part.away = nose;
      part.kind = NOSE;
      part.at = d.vec3f(h);
    }
    const eye = sdSphere(m - d.vec3f(0.077, 0.083, 0.17), 0.041) * HEAD;
    if (eye < part.away) {
      part.away = eye;
      part.kind = EYE;
      part.at = d.vec3f(h);
    }
    const angry = pose.$.face.z;
    const brow =
      capsule(
        m,
        d.vec3f(0.034, 0.138 - angry * 0.024, 0.207),
        d.vec3f(0.118, 0.136 + angry * 0.012, 0.172),
        0.0125,
      ) * HEAD;
    if (brow < part.away) {
      part.away = brow;
      part.kind = BROW;
    }
    const hat = hatOf(h) * HEAD * 0.9;
    if (hat < part.away) {
      part.away = hat;
      part.kind = HAT;
      part.at = d.vec3f(h);
    }
    return part;
  };

  const field = (p: d.v3f) => {
    'use gpu';
    const h = headAt(p);
    if (passes.depthOnly.$) {
      return std.min(skinOf(p, h), std.min(hatOf(h) * HEAD * 0.9, tailOf(tailAt(p))));
    }
    return std.min(furry(p, h), partsOf(p, h).away);
  };

  return { pose, headAt, partsOf, furry, field };
}

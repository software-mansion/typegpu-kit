// The cat's head: its shape, and what is painted on its face

import { d, std, type TgpuUniform } from 'typegpu';
import { BONES, HEAD } from './pose.ts';

/** Parts of the creature with colours of their own, in the picture's fourth channel. */
export const [FUR, EYE, GLINT, MOUTH, NOSE] = [0, 1, 2, 3, 4];

const Link = d.struct({ a: d.vec4f, b: d.vec4f, slope: d.vec4f });
/** The cat as it is now: its bones, its head and what its face does. */
export const Cat = d.struct({
  links: d.arrayOf(Link, BONES),
  headAt: d.vec4f,
  forward: d.vec4f,
  up: d.vec4f,
  right: d.vec4f,
  /** The way to its body's right. */
  side: d.vec4f,
  /** Where its feet are in points, and points to a unit. */
  root: d.vec2f,
  scale: d.f32,
  count: d.u32,
  /** The box it is in, in units about its feet: left, bottom, right and top. */
  box: d.vec4f,
  jaw: d.f32,
  eyes: d.f32,
  /** Where the pupils look from straight ahead, and how wide they are open. */
  gaze: d.vec2f,
  pupil: d.f32,
  /** How much of its body shows, and of its eyes. */
  ink: d.f32,
  glow: d.f32,
});

export const melt = (a: number, b: number, k: number) => {
  'use gpu';
  const h = std.max(k - std.abs(a - b), 0) / k;
  return std.min(a, b) - h * h * k * 0.25;
};

const limb = (p: d.v3f, a: d.v3f, b: d.v3f, ra: number, rb: number) => {
  'use gpu';
  const ab = b - a;
  const h = std.saturate(std.dot(p - a, ab) / std.dot(ab, ab));
  return std.length(p - a - ab * h) - std.mix(ra, rb, h);
};

const oval = (p: d.v3f, r: d.v3f) => {
  'use gpu';
  const k = std.length(p / r);
  return (k * (k - 1)) / std.max(std.length(p / (r * r)), 1e-4);
};

const turned = (p: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(p.x * c - p.y * s, p.x * s + p.y * c);
};

/** Where an eye is on the right of a head of size 1, its size, and how far a whisker reaches. */
const EYE_AT = d.vec3f(0.66, 0.12, 0.4);
const EYE_SIZE = 0.265;
/** The way that eye faces. */
const EYE_WAY = std.normalize(d.vec3f(0.86, 0.1, 0.46));

/** Whiskers, as strokes to either side of the muzzle. Returns the distance in heads. */
export const whiskersAt = (q: d.v3f) => {
  'use gpu';
  const m = d.vec3f(q.xy, std.abs(q.z));
  const from = d.vec3f(0.86, -0.24, 0.3);
  let near = limb(m, from, d.vec3f(0.62, -0.05, 1.55), 0.035, 0.02);
  near = std.min(near, limb(m, from, d.vec3f(0.62, -0.38, 1.6), 0.035, 0.02));
  return near;
};

/**
 * Where the line towards the reader through `q` meets the flat disc of the nearest eye, across and
 * up in that eye's radii: eyes stay round over the curves of a face.
 */
const inEye = (q: d.v3f, way: d.v3f) => {
  'use gpu';
  const flip = d.vec3f(1, 1, std.select(d.f32(-1), d.f32(1), q.z >= 0));
  const near = q * flip;
  const along = way * flip;
  const facing = std.dot(along, EYE_WAY);
  if (facing < 0.1) {
    return d.vec2f(9);
  }
  const off = near + along * (std.dot(EYE_AT - near, EYE_WAY) / facing) - EYE_AT;
  const across = std.normalize(d.vec3f(0, 0, 1) - EYE_WAY * EYE_WAY.z);
  const up = std.normalize(d.vec3f(0, 1, 0) - EYE_WAY * EYE_WAY.y);
  return d.vec2f(std.dot(off, across), std.dot(off, up)) / EYE_SIZE;
};

/** The head of a cat, in a space of its own: ahead, up and to its right, in heads. */
export function createHead(cat: TgpuUniform<typeof Cat>) {
  /** A point in the head's space: ahead, up and to its right, in heads. */
  const inHead = (p: d.v3f) => {
    'use gpu';
    const q = (p - cat.$.headAt.xyz) / HEAD;
    return d.vec3f(
      std.dot(q, cat.$.forward.xyz),
      std.dot(q, cat.$.up.xyz),
      std.dot(q, cat.$.right.xyz),
    );
  };

  /** The skull, cheeks, muzzle, jaw and ears, in heads. */
  const headAt = (q: d.v3f) => {
    'use gpu';
    const m = d.vec3f(q.xy, std.abs(q.z));
    let near = oval(q - d.vec3f(0, 0.05, 0), d.vec3f(0.86, 0.8, 0.95));
    near = melt(near, oval(m - d.vec3f(0.22, -0.28, 0.5), d.vec3f(0.5, 0.42, 0.46)), 0.2);
    near = melt(near, oval(m - d.vec3f(0.78, -0.27, 0.17), d.vec3f(0.3, 0.23, 0.27)), 0.1);
    // The jaw hangs from below the ears
    const hinge = d.vec2f(0.1, -0.3);
    const swung = turned(q.xy - hinge, cat.$.jaw * 0.75) + hinge;
    const chin = oval(d.vec3f(swung, q.z) - d.vec3f(0.55, -0.5, 0), d.vec3f(0.44, 0.15, 0.3));
    near = melt(near, chin, 0.07);
    // Ears: cones pressed flat, hollow in front
    const e = m - d.vec3f(-0.08, 0.66, 0.55);
    const lean = turned(e.zy, 0.34);
    const ear = d.vec3f(e.x, lean.y, lean.x);
    const h = std.saturate(ear.y / 1);
    const wide = std.mix(0.42, 0.03, h);
    const flat = std.length(d.vec3f(ear.x * 2.1, std.max(std.abs(ear.y - 0.5) - 0.5, 0), ear.z));
    near = melt(near, (flat - wide) * 0.5, 0.06);
    return near;
  };

  /** What is painted on the face at `q`, seen from `way`: its ink, and which part it is. */
  const faceAt = (q: d.v3f, way: d.v3f, ink: number) => {
    'use gpu';
    const m = d.vec3f(q.xy, std.abs(q.z));
    let shade = d.f32(ink);
    let part = d.f32(FUR);
    if (q.x > 0.1) {
      // Eyes: almonds of light with a pupil, under lids
      const side = std.sign(q.z);
      const e = turned(inEye(q, way), -0.16);
      const lid = std.max(cat.$.eyes, 0.02);
      const almond = std.length(d.vec2f(e.x, e.y / lid)) - 1;
      const rim = std.length(d.vec2f(e.x, e.y / (lid + 0.1)) / 1.11) - 1;
      if (rim < 0) {
        part = EYE;
        shade = 1;
      }
      if (almond < 0) {
        part = EYE;
        const look = e - d.vec2f(cat.$.gaze.x * side, cat.$.gaze.y);
        const pupil = std.length(look / d.vec2f(cat.$.pupil, 0.78)) - 1;
        const glint = std.length(look - d.vec2f(-0.18 * side, 0.34)) - 0.17;
        shade = std.select(d.f32(0.05), d.f32(1), pupil < 0);
        if (glint < 0) {
          part = GLINT;
          shade = 0;
        }
      }
      // The nose, and the mouth's line under it
      const nose = d.vec2f(std.abs(q.z), q.y + 0.1);
      if (q.x > 0.7 && nose.y < 0.09 && nose.y > -0.12 && nose.x < 0.09 + nose.y) {
        part = NOSE;
        shade = 1;
      }
      if (q.x > 0.7 && std.abs(q.z) < 0.025 && q.y < -0.18 && q.y > -0.36) {
        shade = 1;
      }
      const smile = std.abs(q.y + 0.36 + 0.12 * std.cos(m.z * 9));
      if (q.x > 0.55 && smile < 0.03 && m.z < 0.42 && cat.$.jaw < 0.15) {
        shade = 1;
      }
    }
    // A white muzzle
    const pale = std.length((m - d.vec3f(0.95, -0.36, 0.14)) / d.vec3f(0.6, 0.3, 0.34)) - 1;
    if (part === FUR && q.x > 0.4 && shade < 1) {
      shade *= std.mix(0.02, 1, std.smoothstep(-0.25, 0.05, pale));
    }
    // Inside of the open mouth, with a row of teeth
    if (
      cat.$.jaw > 0.12 &&
      q.x > 0.3 &&
      q.y < -0.36 &&
      q.y > -0.42 - cat.$.jaw * 0.6 &&
      m.z < 0.34
    ) {
      part = MOUTH;
      shade = 0.95;
      const tooth = std.abs(m.z - 0.2) * 3.2 + (q.y + 0.36) * -1;
      if (tooth < 0.2) {
        part = FUR;
        shade = 0;
      }
    }
    // Ears are dark, so that their points stand out over the page
    if (part === FUR && m.y > 0.84) {
      shade = std.max(shade, 0.92);
    }
    return d.vec2f(shade, part);
  };

  return { inHead, headAt, faceAt };
}

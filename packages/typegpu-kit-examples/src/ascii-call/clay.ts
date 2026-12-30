// What the cast is modelled with: poses, distance fields that carry a material, and eyes

import { opSmoothUnion } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';

/** How a member holds itself this frame. */
export const Pose = d.struct({
  /** The head's axes in the world. In w: seconds, how open the mouth is, and how shut the eyes. */
  right: d.vec4f,
  up: d.vec4f,
  front: d.vec4f,
  /** Where the eyes look, in the world. */
  gaze: d.vec4f,
  /** How far the head leans. */
  lean: d.vec4f,
  /** A gesture of the member's own, such as raised arms, and its temper. */
  act: d.vec4f,
  /** The middle of the picture, half its height, and 1 where ink stands for shade. */
  frame: d.vec4f,
  /** Where it is drawn in the stage: left, top, width and height in texels. */
  stage: d.vec4f,
  /** Its tile on the page: left, top, width and height in pixels, and how far it is lifted. */
  tile: d.vec4f,
  lift: d.f32,
  /** How much of the tile's width shows the figure itself. */
  bare: d.f32,
});

/** The pose of whoever is being drawn. */
export const me = tgpu.privateVar(Pose);

/** Materials by index, in the order each member lists its inks. */
export const BODY = 0;
export const ACCENT = 1;
export const WHITE = 2;
export const DARK = 3;
export const EXTRA = 4;
export const TRIM = 5;
/** The line round an eye. */
export const LASH = 6;

/** A distance and a material: the nearer of two. */
export const nearer = (a: d.v2f, b: d.v2f) => {
  'use gpu';
  return std.select(b, a, a.x < b.x);
};

export const blended = (a: number, b: number, k: number) => {
  'use gpu';
  return opSmoothUnion(a, b, k);
};

/** A rod whose ends differ in thickness. */
export const rod = (p: d.v3f, a: d.v3f, b: d.v3f, from: number, to: number) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.dot(along, along));
  return std.length(p - a - along * t) - std.mix(from, to, t);
};

/** About how far an ellipsoid is. */
export const egg = (p: d.v3f, radii: d.v3f) => {
  'use gpu';
  const near = std.length(p / radii);
  return (near * (near - 1)) / std.max(std.length(p / (radii * radii)), 0.001);
};

/** Turns about x, tipping what faces the viewer down. */
export const tipped = (p: d.v3f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec3f(p.x, p.y * c + p.z * s, p.z * c - p.y * s);
};

/** Turns in the plane of the picture. */
export const rolled = (p: d.v3f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec3f(p.x * c + p.y * s, p.y * c - p.x * s, p.z);
};

/** A point as the head sees it, from the joint it turns about. */
export const headed = (p: d.v3f, joint: d.v3f) => {
  'use gpu';
  const from = p - joint - me.$.lean.xyz;
  return d.vec3f(
    std.dot(from, me.$.right.xyz),
    std.dot(from, me.$.up.xyz),
    std.dot(from, me.$.front.xyz),
  );
};

/** An eyeball at `at` in the head's frame, with a pupil `size` wide that looks where `me` does. */
export const eye = (q: d.v3f, at: d.v3f, radius: number, size: number) => {
  'use gpu';
  const local = q - at;
  const far = std.length(local);
  const toward = local / std.max(far, 0.001);
  const gaze = d.vec3f(
    std.dot(me.$.gaze.xyz, me.$.right.xyz),
    std.dot(me.$.gaze.xyz, me.$.up.xyz),
    std.dot(me.$.gaze.xyz, me.$.front.xyz),
  );
  // Eyes stay on the viewer's side of the head
  const ahead = std.normalize(d.vec3f(gaze.xy, std.max(gaze.z, 0.45)));
  let seen = std.select(d.f32(WHITE), d.f32(DARK), std.dot(toward, ahead) > 1 - size);
  // Where it turns from the viewer, a line sets it off from the face
  const viewer = d.vec3f(me.$.right.z, me.$.up.z, me.$.front.z);
  if (std.dot(toward, viewer) < 0.52) {
    seen = LASH;
  }
  const lid = 1.05 - 2.1 * me.$.front.w;
  return d.vec2f(far - radius, std.select(seen, d.f32(BODY), toward.y > lid));
};

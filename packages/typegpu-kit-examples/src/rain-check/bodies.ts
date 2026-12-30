// What a meeting is on the GPU, and the turns and leans its kernels and drawings share

import { d, std } from 'typegpu';

/** Where a meeting is in its life: in the week, over the edge, or gone. */
export const HERE = 0;
export const FALLING = 1;
export const GONE = 2;

export const Body = d.struct({
  /** The middle of its underside. */
  at: d.vec3f,
  yaw: d.f32,
  velocity: d.vec3f,
  spin: d.f32,
  /** Lean about x and z, as an angle around each, and how fast it leans. */
  lean: d.vec2f,
  leaning: d.vec2f,
  /** Cosine and sine of the yaw. */
  facing: d.vec2f,
  /** From 0 standing on the page, where it is terrain, to 1 free in the water. */
  afloat: d.f32,
  /** How deep it sits in the water, the head it presses down with. */
  sunk: d.f32,
  squash: d.f32,
  squashing: d.f32,
  scale: d.f32,
  /** Seconds until it is put back in its slot, or below 0. */
  wait: d.f32,
  life: d.u32,
  /** 1 while it wants to float, 0 while it stands. */
  free: d.u32,
  /** 1 while it is jammed at the spout. */
  stuck: d.u32,
});

/** A meeting as booked: its slot, its shape, and when it lands there again. */
export const Plan = d.struct({
  home: d.vec2f,
  half: d.vec2f,
  height: d.f32,
  draft: d.f32,
  wait: d.f32,
});

/** What the hand and the story do to the meetings, written once a frame. */
export const Orders = d.struct({
  /** The pointer's ray. */
  origin: d.vec3f,
  /** Above 0 while the pointer is down. */
  holding: d.f32,
  direction: d.vec3f,
  /** Scales every draft: how much weight meetings carry. */
  weight: d.f32,
  /** Where the hand holds a meeting. */
  reach: d.vec2f,
  /** Changes with every frame that ticks, so orders count once. */
  beat: d.u32,
  /** 1 as a stroke picks up a meeting, 2 at a tap. */
  grab: d.u32,
  /** 1 as next week is booked, 3 as the stand-up dives, 2 as it comes back a duck, 4 as the sync pops out. */
  cue: d.u32,
});

/** `v` turned by a yaw whose cosine and sine are `facing`, from a body's space to the page's. */
export const turned = (v: d.v2f, facing: d.v2f) => {
  'use gpu';
  return d.vec2f(v.x * facing.x + v.y * facing.y, v.y * facing.x - v.x * facing.y);
};

export const unturned = (v: d.v2f, facing: d.v2f) => {
  'use gpu';
  return d.vec2f(v.x * facing.x - v.y * facing.y, v.y * facing.x + v.x * facing.y);
};

/** The velocity a spin gives at an offset. Yaw turns z towards x. */
export const swept = (offset: d.v2f, spin: number) => {
  'use gpu';
  return d.vec2f(offset.y, -offset.x) * spin;
};

export const torque = (offset: d.v2f, force: d.v2f) => {
  'use gpu';
  return offset.y * force.x - offset.x * force.y;
};

export const cornerOf = (k: number, half: d.v2f) => {
  'use gpu';
  return half * d.vec2f(d.f32(k & 1) * 2 - 1, d.f32(k >> 1) * 2 - 1);
};

/** Corners of a box for `k` below 4, then the middles of its sides. */
export const probeOf = (k: number, half: d.v2f) => {
  'use gpu';
  if (k < 4) {
    return cornerOf(k, half);
  }
  const sign = d.f32(k & 1) * 2 - 1;
  return std.select(d.vec2f(0, sign), d.vec2f(sign, 0), k < 6) * half;
};

/** The rotation of a body as a unit quaternion: its yaw, then its lean. */
export const poseOf = (yaw: number, lean: d.v2f) => {
  'use gpu';
  const angle = std.length(lean);
  const s = std.sin(angle / 2) / std.max(angle, 1e-5);
  const l = d.vec4f(lean.x * s, 0, lean.y * s, std.cos(angle / 2));
  const y = d.vec4f(0, std.sin(yaw / 2), 0, std.cos(yaw / 2));
  return d.vec4f(
    y.xyz * l.w + l.xyz * y.w + std.cross(l.xyz, y.xyz),
    l.w * y.w - std.dot(l.xyz, y.xyz),
  );
};

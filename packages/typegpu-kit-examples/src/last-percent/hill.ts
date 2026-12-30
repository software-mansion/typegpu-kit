// The near hill's shapes, as distances: a house, a tree with a swing, and somebody

import { opSmoothUnion, sdBox3d, sdCapsule, sdSphere } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import type { Inside } from './inside.ts';
import { APART, hillAt, HOUSE, SWING, TREE } from './life.ts';

export const [GRASS, WALL, ROOF, BARK, LEAF, JUMPER, SKIN, DARK] = [0, 1, 2, 3, 4, 5, 6, 7];

const Hit = d.struct({ distance: d.f32, kind: d.f32 });

export const HOUSE_AT = d.vec3f(HOUSE[0], hillAt(HOUSE[0], HOUSE[1]) - 0.05, HOUSE[1]);
export const HALF = d.vec3f(1.55, 0.95, 1.05);
const TURN = 0.16;
const TREE_AT = d.vec3f(TREE[0], hillAt(TREE[0], TREE[1]), TREE[1]);
const HOOK = d.vec3f(SWING.x, hillAt(SWING.x, SWING.z) + SWING.height, SWING.z);
/** The big window on the house's front: its middle and half its side, and the door's. */
export const WINDOW = d.vec2f(-0.56, 1.16);
export const PANE = 0.76;
export const DOORWAY = d.vec2f(0.95, 0.68);
export const DOOR_HALF = d.vec2f(0.34, 0.68);

const closer = tgpu.fn(
  [Hit, d.f32, d.f32],
  Hit,
)((a, distance, kind) => {
  'use gpu';
  if (distance < a.distance) {
    return Hit({ distance, kind });
  }
  return Hit(a);
});

/** Into the house's own frame, from the middle of its floor. */
export const homeward = (p: d.v3f) => {
  'use gpu';
  const q = p - HOUSE_AT;
  const c = std.cos(d.f32(TURN));
  const s = std.sin(d.f32(TURN));
  return d.vec3f(c * q.x - s * q.z, q.y, s * q.x + c * q.z);
};

const house = (p: d.v3f) => {
  'use gpu';
  const q = homeward(p);
  const near = sdBox3d(q - d.vec3f(0, 1.6, 0), d.vec3f(1.9, 1.9, 1.5));
  if (near > 0.5) return Hit({ distance: near, kind: WALL });
  // The gable points at the eye
  const slope = d.vec2f(std.abs(q.x), q.y - 3.05);
  const rise = std.dot(slope, d.vec2f(0.6, 0.8));
  const walls = std.max(std.max(std.abs(q.x) - HALF.x, std.abs(q.z) - HALF.z), std.max(-q.y, rise));
  let hit = Hit({ distance: walls, kind: WALL });
  const roof = std.max(
    std.abs(rise - 0.05) - 0.07,
    std.max(std.abs(q.z) - 1.3, std.abs(q.x) - 1.9),
  );
  hit = closer(hit, roof, ROOF);
  hit = closer(hit, sdBox3d(q - d.vec3f(0.85, 2.75, -0.35), d.vec3f(0.17, 0.62, 0.17)), ROOF);
  // The frames of the window and the door, and a sill
  const w = std.abs(q.xy - WINDOW);
  const frame = std.abs(std.max(w.x, w.y) - PANE) - 0.055;
  hit = closer(hit, std.max(frame, std.abs(q.z - HALF.z) - 0.05), DARK);
  const sill = sdBox3d(
    q - d.vec3f(WINDOW.x, WINDOW.y - PANE - 0.06, HALF.z + 0.06),
    d.vec3f(0.9, 0.05, 0.13),
  );
  hit = closer(hit, sill, DARK);
  return hit;
};

const ground = (p: d.v3f) => {
  'use gpu';
  return (p.y - hillAt(p.x, p.z)) * 0.85;
};

export function createHill({ world, joints }: Inside) {
  const person = (p: d.v3f) => {
    'use gpu';
    const middle = std.length(p - joints.$[1].xyz) - 1;
    if (middle > 0.4) return Hit({ distance: middle, kind: DARK });
    let hit = Hit({
      distance: opSmoothUnion(
        sdCapsule(p, joints.$[0].xyz, joints.$[1].xyz, 0.14),
        sdSphere(p - joints.$[0].xyz, 0.17),
        0.08,
      ),
      kind: JUMPER,
    });
    const arms = std.min(
      sdCapsule(p, joints.$[1].xyz + d.vec3f(0, 0.03, 0), joints.$[3].xyz, 0.052),
      sdCapsule(p, joints.$[1].xyz + d.vec3f(0, 0.03, 0), joints.$[4].xyz, 0.052),
    );
    hit = closer(hit, arms, JUMPER);
    const legs = std.min(
      sdCapsule(p, joints.$[0].xyz, joints.$[5].xyz, 0.062),
      sdCapsule(p, joints.$[0].xyz, joints.$[6].xyz, 0.062),
    );
    hit = closer(hit, legs, DARK);
    hit = closer(hit, sdSphere(p - joints.$[2].xyz, 0.185), SKIN);
    // A bobble hat
    const hat = std.max(
      sdSphere(p - joints.$[2].xyz - d.vec3f(0, 0.02, 0), 0.205),
      joints.$[2].y + 0.04 - p.y,
    );
    hit = closer(
      hit,
      std.min(hat, sdSphere(p - joints.$[2].xyz - d.vec3f(0, 0.25, 0), 0.07)),
      JUMPER,
    );
    return hit;
  };

  const tree = (p: d.v3f) => {
    'use gpu';
    const q = p - TREE_AT;
    const near = sdSphere(q - d.vec3f(-0.3, 2.9, 0), 2.6);
    if (near > 0.5 && std.length(q.xz) > 1)
      return Hit({ distance: std.min(near, std.length(q.xz) - 0.5), kind: LEAF });
    let wood = opSmoothUnion(
      sdCapsule(q, d.vec3f(0, -0.2, 0), d.vec3f(0.12, 1.7, 0), 0.17),
      sdCapsule(q, d.vec3f(0.12, 1.7, 0), d.vec3f(-0.25, 3.3, 0), 0.13),
      0.12,
    );
    wood = opSmoothUnion(
      wood,
      sdCapsule(q, d.vec3f(0, 2.75, 0.05), d.vec3f(-1.75, 3.25, 0.36), 0.075),
      0.12,
    );
    wood = opSmoothUnion(
      wood,
      sdCapsule(q, d.vec3f(0.08, 1.9, 0), d.vec3f(1.05, 3.1, 0.1), 0.08),
      0.1,
    );
    let hit = Hit({ distance: wood, kind: BARK });
    let crown = sdSphere(q - d.vec3f(-0.25, 4.1, 0), 1.02);
    crown = opSmoothUnion(crown, sdSphere(q - d.vec3f(1.0, 3.6, 0.1), 0.78), 0.2);
    crown = opSmoothUnion(crown, sdSphere(q - d.vec3f(-1.25, 3.85, 0.15), 0.72), 0.2);
    crown = opSmoothUnion(crown, sdSphere(q - d.vec3f(0.5, 4.55, -0.2), 0.8), 0.2);
    crown = opSmoothUnion(crown, sdSphere(q - d.vec3f(1.62, 3.95, -0.1), 0.4), 0.15);
    crown = opSmoothUnion(crown, sdSphere(q - d.vec3f(-0.75, 4.85, 0.1), 0.52), 0.15);
    if (crown < 0.4) {
      const breeze = std.sin(world.$.time * 0.8) * 0.05;
      const tuft = std.sin(q * 5.3 + d.vec3f(breeze * 4, 1, 2)) + std.sin(q.yzx * 3.1) * 0.6;
      const twig = std.sin(q * 14.7 + tuft * 1.3);
      const leaves = tuft.x * tuft.y * tuft.z * 0.13 + twig.x * twig.y * twig.z * 0.09;
      crown = (crown + leaves) * 0.62;
    }
    hit = closer(hit, crown, LEAF);
    // The swing's ropes and seat
    const angle = world.$.swing;
    const seat = HOOK + d.vec3f(std.sin(angle), -std.cos(angle), 0) * SWING.rope;
    const apart = d.vec3f(APART[0], 0, APART[1]);
    const ropes = std.min(
      sdCapsule(p, HOOK + apart, seat + apart, 0.016),
      sdCapsule(p, HOOK - apart, seat - apart, 0.016),
    );
    hit = closer(hit, ropes, DARK);
    hit = closer(hit, sdCapsule(p, seat + apart * 1.5, seat - apart * 1.5, 0.06), ROOF);
    return hit;
  };

  const things = (p: d.v3f) => {
    'use gpu';
    let hit = house(p);
    const wood = tree(p);
    hit = closer(hit, wood.distance, wood.kind);
    if (world.$.inside < 0.5) {
      const who = person(p);
      hit = closer(hit, who.distance, who.kind);
    }
    return hit;
  };

  const sceneAt = (p: d.v3f) => {
    'use gpu';
    return closer(things(p), ground(p), GRASS);
  };

  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.004;
    return std.normalize(
      e.xyy * sceneAt(p + e.xyy).distance +
        e.yyx * sceneAt(p + e.yyx).distance +
        e.yxy * sceneAt(p + e.yxy).distance +
        e.xxx * sceneAt(p + e.xxx).distance,
    );
  };

  const sunShadow = (p: d.v3f, sun: d.v3f) => {
    'use gpu';
    let light = d.f32(1);
    let t = d.f32(0.05);
    for (let i = d.u32(0); i < 30; i++) {
      const near = things(p + sun * t).distance;
      light = std.min(light, 0.5 + (11 * near) / t);
      t += std.clamp(near, 0.05, 0.7);
      if (light < 0.02 || t > 11) {
        break;
      }
    }
    return std.smoothstep(0, 1, light);
  };

  return { things, sceneAt, normalAt, sunShadow };
}

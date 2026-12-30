// A clay colleague as a distance field: head, hair, pyjamas and party hat, arms, mug, lamp and
// keyboard, and the dog who takes over. Units are about a hand's length; the desk's top is y = 0

import { opSmoothUnion, sdCapsule, sdRoundedBox3d, sdSphere } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';

/** How a colleague looks, which never changes. Colours are linear. */
export const Look = d.struct({
  skin: d.vec3f,
  shirt: d.vec3f,
  hair: d.vec3f,
  trim: d.vec3f,
});

/** How a colleague sits at this moment, moved by `acting.ts`. Four floats a field. */
export const Pose = d.struct({
  /** The head's middle, and how far the eyes are open. */
  head: d.vec4f,
  /** The head's turn, as a quaternion. */
  turn: d.vec4f,
  /** The chest, and how far the mouth is open. */
  chest: d.vec4f,
  /** Each hand with the smile and the sunglasses, and each elbow with the nightcap and the hat. */
  left: d.vec4f,
  right: d.vec4f,
  leftElbow: d.vec4f,
  rightElbow: d.vec4f,
  /** The mug's middle, and its tilt. */
  mug: d.vec4f,
  /** The lamp's light, the screen's light, how far the person has sunk and the dog has risen. */
  more: d.vec4f,
});

export const POSE_FLOATS = d.sizeOf(Pose) / 4;

/** The colleague this pixel is about, read once from the buffers. */
export const who = tgpu.privateVar(Pose);
export const row = tgpu.privateVar(d.u32);
/** 1 where the window has room for the lamp. */
export const roomy = tgpu.privateVar(d.f32);

/** What a surface is made of, as `field` returns beside the distance. */
export const OF = {
  desk: 0,
  skin: 1,
  shirt: 2,
  hair: 3,
  trim: 4,
  keyboard: 5,
  shade: 6,
  metal: 7,
  mug: 8,
  fur: 9,
  ear: 10,
  dark: 11,
  hat: 12,
  cap: 13,
  brim: 14,
} as const;

/** The head's radius, and where the lamp's bulb hangs. */
export const HEAD = 0.54;
export const LAMP = d.vec3f(1.12, 0.86, -0.1);
/** The keyboard's middle and half size. */
export const KEYS = { middle: d.vec3f(0, 0.05, 0.42), half: d.vec3f(0.62, 0.045, 0.2) };
/** The back and front edges of the desk. */
export const DESK = { back: -0.62, front: 0.86 };

const nearer = (a: d.v2f, b: d.v2f) => {
  'use gpu';
  return std.select(b, a, a.x < b.x);
};

/** A vector turned by a unit quaternion, or back by its conjugate. */
export const turned = (v: d.v3f, q: d.v4f) => {
  'use gpu';
  const t = std.cross(q.xyz, v) * 2;
  return v + t * q.w + std.cross(q.xyz, t);
};

/** A point as the head sees it: the face looks along z. */
export const toHead = (point: d.v3f) => {
  'use gpu';
  const q = who.$.turn;
  return turned(point - who.$.head.xyz, d.vec4f(q.xyz * -1, q.w));
};

/** A cone from `radius` at y = 0 to a point at `height`, with a softened skin. */
const cone = (p: d.v3f, radius: number, height: number) => {
  'use gpu';
  const q = d.vec2f(std.length(p.xz), p.y);
  const side = std.normalize(d.vec2f(height, radius));
  return std.max(std.dot(q - d.vec2f(0, height), side), -p.y) - 0.02;
};

/** The hair, cut along a plane over the brow. Each colleague has their own. */
const hairOf = (p: d.v3f) => {
  'use gpu';
  const shell = std.length(p - d.vec3f(0, 0.07, -0.06)) - 0.565;
  const brow = std.dot(p, d.vec3f(0, -0.72, 0.694));
  const cap = std.max(shell, brow - 0.13);
  switch (row.$) {
    case 0: {
      // Long, down both sides
      const side = d.vec3f(std.abs(p.x), p.yz);
      const lock = sdCapsule(
        side,
        d.vec3f(0.5, 0.1, -0.12),
        d.vec3f(0.56, -0.62 + 0.45 * who.$.leftElbow.w, -0.05),
        0.16,
      );
      return opSmoothUnion(cap, lock, 0.12);
    }
    case 1: {
      // A bun
      const bun = sdSphere(p - d.vec3f(0.02, 0.72, -0.12), 0.23);
      return opSmoothUnion(cap, bun, 0.06);
    }
    case 2: {
      // A flat top
      const top = sdRoundedBox3d(p - d.vec3f(0, 0.5, -0.06), d.vec3f(0.42, 0.24, 0.4), 0.1);
      return opSmoothUnion(cap, top, 0.08);
    }
    case 3: {
      // A side parting that sweeps over
      const sweep = sdCapsule(p, d.vec3f(-0.3, 0.42, 0.28), d.vec3f(0.36, 0.56, 0.12), 0.15);
      return opSmoothUnion(cap, sweep, 0.1);
    }
    case 4: {
      // Windswept, with a full beard and a moustache
      const tuft = opSmoothUnion(
        sdCapsule(p, d.vec3f(-0.34, 0.4, 0.22), d.vec3f(0.12, 0.62, 0.16), 0.15),
        sdCapsule(p, d.vec3f(0.1, 0.6, 0.1), d.vec3f(0.5, 0.56, 0), 0.13),
        0.06,
      );
      const curl = 0.02 * std.sin(p.x * 21) * std.sin(p.y * 19);
      const jaw = std.length(p - d.vec3f(0, -0.16, 0.03)) - 0.56 - curl;
      const cheek = p.y * 0.9 - std.abs(p.x) * 0.42 + 0.36;
      const beard = std.max(jaw, cheek);
      const side = d.vec3f(std.abs(p.x), p.yz);
      const lip = sdCapsule(side, d.vec3f(0.04, -0.165, 0.535), d.vec3f(0.17, -0.2, 0.49), 0.045);
      return std.min(opSmoothUnion(std.max(shell, brow - 0.02), tuft, 0.1), std.min(beard, lip));
    }
    case 5: {
      // An afro
      const cloud = std.length(p - d.vec3f(0, 0.2, -0.14)) - 0.74;
      return std.max(cloud, brow - 0.1);
    }
    case 6: {
      // Two plaits
      const side = d.vec3f(std.abs(p.x), p.yz);
      const plait = sdCapsule(
        side,
        d.vec3f(0.52, -0.05, -0.05),
        d.vec3f(0.62, -0.7 + 0.4 * who.$.leftElbow.w, 0.08),
        0.105,
      );
      return opSmoothUnion(cap, plait - 0.018 * std.sin(p.y * 38), 0.05);
    }
    case 7: {
      // A bowl cut with a straight fringe
      const bowl = std.max(shell, 0.13 - p.y);
      const nape = std.max(shell, p.z - 0.02 + std.max(0, -p.y - 0.25) * 2);
      return std.min(bowl, nape) - 0.015;
    }
    default: {
      // Curls
      const wave = std.sin(p.x * 17) * std.sin(p.y * 17) * std.sin(p.z * 17);
      return opSmoothUnion(cap, sdSphere(p - d.vec3f(0, 0.34, 0.06), 0.42), 0.1) - 0.045 * wave;
    }
  }
};

/** Everything on the shoulders, in the head's space. */
const headOf = (p: d.v3f) => {
  'use gpu';
  const q = d.vec3f(std.abs(p.x), p.yz);
  let skull = std.length(p * d.vec3f(1, 0.97, 1.03)) - HEAD;
  skull = opSmoothUnion(skull, sdSphere(q - d.vec3f(0.55, -0.05, 0), 0.115), 0.04);
  skull = opSmoothUnion(skull, sdSphere(p - d.vec3f(0, -0.08, 0.57), 0.078), 0.03);
  const tucked = std.saturate(std.max(who.$.leftElbow.w, who.$.rightElbow.w));
  let near = nearer(
    d.vec2f(skull, OF.skin),
    // Hair is tucked under a hat
    d.vec2f(
      std.max(
        hairOf(p) + tucked * 0.05 + who.$.rightElbow.w * 0.09,
        p.y - 1.1 + who.$.leftElbow.w * 0.72 + who.$.rightElbow.w * 0.6,
      ),
      OF.hair,
    ),
  );

  const cap = who.$.leftElbow.w;
  if (cap > 0.02) {
    // A nightcap that falls to one side
    // It drops onto the head from above
    const gone = (1 - cap) * 0.28;
    const c = p - d.vec3f(0, (1 - cap) * 0.7, 0);
    const band =
      std.length(d.vec2f(std.length((c - d.vec3f(0, 0.3, -0.05)).xz) - 0.5, c.y - 0.3)) - 0.1;
    let cloth = std.max(std.length(c - d.vec3f(0, 0.12, -0.05)) - 0.62, 0.3 - c.y);
    cloth = opSmoothUnion(
      cloth,
      sdCapsule(c, d.vec3f(0, 0.62, -0.08), d.vec3f(0.42, 0.86, -0.06), 0.19),
      0.16,
    );
    cloth = opSmoothUnion(
      cloth,
      sdCapsule(c, d.vec3f(0.42, 0.86, -0.06), d.vec3f(0.78, 0.5, 0), 0.1),
      0.1,
    );
    const ball = sdSphere(c - d.vec3f(0.8, 0.38, 0), 0.145);
    near = nearer(near, d.vec2f(cloth + gone, OF.cap));
    near = nearer(near, d.vec2f(std.min(band, ball) + gone, OF.brim));
  }
  const hat = who.$.rightElbow.w;
  if (hat > 0.02) {
    const at = p - d.vec3f(0.1, 0.5 + (1 - hat) * 0.7, -0.02);
    near = nearer(near, d.vec2f(cone(at, 0.31, 0.6) + (1 - hat) * 0.25, OF.hat));
  }
  const shades = who.$.right.w;
  if (shades > 0.02) {
    // They slide down from the hair
    const at = q - d.vec3f(0.215, 0.05 + (1 - shades) * 0.5, 0.47);
    const lens = sdRoundedBox3d(at, d.vec3f(0.175, 0.125, 0.06), 0.055);
    const bridge = sdCapsule(
      q,
      d.vec3f(0, 0.1 + (1 - shades) * 0.5, 0.55),
      d.vec3f(0.5, 0.1 + (1 - shades) * 0.5, 0.26),
      0.028,
    );
    near = nearer(near, d.vec2f(std.min(lens, bridge), OF.dark));
  }
  return near;
};

const dogOf = (point: d.v3f) => {
  'use gpu';
  const p = point - d.vec3f(0, (who.$.more.w - 1) * 2.4, 0);
  const q = d.vec3f(std.abs(p.x), p.yz);
  let fur = sdCapsule(p, d.vec3f(0, -0.4, -0.5), d.vec3f(0, 0.45, -0.42), 0.42);
  let skull = std.length((p - d.vec3f(0, 1.16, -0.14)) * d.vec3f(0.95, 1.06, 1)) - 0.5;
  const snout = sdCapsule(p, d.vec3f(0, 0.98, 0.16), d.vec3f(0, 0.95, 0.42), 0.2);
  skull = opSmoothUnion(skull, snout, 0.12);
  fur = opSmoothUnion(fur, skull, 0.08);
  // Paws on the keyboard, typing
  fur = opSmoothUnion(
    fur,
    sdCapsule(q, d.vec3f(0.34, 0.3, -0.3), d.vec3f(0.3, 0.12, 0.26), 0.14),
    0.08,
  );
  const ear = sdCapsule(q, d.vec3f(0.42, 1.44, -0.16), d.vec3f(0.62, 0.98, -0.06), 0.15);
  const nose = sdSphere(p - d.vec3f(0, 1.06, 0.6), 0.095);
  const tie = std.max(
    std.abs(p.x) - 0.06 - std.max(0, 0.6 - p.y) * 0.14,
    std.max(std.abs(p.z + 0.02) - 0.05, std.abs(p.y - 0.42) - 0.24),
  );
  let near = nearer(d.vec2f(fur, OF.fur), d.vec2f(ear, OF.ear));
  near = nearer(near, d.vec2f(nose, OF.dark));
  return nearer(near, d.vec2f(tie, OF.trim));
};

/** The nearest surface at a point, and what it is made of. */
export const field = (point: d.v3f) => {
  'use gpu';
  const desk = sdRoundedBox3d(
    point - d.vec3f(0, -0.2, (DESK.back + DESK.front) / 2),
    d.vec3f(9, 0.2, (DESK.front - DESK.back) / 2),
    0.03,
  );
  let near = d.vec2f(desk, OF.desk);
  near = nearer(near, d.vec2f(sdRoundedBox3d(point - KEYS.middle, KEYS.half, 0.04), OF.keyboard));

  if (roomy.$ > 0.5) {
    // The lamp stands on the side the window's view is
    const foot = sdCapsule(point, d.vec3f(1.3, 0.02, -0.25), d.vec3f(1.3, 0.05, -0.25), 0.17);
    const stem = std.min(
      sdCapsule(point, d.vec3f(1.3, 0, -0.25), d.vec3f(1.42, 0.66, -0.25), 0.028),
      sdCapsule(point, d.vec3f(1.42, 0.66, -0.25), d.vec3f(1.17, 1.06, -0.12), 0.028),
    );
    const tilted = turned(point - (LAMP - d.vec3f(0, 0.03, 0)), d.vec4f(0, 0, -0.17, 0.985));
    const shade = std.max(
      cone(tilted, 0.25, 0.32),
      0.1 - std.length(tilted - d.vec3f(0, -0.02, 0)),
    );
    near = nearer(near, d.vec2f(std.min(foot, stem), OF.metal));
    near = nearer(near, d.vec2f(shade, OF.shade));
  }

  // The mug and its handle
  const cup = turned(
    point - who.$.mug.xyz,
    d.vec4f(std.sin(who.$.mug.w), 0, 0, std.cos(who.$.mug.w)),
  );
  const wall = d.vec2f(std.length(cup.xz) - 0.135, std.abs(cup.y) - 0.15);
  const solid = std.length(std.max(wall, d.vec2f())) + std.min(std.max(wall.x, wall.y), 0) - 0.02;
  const hollow = std.max(std.length(cup.xz) - 0.115, 0.06 - cup.y);
  const ring = d.vec2f(std.length(cup.xy - d.vec2f(0.17, 0)) - 0.085, cup.z);
  near = nearer(near, d.vec2f(std.min(std.max(solid, -hollow), std.length(ring) - 0.028), OF.mug));

  if (who.$.more.w > 0.01) {
    near = nearer(near, dogOf(point));
  }
  if (who.$.more.z < 0.99) {
    const p = point + d.vec3f(0, who.$.more.z * 2.6, 0);
    const chest = who.$.chest.xyz;
    let shirt = sdCapsule(p, d.vec3f(0, -0.5, -0.55), chest, 0.4);
    shirt = opSmoothUnion(shirt, sdSphere(p - chest - d.vec3f(0, 0.08, 0), 0.34), 0.2);
    const l = chest + d.vec3f(-0.4, 0.06, 0.04);
    const r = chest + d.vec3f(0.4, 0.06, 0.04);
    const left = who.$.left.xyz;
    const right = who.$.right.xyz;
    const arms = std.min(
      std.min(
        sdCapsule(p, l, who.$.leftElbow.xyz, 0.15),
        sdCapsule(p, who.$.leftElbow.xyz, left, 0.125),
      ),
      std.min(
        sdCapsule(p, r, who.$.rightElbow.xyz, 0.15),
        sdCapsule(p, who.$.rightElbow.xyz, right, 0.125),
      ),
    );
    shirt = opSmoothUnion(shirt, arms, 0.08);
    near = nearer(near, d.vec2f(shirt, OF.shirt));
    const hands = std.min(sdSphere(p - left, 0.155), sdSphere(p - right, 0.155));
    near = nearer(near, d.vec2f(hands, OF.skin));
    // Nothing on the head reaches past a ball around it
    const head = toHead(p);
    const around = std.length(head - d.vec3f(0.05, 0.12, 0)) - 1.15;
    if (around < 0.25) {
      near = nearer(near, headOf(head));
    } else {
      near = nearer(near, d.vec2f(around, OF.skin));
    }
  }
  return near;
};

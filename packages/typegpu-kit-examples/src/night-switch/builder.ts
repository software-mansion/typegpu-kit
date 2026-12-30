// A small mesh builder: boxes, prisms, lathes and extrusions, with coordinates in world units along
// each surface for the dots to stick to

import { d } from 'typegpu';

/** What a surface is, for the shader. */
export const KIND = {
  land: 0,
  wall: 1,
  roof: 2,
  window: 3,
  leaf: 4,
  lamp: 5,
  letter: 6,
  body: 7,
  track: 8,
  knob: 9,
  cloud: 10,
  star: 11,
  sky: 12,
  solid: 13,
  figure: 14,
  trim: 15,
  sign: 16,
} as const;

/** How a vertex moves. */
export const MOVE = {
  still: 0,
  hop: 1,
  bend: 2,
  shake: 3,
  roll: 4,
  ride: 5,
  fly: 6,
  twinkle: 7,
  drift: 8,
} as const;

export const Corner = d.struct({
  position: d.vec3f,
  kind: d.u32,
  normal: d.vec3f,
  /** Share of light it reflects. */
  tone: d.f32,
  /** Place on a flat face and the face's size, for its outline, or a centre with w below 0. */
  face: d.vec4f,
  uv: d.vec2f,
  /** Where the thing it belongs to stands, x and z. */
  pivot: d.vec2f,
  /** Tells things apart, 0 to 1. */
  seed: d.f32,
  /** How high the wave throws it, in world units. */
  lift: d.f32,
  moves: d.u32,
});
const FLOATS = d.sizeOf(Corner) / 4;

export type V3 = readonly [number, number, number];
export type V2 = readonly [number, number];
export type V4 = readonly [number, number, number, number];

export interface Pen {
  kind: number;
  tone: number;
  pivot: V2;
  seed: number;
  lift: number;
  move: number;
}

/** Marks a corner of a face without an outline. */
const PLAIN: V4 = [0, 0, -1, -1];
/**
 * Level faces squeeze their z, since a low camera sees them foreshortened, so dots on them look
 * nearly round.
 */
export const LEVEL = 0.45;

const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const less = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const unit = (a: V3): V3 => {
  const length = Math.hypot(...a) || 1;
  return [a[0] / length, a[1] / length, a[2] / length];
};

/** Turns points round a vertical axis at `at`, which they are measured from. */
const placed = (at: V3, yaw = 0) => {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return (x: number, y: number, z: number): V3 => [
    at[0] + x * c + z * s,
    at[1] + y,
    at[2] - x * s + z * c,
  ];
};

export type Builder = ReturnType<typeof createBuilder>;

/** The `index`th number of an even, scattered sequence from 0 to 1 (Halton). */
export const scatter = (index: number, base: number) => {
  let value = 0;
  let share = 1;
  for (let i = index; i > 0; i = Math.floor(i / base)) {
    share /= base;
    value += share * (i % base);
  }
  return value;
};

export function createBuilder() {
  let floats = new Float32Array(FLOATS * 4096);
  let words = new Uint32Array(floats.buffer);
  let count = 0;
  const pen: Pen = { kind: KIND.solid, tone: 1, pivot: [0, 0], seed: 0, lift: 0, move: MOVE.still };

  const corner = (position: V3, normal: V3, uv: V2, face: V4 = PLAIN) => {
    if ((count + 1) * FLOATS > floats.length) {
      const grown = new Float32Array(floats.length * 2);
      grown.set(floats);
      floats = grown;
      words = new Uint32Array(floats.buffer);
    }
    const at = count++ * FLOATS;
    floats.set(position, at);
    words[at + 3] = pen.kind;
    floats.set(normal, at + 4);
    floats[at + 7] = pen.tone;
    floats.set(face, at + 8);
    floats.set(uv, at + 12);
    floats.set(pen.pivot, at + 14);
    floats[at + 16] = pen.seed;
    floats[at + 17] = pen.lift;
    words[at + 18] = pen.move;
  };

  /** A flat face through four corners, anticlockwise from its lower left, outlined by default. */
  const quad = (
    corners: readonly [V3, V3, V3, V3],
    { origin = [0, 0] as V2, level = 1, outlined = true } = {},
  ) => {
    const [a, b, c, e] = corners;
    const normal = unit(cross(less(b, a), less(e, a)));
    const width = Math.hypot(...less(b, a));
    const height = Math.hypot(...less(e, a));
    const top = Math.hypot(...less(c, e));
    const inset = (width - top) / 2;
    const [u, v] = origin;
    const spot = (x: number, y: number): V4 =>
      outlined ? [x * width, y * height, width, height] : PLAIN;
    const put = [
      () => corner(a, normal, [u, v], spot(0, 0)),
      () => corner(b, normal, [u + width, v], spot(1, 0)),
      () => corner(c, normal, [u + width - inset, v + height * level], spot(1, 1)),
      () => corner(e, normal, [u + inset, v + height * level], spot(0, 1)),
    ] as const;
    for (const i of [0, 1, 2, 0, 2, 3] as const) put[i]();
  };

  const triangle = (a: V3, b: V3, c: V3) => {
    const normal = unit(cross(less(b, a), less(c, a)));
    const along = unit(less(b, a));
    const up = cross(normal, along);
    for (const p of [a, b, c]) {
      const q = less(p, a);
      const uv: V2 = [
        q[0] * along[0] + q[1] * along[1] + q[2] * along[2],
        q[0] * up[0] + q[1] * up[1] + q[2] * up[2],
      ];
      corner(p, normal, uv);
    }
  };

  /** A box on `at`, its lower face's centre. `taper` scales its top. */
  const box = (at: V3, [w, h, l]: V3, { yaw = 0, taper = 1, outlined = true, lean = 0 } = {}) => {
    const p = placed(at, yaw);
    const x = w / 2;
    const z = l / 2;
    const X = x * taper;
    const Z = z * taper;
    const o = lean;
    const offset = pen.seed * 7;
    const side = { outlined };
    quad([p(-x, 0, z), p(x, 0, z), p(X + o, h, Z), p(-X + o, h, Z)], {
      ...side,
      origin: [offset, 0],
    });
    quad([p(x, 0, z), p(x, 0, -z), p(X + o, h, -Z), p(X + o, h, Z)], {
      ...side,
      origin: [offset + w, 0],
    });
    quad([p(x, 0, -z), p(-x, 0, -z), p(-X + o, h, -Z), p(X + o, h, -Z)], {
      ...side,
      origin: [offset + w + l, 0],
    });
    quad([p(-x, 0, -z), p(-x, 0, z), p(-X + o, h, Z), p(-X + o, h, -Z)], {
      ...side,
      origin: [offset - l, 0],
    });
    quad([p(-X + o, h, Z), p(X + o, h, Z), p(X + o, h, -Z), p(-X + o, h, -Z)], {
      ...side,
      origin: [at[0] - x, -at[2] * LEVEL],
      level: LEVEL,
    });
  };

  /** Turns a profile of radii and heights, from the bottom up, round a vertical axis at `at`. */
  const lathe = (at: V3, profile: readonly V2[], segments = 14, squash = 1) => {
    const widest = Math.max(...profile.map(([radius]) => radius));
    let travelled = 0;
    for (let i = 0; i + 1 < profile.length; i++) {
      const [r0, y0] = profile[i]!;
      const [r1, y1] = profile[i + 1]!;
      const length = Math.hypot(r1 - r0, y1 - y0);
      const normalAt = (k: number): V2 => {
        const [ra, ya] = profile[Math.max(0, k - 1)]!;
        const [rb, yb] = profile[Math.min(profile.length - 1, k + 1)]!;
        return [yb - ya, -(rb - ra)];
      };
      const [n0, n1] = [normalAt(i), normalAt(i + 1)];
      const ring = (k: number, r: number, y: number, n: V2, v: number) => {
        // The seam faces away from the camera
        const angle = (k / segments) * Math.PI * 2 - Math.PI / 2;
        const c = Math.cos(angle);
        const s = Math.sin(angle);
        const normal = unit([n[0] * c, n[1], n[0] * s]);
        corner([at[0] + r * c, at[1] + y, at[2] + r * s * squash], normal, [-angle * widest, v]);
      };
      for (let k = 0; k < segments; k++) {
        const low = (q: number) => ring(q, r0, y0, n0, travelled);
        const high = (q: number) => ring(q, r1, y1, n1, travelled + length);
        low(k + 1);
        low(k);
        high(k);
        low(k + 1);
        high(k);
        high(k + 1);
      }
      travelled += length;
    }
  };

  /** A ball squashed to `height` of its width, standing on `at`. */
  const blob = (at: V3, radius: number, height = 1, segments = 14) => {
    const rings = Math.max(6, segments >> 1);
    const profile = Array.from({ length: rings + 1 }, (_, i): V2 => {
      const angle = (i / rings) * Math.PI;
      return [Math.sin(angle) * radius, (1 - Math.cos(angle)) * radius * height];
    });
    lathe(at, profile, segments);
  };

  return {
    pen,
    corner,
    quad,
    triangle,
    box,
    placed,
    lathe,
    blob,
    /** Sets the pen for what comes next. */
    use(next: Partial<Pen>) {
      Object.assign(pen, next);
    },
    get count() {
      return count;
    },
    /** Every corner so far, as `Corner` lays them out. */
    data: () => floats.slice(0, count * FLOATS).buffer,
  };
}

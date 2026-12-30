import { d, std } from 'typegpu';
import { ink } from './light.ts';

/** A corner of a toy: painted, without a texture. */
export const Paint = d.struct({ position: d.vec3f, normal: d.vec3f, color: d.vec3f });
export type Corners = d.Infer<typeof Paint>[];

const vec = (x: number, y: number, z: number) => d.vec3f(x, y, z);

/** Two triangles over four corners, counterclockwise from outside. */
function quad(into: Corners, corners: readonly d.v3f[], normals: readonly d.v3f[], color: d.v3f) {
  for (const k of [0, 1, 2, 0, 2, 3]) {
    into.push({ position: corners[k]!, normal: normals[k] ?? normals[0]!, color });
  }
}

/** Turns a profile of radius and height, listed upwards, about the y axis. */
function lathe(
  into: Corners,
  profile: readonly (readonly [number, number])[],
  color: d.v3f,
  sides = 14,
) {
  for (let i = 0; i + 1 < profile.length; i++) {
    const [r0, y0] = profile[i]!;
    const [r1, y1] = profile[i + 1]!;
    const slope = std.normalize(d.vec2f(y1 - y0, r0 - r1));
    const at = (k: number, r: number, y: number) => {
      const turn = (k / sides) * Math.PI * 2;
      return vec(Math.cos(turn) * r, y, Math.sin(turn) * r);
    };
    const out = (k: number) => at(k, slope.x, slope.y);
    for (let k = 0; k < sides; k++) {
      quad(
        into,
        [at(k, r0, y0), at(k, r1, y1), at(k + 1, r1, y1), at(k + 1, r0, y0)],
        [out(k), out(k), out(k + 1), out(k + 1)],
        color,
      );
    }
  }
}

/** `sum` and the normal of a triangle, as long as twice its area. */
const fanned = (sum: d.v3f, a: d.v3f, b: d.v3f, c: d.v3f) => {
  'use gpu';
  return sum + std.cross(b - a, c - a);
};

/** A flat face through its corners. */
function face(into: Corners, corners: readonly d.v3f[], color: d.v3f) {
  // Summed over the fan, since corners may coincide
  let sum = d.vec3f();
  for (let k = 1; k + 1 < corners.length; k++) {
    sum = fanned(sum, corners[0]!, corners[k]!, corners[k + 1]!);
  }
  const normal = std.normalize(sum);
  for (let k = 1; k + 1 < corners.length; k++) {
    for (const position of [corners[0]!, corners[k]!, corners[k + 1]!]) {
      into.push({ position, normal, color });
    }
  }
}

function box(into: Corners, low: d.v3f, high: d.v3f, color: d.v3f) {
  const p = (x: number, y: number, z: number) =>
    vec(x ? high.x : low.x, y ? high.y : low.y, z ? high.z : low.z);
  face(into, [p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)], color);
  face(into, [p(1, 0, 0), p(0, 0, 0), p(0, 1, 0), p(1, 1, 0)], color);
  face(into, [p(1, 0, 1), p(1, 0, 0), p(1, 1, 0), p(1, 1, 1)], color);
  face(into, [p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)], color);
  face(into, [p(0, 1, 1), p(1, 1, 1), p(1, 1, 0), p(0, 1, 0)], color);
}

/** A pine 1 tall. */
export function pine(): Corners {
  const into: Corners = [];
  lathe(
    into,
    [
      [0.07, -0.2],
      [0.07, 0.25],
    ],
    ink('#7a4424'),
    8,
  );
  const greens = ['#1f7a4a', '#259053', '#30a75f'].map(ink);
  for (const [k, color] of greens.entries()) {
    const y = 0.16 + k * 0.24;
    const r = 0.34 - k * 0.075;
    lathe(
      into,
      [
        [0, y],
        [r * 0.94, y],
        [r, y + 0.03],
        [0, y + 0.38],
      ],
      color,
      12,
    );
  }
  return into;
}

/** A house 1 wide, its door towards the viewer. */
export function house(): Corners {
  const into: Corners = [];
  const wall = ink('#fff6e6');
  const roof = ink('#e63b2e');
  const w = 0.42;
  const l = 0.34;
  const h = 0.5;
  const peak = 0.92;
  box(into, vec(-w, -0.3, -l), vec(w, h, l), wall);
  face(into, [vec(-w, h, l), vec(w, h, l), vec(0, peak, l)], wall);
  face(into, [vec(w, h, -l), vec(-w, h, -l), vec(0, peak, -l)], wall);
  const eave = 0.12;
  const thick = 0.08;
  for (const s of [-1, 1]) {
    const x = s * (w + eave);
    const y = h - (eave * (peak - h)) / w;
    const z = l + eave;
    const top = [
      vec(0, peak + thick, z),
      vec(x, y + thick, z),
      vec(x, y + thick, -z),
      vec(0, peak + thick, -z),
    ];
    const front = [vec(0, peak, z), vec(x, y, z), vec(x, y + thick, z), vec(0, peak + thick, z)];
    const rim = [vec(x, y, z), vec(x, y, -z), vec(x, y + thick, -z), vec(x, y + thick, z)];
    for (const side of [top, front, rim]) face(into, s > 0 ? side : side.toReversed(), roof);
  }
  box(into, vec(-0.11, 0, l), vec(0.11, 0.32, l + 0.03), ink('#2f6fd6'));
  box(into, vec(0.17, 0.7, -0.2), vec(0.31, 1.1, -0.06), ink('#fff1d8'));
  return into;
}

/** Half a boat's width, `t` of the way from its stern to its bow. */
const beam = (t: number) =>
  0.2 * Math.sqrt(Math.max(1 - Math.max(t * 1.6 - 0.6, 0) ** 2, 0)) * (t < 0.12 ? 0.8 : 1);

/** A sailing boat 1 long, its bow towards +z and its waterline at 0. */
export function boat(): Corners {
  const into: Corners = [];
  const hull = ink('#fff6e6');
  const deck = ink('#ffe2b0');
  const ribs = 9;
  const at = (i: number, side: number, up: number) => {
    const t = i / ribs;
    const sheer = 0.16 + 0.1 * (t - 0.35) ** 2 * 2;
    const wide = beam(t) * (up ? 1 : 0.62);
    return vec(side * wide, up ? sheer : -0.12, t - 0.5);
  };
  for (let i = 0; i < ribs; i++) {
    face(into, [at(i, 1, 0), at(i + 1, 1, 0), at(i + 1, 1, 1), at(i, 1, 1)].toReversed(), hull);
    face(into, [at(i, -1, 0), at(i, -1, 1), at(i + 1, -1, 1), at(i + 1, -1, 0)].toReversed(), hull);
    face(into, [at(i, -1, 1), at(i, 1, 1), at(i + 1, 1, 1), at(i + 1, -1, 1)].toReversed(), deck);
  }
  face(into, [at(0, -1, 0), at(0, 1, 0), at(0, 1, 1), at(0, -1, 1)].toReversed(), hull);
  lathe(
    into,
    [
      [0.022, 0.1],
      [0.018, 1.12],
    ],
    ink('#8a5a34'),
    6,
  );
  // The sail bellies out to one side, seen from both
  const sail = ink('#ee2f2a');
  const stripe = ink('#fff6e6');
  const cloth = (t: number, u: number) =>
    vec(0.1 * Math.sin(u * Math.PI) * (1 - t) + 0.02, 0.26 + t * 0.84, -0.02 - u * 0.5 * (1 - t));
  for (let i = 0; i < 5; i++) {
    for (let j = 0; j < 4; j++) {
      const patch = [
        cloth(i / 5, j / 4),
        cloth(i / 5, (j + 1) / 4),
        cloth((i + 1) / 5, (j + 1) / 4),
        cloth((i + 1) / 5, j / 4),
      ];
      const color = i === 1 ? stripe : sail;
      face(into, i === 4 ? patch.slice(0, 3) : patch, color);
      face(into, (i === 4 ? patch.slice(0, 3) : patch).toReversed(), color);
    }
  }
  const jib = [vec(0, 0.95, 0.03), vec(0, 0.24, 0.03), vec(0, 0.24, 0.42)];
  face(into, jib, ink('#ffc928'));
  face(into, jib.toReversed(), ink('#ffc928'));
  return into;
}

/** A falling drop, 1 tall, its point up. */
export function drop(): Corners {
  const into: Corners = [];
  const profile = Array.from({ length: 9 }, (_, i) => {
    const t = i / 8;
    return [0.24 * Math.sin(Math.PI * t ** 0.62) * (1 - t * 0.35), t - 0.4] as const;
  });
  lathe(into, profile, ink('#2aa5f5'), 8);
  return into;
}

/**
 * A cloud 2 wide: round puffs melted into one skin, standing on a flat belly. Its skin has `rings`
 * from top to bottom of `sides` each.
 */
export function cloud(rings: number, sides: number): Corners {
  const puffs = [
    [0.02, 0.3, 0, 0.44],
    [-0.62, 0.0, 0.05, 0.3],
    [0.64, 0.0, 0.02, 0.32],
    [-0.34, 0.2, -0.05, 0.36],
    [0.38, 0.2, 0.0, 0.36],
    [-0.3, 0.02, 0.3, 0.3],
    [0.06, 0.04, 0.36, 0.33],
    [0.42, 0.0, 0.28, 0.28],
    [0.1, 0.0, -0.34, 0.34],
  ] as const;
  const melt = 0.028;
  const distance = (px: number, py: number, pz: number) => {
    let sum = 0;
    for (const [x, y, z, r] of puffs) {
      sum += Math.exp(-(Math.sqrt((px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2) - r) / melt);
    }
    const round = -melt * Math.log(sum);
    const belly = -py - 0.2;
    // A soft edge between the puffs and the belly
    const k = 0.12;
    const h = Math.max(k - Math.abs(round - belly), 0) / k;
    return Math.max(round, belly) + (h * h * k) / 4;
  };
  const spot = (i: number, j: number) => {
    const up = (i / rings) * Math.PI;
    const turn = (j / sides) * Math.PI * 2;
    const [wx, wy, wz] = [
      Math.sin(up) * Math.cos(turn),
      Math.cos(up),
      Math.sin(up) * Math.sin(turn),
    ];
    // Marches in from outside until it touches
    let far = 1.4;
    for (let n = 0; n < 60; n++) {
      const left = distance(wx * far, wy * far, wz * far);
      if (left < 1e-4) break;
      far -= left * 0.7;
    }
    const p = vec(wx * far, wy * far, wz * far);
    const e = 0.01;
    const slope = (x: number, y: number, z: number) =>
      distance(p.x + x, p.y + y, p.z + z) - distance(p.x - x, p.y - y, p.z - z);
    const normal = std.normalize(vec(slope(e, 0, 0), slope(0, e, 0), slope(0, 0, e)));
    return { position: p, normal, color: vec(1, 1, 1) };
  };
  const spots = Array.from({ length: rings + 1 }, (_row, i) =>
    Array.from({ length: sides }, (_side, j) => spot(i, j)),
  );
  const into: Corners = [];
  for (let i = 0; i < rings; i++) {
    for (let j = 0; j < sides; j++) {
      const [a, b, c, e] = [
        spots[i]![j]!,
        spots[i + 1]![j]!,
        spots[i + 1]![(j + 1) % sides]!,
        spots[i]![(j + 1) % sides]!,
      ];
      into.push(a, c, b, a, e, c);
    }
  }
  return into;
}

/** The slider's parts: a bar 2 long before it is stretched, and a round button. */
export function button(): Corners {
  const into: Corners = [];
  const cream = ink('#fffaf0');
  const profile = [
    [1, 0],
    [1, 0.5],
  ] as [number, number][];
  for (let i = 1; i <= 6; i++) {
    const turn = (i / 6) * (Math.PI / 2);
    profile.push([0.75 + 0.25 * Math.cos(turn), 0.5 + 0.22 * Math.sin(turn)]);
  }
  profile.push([0, 0.72]);
  lathe(into, profile, cream, 40);
  return into;
}

/** A small sun: a disc with rounded rays, 2 across. */
export function sunSign(): Corners {
  const into: Corners = [];
  const gold = ink('#ffc21a');
  lathe(
    into,
    [
      [0.56, 0],
      [0.56, 0.2],
      [0.48, 0.3],
      [0, 0.3],
    ],
    gold,
    28,
  );
  for (let k = 0; k < 8; k++) {
    const turn = (k / 8) * Math.PI * 2;
    const ray: Corners = [];
    box(ray, vec(0.7, 0, -0.1), vec(1, 0.22, 0.1), gold);
    const [c, s] = [Math.cos(turn), Math.sin(turn)];
    const spin = (v: d.v3f) => vec(v.x * c - v.z * s, v.y, v.x * s + v.z * c);
    for (const corner of ray) {
      into.push({ ...corner, position: spin(corner.position), normal: spin(corner.normal) });
    }
  }
  return into;
}

/** A pointer 1 tall, its tip at the origin, lying flat. */
export function pointer(): Corners {
  const into: Corners = [];
  const outline = [
    [0, 0],
    [0, 0.95],
    [0.21, 0.76],
    [0.35, 1.08],
    [0.51, 1.01],
    [0.37, 0.7],
    [0.66, 0.68],
  ] as const;
  const [cx, cz] = [0.24, 0.62];
  for (const [grown, y, color] of [
    [1.2, 0, ink('#6b1236')],
    [1, 0.03, vec(1, 1, 1)],
  ] as const) {
    const ring = outline.map(([x, z]) =>
      vec(cx + (x - cx) * grown, y, cz + (z - cz) * (grown * 0.96 + 0.04)),
    );
    for (const [k, a] of ring.entries()) {
      face(into, [vec(cx, y, cz), a, ring[(k + 1) % ring.length]!], color);
    }
  }
  return into;
}

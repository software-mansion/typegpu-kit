// The flat: every pixel folded back into one right-angled hexagon by reflections, after Coxeter's
// kaleidoscopes and Escher's Circle Limit prints, then floors, dust, walls and doors drawn there

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { NORMALS, SIDES, WEIGHT } from './plane.ts';

/** Rooms the table of clean ones tells apart, a power of two. */
export const TABLE = 262_144;
/** Mirrors a pixel may cross. The rim's last visible rooms are about nine away. */
const FOLDS = 14;
/** Half the thickness of a wall and half the width of a door. */
const THICK = 0.036;
const DOOR = 0.31;
/** How far shadows reach across the floor. */
const DROP = 0.085;

/** The view: from the disk to the room in the middle, and that room's name. */
export const View = d.struct({
  x: d.vec3f,
  y: d.vec3f,
  t: d.vec3f,
  low: d.vec3u,
  high: d.vec3u,
});

/** A point folded into the first room, the light's direction folded with it, and the room's hash. */
const Folded = d.struct({ p: d.vec3f, light: d.vec3f, room: d.u32 });

const normals = tgpu.const(
  d.arrayOf(d.vec3f, SIDES),
  NORMALS.map(([x, y, t]) => d.vec3f(x, y, t)),
);

/** The hyperbolic dot product. */
export const dot = (a: d.v3f, b: d.v3f) => {
  'use gpu';
  return a.x * b.x + a.y * b.y - a.z * b.z;
};

/** Coverage of a pixel `size` wide by a shape at signed distance `distance`. */
export const cover = (distance: number, size: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / size);
};

/** The hyperboloid's point at `z` in the disk. */
export const lift = (z: d.v2f) => {
  'use gpu';
  const s = 1 - std.dot(z, z);
  return d.vec3f(z * 2, 2 - s) / s;
};

/** The unit tangent that points along `direction` of the disk at `z`. */
export const tangent = (z: d.v2f, direction: d.v2f) => {
  'use gpu';
  const k = (2 * std.dot(z, direction)) / (1 - std.dot(z, z));
  return d.vec3f(direction + z * k, k);
};

/** The twin of `hash` in `plane.ts`: both must name a room alike, so it can't be a noise. */
const hashOf = (name: d.Infer<typeof Name>) => {
  'use gpu';
  let h = d.u32(0);
  for (let i = 0; i < SIDES; i++) {
    h = (h ^ name[i]!) * d.u32(0x9e3779b1);
    h = h ^ (h >>> 15);
  }
  return h;
};
const Name = d.arrayOf(d.u32, SIDES);

/**
 * Folds a point of the view into the first room. Each mirror it crosses also steps the room's name,
 * so every pixel knows which room it is in, exactly.
 */
export const fold = (view: d.Infer<typeof View>, point: d.v3f, light: d.v3f) => {
  'use gpu';
  let p = d.vec3f(dot(view.x, point), dot(view.y, point), -dot(view.t, point));
  let l = d.vec3f(dot(view.x, light), dot(view.y, light), -dot(view.t, light));
  const name = Name([view.low.x, view.low.y, view.low.z, view.high.x, view.high.y, view.high.z]);
  for (let k = 0; k < FOLDS; k++) {
    let worst = d.i32(-1);
    let past = d.f32(1e-5);
    for (let i = 0; i < SIDES; i++) {
      const over = dot(p, normals.$[i]!);
      if (over > past) {
        past = over;
        worst = i;
      }
    }
    if (worst < 0) break;
    const n = normals.$[worst]!;
    p -= n * (2 * past);
    l -= n * (2 * dot(l, n));
    const far =
      name[(worst + 2) % SIDES]! + name[(worst + 3) % SIDES]! + name[(worst + 4) % SIDES]!;
    name[worst] = far * WEIGHT - name[worst]!;
  }
  return Folded({ p, light: l, room: hashOf(name) });
};

/** Signed distance to the nearest wall, open where the doors are. */
const wall = (p: d.v3f) => {
  'use gpu';
  let nearest = d.f32(1e3);
  for (let i = 0; i < SIDES; i++) {
    const n = normals.$[i]!;
    const across = std.abs(dot(p, n));
    const along = std.abs(p.y * n.x - p.x * n.y) * Math.SQRT1_2;
    const past = d.vec2f(std.max(across - THICK * 0.4, 0), std.max(DOOR - along, 0));
    nearest = std.min(nearest, std.length(past) - THICK * 0.6);
  }
  return nearest;
};

const box = (p: d.v2f, half: d.v2f, round: number) => {
  'use gpu';
  const q = std.abs(p) - half + round;
  return std.length(std.max(q, d.vec2f(0))) + std.min(std.max(q.x, q.y), 0) - round;
};

/** Each kind of room's floor, in display colours. The names are in `hud.ts`, in this order. */
const FLOORS = tgpu.const(d.arrayOf(d.vec3f, 7), [
  d.vec3f(1.0, 0.66, 0.6), // bedroom, coral
  d.vec3f(0.42, 0.83, 0.86), // bathroom, aqua
  d.vec3f(1.0, 0.81, 0.36), // kitchen, butter
  d.vec3f(0.7, 0.62, 1.0), // living room, lilac
  d.vec3f(0.55, 0.84, 0.5), // garden room, leaf
  d.vec3f(1.0, 0.6, 0.79), // hall, pink
  d.vec3f(0.5, 0.71, 1.0), // study, sky
]);
const DUST = d.vec3f(0.835, 0.805, 0.775);
const CRUMB = d.vec3f(0.62, 0.56, 0.52);
const SHADE = d.vec3f(0.25, 0.2, 0.38);
const PAPER = d.vec3f(1, 0.99, 0.97);
const WOOD = d.vec3f(0.8, 0.55, 0.36);
const LEAF = d.vec3f(0.2, 0.55, 0.36);

/** Signed distance to the outline of the furniture in the middle of a room of `kind`. */
const outline = (u: d.v2f, kind: number) => {
  'use gpu';
  switch (kind) {
    case 0:
      return box(u, d.vec2f(0.2, 0.25), 0.04);
    case 1:
      return box(u, d.vec2f(0.17, 0.26), 0.15);
    case 3:
      return box(u, d.vec2f(0.27, 0.15), 0.06);
    case 4: {
      const petal = 0.055 * std.cos(std.atan2(u.y, u.x) * 7);
      return (std.length(u) - 0.2 - petal) * 0.7;
    }
    case 6:
      return box(u, d.vec2f(0.27, 0.15), 0.03);
    default:
      return std.length(u) - 0.24;
  }
};

/** The furniture's own colours, inside its outline. */
const furniture = (u: d.v2f, kind: number, tint: d.v3f, size: number) => {
  'use gpu';
  let color = d.vec3f(PAPER);
  switch (kind) {
    case 0: {
      // A bed: blanket, folded sheet and two pillows
      color = std.mix(color, tint * 0.72, cover(u.y - 0.07, size));
      color = std.mix(color, tint * 0.86, cover(std.abs(u.y - 0.05) - 0.022, size));
      const pillow = box(d.vec2f(std.abs(u.x) - 0.09, u.y - 0.165), d.vec2f(0.07, 0.045), 0.03);
      color = std.mix(color, d.vec3f(0.86, 0.88, 0.95), cover(pillow, size));
      break;
    }
    case 1: {
      // A bath with water and a duck
      const water = box(u, d.vec2f(0.12, 0.21), 0.11);
      color = std.mix(color, d.vec3f(0.36, 0.72, 0.95), cover(water, size));
      color = std.mix(
        color,
        d.vec3f(1, 0.8, 0.15),
        cover(std.length(u - d.vec2f(0.03, 0.05)) - 0.042, size),
      );
      color = std.mix(
        color,
        d.vec3f(1, 0.5, 0.1),
        cover(std.length(u - d.vec2f(0.03, 0.095)) - 0.016, size),
      );
      break;
    }
    case 2: {
      // A pizza on a round table
      color = d.vec3f(WOOD);
      const r = std.length(u);
      color = std.mix(color, PAPER, cover(r - 0.18, size));
      color = std.mix(color, d.vec3f(0.95, 0.65, 0.25), cover(r - 0.145, size));
      color = std.mix(color, d.vec3f(1, 0.85, 0.42), cover(r - 0.12, size));
      const spot = std.length(std.abs(std.abs(u) - d.vec2f(0.045, 0.045))) - 0.022;
      color = std.mix(color, d.vec3f(0.85, 0.25, 0.2), cover(spot, size));
      break;
    }
    case 3: {
      // A sofa: arms and back round two cushions
      color = tint * 0.62;
      const seat = box(d.vec2f(std.abs(u.x) - 0.1, u.y + 0.035), d.vec2f(0.093, 0.095), 0.03);
      color = std.mix(color, tint * 0.88, cover(seat, size));
      break;
    }
    case 4: {
      // A plant from above, its veins down the leaves
      const vein = std.abs(std.sin(std.atan2(u.y, u.x) * 3.5)) * std.length(u);
      color = std.mix(LEAF, LEAF * 1.45, cover(vein - 0.02, size));
      color = std.mix(color, LEAF * 0.7, cover(std.length(u) - 0.05, size));
      break;
    }
    case 5: {
      // A round rug
      const ring = std.abs(std.fract(std.length(u) * 12.5) - 0.5) / 12.5 - 0.02;
      color = std.mix(PAPER, tint * 0.75, cover(ring, size));
      break;
    }
    default: {
      // A desk with a screen and a chair pushed in
      color = d.vec3f(WOOD);
      color = std.mix(
        color,
        d.vec3f(0.17, 0.19, 0.3),
        cover(box(u - d.vec2f(0, 0.06), d.vec2f(0.13, 0.03), 0.01), size),
      );
      color = std.mix(
        color,
        PAPER,
        cover(box(u + d.vec2f(0, 0.05), d.vec2f(0.09, 0.025), 0.01), size),
      );
    }
  }
  return color;
};

/**
 * The colour of the flat at a folded point. `clean` runs from 0 to 1 as the room is polished,
 * `swept` is how much of the pixel the robot has passed over and `size` the pixel's own width,
 * all in lengths of the hyperbolic plane.
 */
export const floorAt = (at: d.Infer<typeof Folded>, clean: number, swept: number, size: number) => {
  'use gpu';
  const kind = at.room % 7;
  const tint = FLOORS.$[kind]!;
  // Coordinates that keep lengths near the middle of the room
  const u = (at.p.xy * 2) / (1 + at.p.z);
  const reach = std.length(u);
  const detail = 1 - std.smoothstep(0.03, 0.14, size);

  // A finished room turns clean from its middle outwards
  const front = clean * 1.35 - reach;
  const polished = std.max(swept, cover(-front, 0.05) * std.step(1e-4, clean));

  const cell = d.f32((at.room >>> 8) & 1023) * 1.7;
  const grains = perlin2d.sample(u * 24 + cell);
  const drifts = perlin2d.sample(u * 4 - cell);
  let dusty = std.mix(tint, DUST, 0.64) * (0.96 + 0.09 * drifts * detail);
  dusty = std.mix(dusty, CRUMB, std.smoothstep(0.32, 0.44, grains + drifts * 0.3) * 0.7 * detail);

  const boards = std.abs(std.fract(u.y * 7) - 0.5) / 7;
  let bright = tint * (1 - 0.09 * cover(0.066 - boards, size) * detail);
  bright += 0.2 * std.exp(-front * front * 90) * std.step(1e-4, clean) * (1 - clean);
  let color = std.mix(dusty, bright, polished);

  // Shadows fall away from the light: sample towards it
  const lit = at.p + at.light * DROP;
  const angle = d.f32((at.room >>> 4) & 7) * (Math.PI / 4);
  const turn = d.mat2x2f(std.cos(angle), std.sin(angle), -std.sin(angle), std.cos(angle));
  const shaded = std.max(
    std.smoothstep(0.045, -0.01, wall(lit)),
    std.smoothstep(0.035, -0.01, outline(turn * ((lit.xy * 2) / (1 + lit.z)), kind)),
  );
  color = std.mix(color, color * SHADE * 1.6, shaded * 0.55 * detail);

  const v = turn * u;
  const body = outline(v, kind);
  const thing = furniture(v, kind, tint, size) * (0.9 + 0.1 * polished);
  color = std.mix(color, thing, cover(body, size) * detail);

  const edge = wall(at.p);
  const top = std.mix(d.vec3f(0.84, 0.82, 0.88), PAPER, std.smoothstep(0, -0.02, edge));
  color = std.mix(color, top, cover(edge, size));

  // Rooms smaller than a few pixels settle into the flat's mean colour
  const mean = std.mix(DUST, tint, 0.36 + 0.5 * clean) * 0.97 + 0.02;
  return std.mix(color, mean, std.smoothstep(0.12, 0.5, size));
};

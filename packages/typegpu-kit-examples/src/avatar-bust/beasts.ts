// The four who are not quite human: a faun, a cat, a gorgon and a cyclops

import { d, std, tgpu } from 'typegpu';
import { carve, curls, egg, limb, lock, press, type Sculpt } from './clay.ts';
import { ear, modelFace, type Eye } from './face.ts';
import type { Member } from './member.ts';

const faunEye: Eye = { at: d.vec3f(0.275, 0.02, 0.42), radius: 0.195 };
const faunFace = modelFace({
  eye: faunEye,
  skull: 0.66,
  jaw: 0.34,
  chin: { low: -0.84, out: 0.52, size: 0.11 },
  bones: 1.25,
  cheeks: 0.85,
  brow: 1.15,
  droop: -0.09,
  nose: { bridge: 0.085, tip: 0.125, out: 0.86, low: -0.24 },
  mouth: { wide: 0.25, y: -0.47, full: 0.95, sour: -2.4 },
});

const faunHead: Sculpt = (p) => {
  'use gpu';
  let s = faunFace(p);
  // Curls, and a beard of three locks to a point
  const middle = d.vec3f(0, 0.2, -0.16);
  const cap = egg(p, middle, d.vec3f(0.75, 0.8, 0.86));
  const line = p.y - 0.5 + 0.62 * std.smoothstep(0.7, -0.1, p.z);
  s = press(s, (std.max(cap, -line * 0.8) - 0.1 * curls(p - middle, 0.33)) * 0.75, 0.02);
  const goatee = limb(p, d.vec3f(0, -0.84, 0.56), d.vec3f(0, -1.2, 0.68), 0.15, 0.02);
  s = press(s, (goatee - 0.03 * lock(p.x * 7 + 0.5 + 0.2 * std.sin(p.y * 12))) * 0.8, 0.03);
  // Horns: up, out and back, ringed
  const root = d.vec3f(0.3, 0.72, 0.36);
  const bend = d.vec3f(0.56, 0.98, 0.38);
  const elbow = d.vec3f(0.74, 1.14, 0.22);
  const point = d.vec3f(0.7, 1.39, 0.12);
  const rings = 0.016 * lock(std.length(p - d.vec3f(0.1, 0.5, 0.3)) * 11);
  let horn = press(limb(p, root, bend, 0.15, 0.115), limb(p, bend, elbow, 0.115, 0.08), 0.03);
  horn = press(horn, limb(p, elbow, point, 0.08, 0.014), 0.03);
  s = press(s, (horn - rings) * 0.85, 0.025);
  // Ears like leaves, out to the sides
  const l = p - d.vec3f(0.82, 0.06, -0.08);
  const leaf = d.vec3f(l.x * 0.93 + l.y * 0.36, l.y * 0.93 - l.x * 0.36, l.z);
  let e = egg(leaf, d.vec3f(0.04, 0, 0), d.vec3f(0.3, 0.125, 0.08));
  e = carve(e, egg(leaf, d.vec3f(0.03, 0, 0.09), d.vec3f(0.22, 0.07, 0.08)), 0.02);
  s = press(s, e, 0.04);
  return s;
};

/** Laughs at everything, mostly you. */
export const faun: Member = {
  name: 'Fennel',
  presence: 'online, sadly for you',
  greeting: 'hee hee',
  lids: 0.56,
  lower: 0.5,
  pupilSize: 0.52,
  weight: 0.2,
  rest: -0.2,
  first: 2,
  sculpt: faunHead,
  body: 'fur',
  eye: faunEye,
  mouth: [0, -0.45, 0.7, 0.25],
  pupil: 'bar',
};

const catEye: Eye = { at: d.vec3f(0.32, 0.04, 0.37), radius: 0.24 };
const catHead: Sculpt = (p) => {
  'use gpu';
  let s = egg(p, d.vec3f(0, 0.1, -0.12), d.vec3f(0.78, 0.64, 0.74));
  s = press(s, egg(p, d.vec3f(0.36, -0.26, 0.12), d.vec3f(0.42, 0.34, 0.46)), 0.16);
  // Ruffs of fur off the cheeks
  const ruff = limb(p, d.vec3f(0.5, -0.24, 0.1), d.vec3f(0.92, -0.5, -0.12), 0.24, 0.04);
  s = press(s, (ruff - 0.03 * lock(p.y * 7 + p.x * 3)) * 0.8, 0.06);
  // Sockets, a flat brow and the bridge down to the nose
  s = carve(s, egg(p, catEye.at + d.vec3f(0, 0, 0.2), d.vec3f(0.27, 0.22, 0.2)), 0.08);
  s = press(s, limb(p, d.vec3f(0.12, 0.2, 0.6), d.vec3f(0.56, 0.36, 0.34), 0.06, 0.05), 0.07);
  s = press(s, limb(p, d.vec3f(0, 0.3, 0.55), d.vec3f(0, -0.16, 0.74), 0.1, 0.085), 0.08);
  // Muzzle: two pads with whisker roots, a chin and a small wide nose
  const pad = egg(p, d.vec3f(0.135, -0.33, 0.62), d.vec3f(0.2, 0.15, 0.2));
  const roots = d.vec2f(p.x * 11, p.y * 11 + 0.3);
  const root = std.length(roots - std.round(roots));
  s = press(s, pad + 0.012 * std.smoothstep(0.28, 0.1, root) * std.step(0.12, p.x), 0.035);
  s = press(s, egg(p, d.vec3f(0, -0.52, 0.55), d.vec3f(0.14, 0.11, 0.14)), 0.05);
  s = press(s, egg(p, d.vec3f(0.035, -0.2, 0.8), d.vec3f(0.095, 0.06, 0.07)), 0.02);
  s = carve(s, limb(p, d.vec3f(0, -0.25, 0.86), d.vec3f(0, -0.42, 0.83), 0.014, 0.014), 0.03);
  // Ears: tall and cupped, a little outward
  const fan = p - d.vec3f(0.47, 0.5, -0.08);
  const height = std.saturate((fan.y + 0.1) / 0.78);
  const lean = d.vec3f(fan.x - fan.y * 0.2 + fan.z * 0.3, fan.y, fan.z + fan.y * 0.12);
  const wide = 0.33 * (1 - height) + 0.015;
  const cone = std.max(
    egg(d.vec3f(lean.x, 0, lean.z), d.vec3f(), d.vec3f(wide, 1, 0.05 + wide * 0.4)),
    std.abs(fan.y - 0.24) - 0.46,
  );
  const hollow = egg(lean, d.vec3f(0, 0.1, 0.15), d.vec3f(0.18, 0.36, 0.13));
  s = press(s, carve(cone * 0.8, hollow, 0.03), 0.06);
  // Tabby stripes that sweep back from the eyes over the cheeks
  const sweep = std.sin((p.y + 0.55 * p.z) * 17);
  s -=
    0.022 *
    std.smoothstep(0.1, 0.8, sweep) *
    std.smoothstep(0.52, 0.64, p.x) *
    std.smoothstep(0.3, 0.1, p.z) *
    std.smoothstep(0.52, 0.4, p.y);
  // Fur combed back over the brow
  const stripes = std.abs(p.x) * 9 + 0.2 * std.sin(p.y * 10);
  s +=
    0.02 *
    std.smoothstep(0.35, 0.05, std.abs(std.fract(stripes) - 0.5)) *
    std.smoothstep(0.42, 0.55, p.y) *
    std.smoothstep(0.4, 0.28, p.x);
  return s;
};

/** Watches because it was going to anyway. */
export const cat: Member = {
  name: 'Felix',
  presence: 'ignoring 214 messages',
  greeting: 'no.',
  lids: 0.4,
  lower: 0.46,
  pupilSize: 0.42,
  weight: 0.1,
  rest: 0.17,
  first: 2,
  sculpt: catHead,
  body: 'fur',
  eye: catEye,
  mouth: [0, -0.4, 0.74, 0.2],
  pupil: 'slit',
};

const gorgonEye: Eye = { at: d.vec3f(0.285, 0.02, 0.42), radius: 0.21 };
const gorgonFace = modelFace({
  eye: gorgonEye,
  skull: 0.68,
  jaw: 0.4,
  chin: { low: -0.84, out: 0.5, size: 0.13 },
  bones: 1.25,
  cheeks: 0.8,
  brow: 1.15,
  droop: -0.1,
  nose: { bridge: 0.06, tip: 0.1, out: 0.86, low: -0.26 },
  mouth: { wide: 0.21, y: -0.52, full: 1.2, sour: 1 },
});

/** Each snake as four joints, from the scalp to its head. */
const SNAKES: readonly (readonly [number, number, number])[][] = [
  [
    [0.12, 0.84, 0.24],
    [0.36, 1.02, 0.42],
    [0.1, 1.2, 0.3],
    [0.32, 1.31, 0.36],
  ],
  [
    [0.5, 0.62, 0.16],
    [0.6, 0.96, 0.3],
    [0.86, 0.8, 0.14],
    [0.98, 1.04, 0.2],
  ],
  [
    [0.64, 0.18, 0],
    [0.9, 0.38, 0.16],
    [0.86, 0.06, 0.1],
    [1.06, 0.16, 0.24],
  ],
  [
    [0.6, -0.26, -0.06],
    [0.88, -0.36, 0.1],
    [0.68, -0.62, 0.06],
    [0.94, -0.72, 0.2],
  ],
];

const gorgonHead: Sculpt = (p) => {
  'use gpu';
  let s = gorgonFace(p);
  // A scalp of scales, and the snakes that grow from it
  const middle = d.vec3f(0, 0.22, -0.16);
  const cap = egg(p, middle, d.vec3f(0.75, 0.78, 0.86));
  const line = p.y - 0.5 + 0.7 * std.smoothstep(0.66, -0.1, p.z);
  s = press(s, (std.max(cap, -line * 0.8) - 0.05 * curls(p - middle, 0.2)) * 0.8, 0.02);
  let nest = d.f32(9);
  for (const snake of tgpu.unroll(SNAKES)) {
    const a = d.vec3f(snake[0]![0], snake[0]![1], snake[0]![2]);
    const b = d.vec3f(snake[1]![0], snake[1]![1], snake[1]![2]);
    const c = d.vec3f(snake[2]![0], snake[2]![1], snake[2]![2]);
    const e = d.vec3f(snake[3]![0], snake[3]![1], snake[3]![2]);
    let body = press(limb(p, a, b, 0.105, 0.085), limb(p, b, c, 0.085, 0.065), 0.04);
    body = press(body, limb(p, c, e, 0.065, 0.045), 0.04);
    // A wedge of a head that points on from the neck, and an eye drilled on each side
    const on = std.normalize(e - c + d.vec3f(0, 0, 0.14));
    const wedge = limb(p, e, e + on * 0.13, 0.095, 0.04);
    const side = std.normalize(std.cross(on, d.vec3f(0, 0.25, 1)));
    const from = p - e - on * 0.05;
    const o = d.vec3f(std.abs(std.dot(from, side)) - 0.06, std.dot(from, on), from.z - 0.06);
    nest = std.min(nest, carve(press(body, wedge, 0.02), std.length(o) - 0.032, 0.008));
  }
  s = press(s, nest, 0.02);
  // Two small fangs
  s = std.min(s, limb(p, d.vec3f(0.11, -0.5, 0.75), d.vec3f(0.115, -0.63, 0.76), 0.028, 0.006));
  return s;
};

/** Eye contact is discouraged. */
export const gorgon: Member = {
  name: 'Myrsa',
  presence: "camera off, you're welcome",
  greeting: 'look at me',
  lids: 0.46,
  lower: 0.46,
  pupilSize: 0.4,
  weight: 0.45,
  rest: -0.14,
  first: 1,
  sculpt: gorgonHead,
  body: 'mantle',
  eye: gorgonEye,
  mouth: [0, -0.52, 0.72, 0.2],
  pupil: 'slit',
};

const cyclopsEye: Eye = { at: d.vec3f(0, 0.12, 0.42), radius: 0.33 };
const cyclopsFace = modelFace({
  eye: cyclopsEye,
  skull: 0.7,
  jaw: 0.56,
  chin: { low: -0.84, out: 0.56, size: 0.2 },
  bones: 1.1,
  cheeks: 1.1,
  brow: 1.7,
  droop: 0.1,
  nose: { root: -0.34, bridge: 0.09, tip: 0.13, out: 0.87, low: -0.32 },
  mouth: { wide: 0.32, y: -0.58, full: 0.95, sour: 0.5 },
});

const cyclopsHead: Sculpt = (p) => {
  'use gpu';
  let s = cyclopsFace(p);
  s = press(s, ear(p, d.vec3f(0.74, 0, -0.1), 1.25), 0.05);
  // Tusks from the lower jaw, and a topknot
  s = press(s, limb(p, d.vec3f(0.2, -0.6, 0.71), d.vec3f(0.23, -0.4, 0.8), 0.05, 0.012), 0.015);
  s = press(s, limb(p, d.vec3f(0, 0.96, -0.2), d.vec3f(0, 1.06, -0.22), 0.13, 0.1), 0.04);
  const plume = egg(p, d.vec3f(0, 1.16, -0.26), d.vec3f(0.16, 0.13, 0.2));
  s = press(s, (plume - 0.03 * lock(p.x * 9 + p.y * 4)) * 0.8, 0.02);
  // Folds over the brow
  s +=
    0.016 *
    std.exp(-(((p.y - 0.62 - 0.12 * std.cos(p.x * 5)) / 0.03) ** 2)) *
    std.smoothstep(0.3, 0.5, p.z);
  return s;
};

/** Doing its best with one. */
export const cyclops: Member = {
  name: 'Monos',
  presence: 'seeing half of it',
  greeting: 'hm?',
  lids: 0.5,
  lower: 0.46,
  pupilSize: 0.42,
  weight: 1,
  rest: 0.12,
  creases: 0.7,
  first: 1,
  sculpt: cyclopsHead,
  body: 'mantle',
  eye: cyclopsEye,
  mouth: [0, -0.58, 0.7, 0.32],
  pupil: 'round',
};

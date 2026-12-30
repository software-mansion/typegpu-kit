// The four human members: a philosopher, a helmeted warrior, a cherub and a muse

import { d, std } from 'typegpu';
import { carve, curls, egg, limb, lock, press, type Sculpt } from './clay.ts';
import { ear, modelFace, type Eye } from './face.ts';
import type { Member } from './member.ts';

const sageEye: Eye = { at: d.vec3f(0.285, 0.02, 0.42), radius: 0.2 };
const sageFace = modelFace({
  eye: sageEye,
  skull: 0.7,
  jaw: 0.44,
  chin: { low: -0.86, out: 0.5, size: 0.15 },
  bones: 1,
  cheeks: 0.9,
  brow: 1.35,
  droop: 0.06,
  nose: { root: 0.12, bridge: 0.055, tip: 0.12, out: 0.93, low: -0.26 },
  mouth: { wide: 0.2, y: -0.5, full: 1, sour: 0.6 },
});

const sageHead: Sculpt = (p) => {
  'use gpu';
  let s = sageFace(p);
  s = press(s, ear(p, d.vec3f(0.7, -0.04, -0.12), 1), 0.04);
  // Beard: locks that wave down from the cheeks
  const around = std.atan2(p.x, p.z + 0.1);
  const wave = 0.16 * std.sin(p.y * 9 + p.x * 3);
  const locks = lock(around * 4.2 + wave + 0.5);
  let beard = egg(p, d.vec3f(0, -0.86, 0.3), d.vec3f(0.5, 0.5, 0.42));
  beard = press(
    beard,
    limb(p, d.vec3f(0.6, -0.1, 0.02), d.vec3f(0.44, -0.62, 0.22), 0.07, 0.2),
    0.12,
  );
  beard = carve(beard, egg(p, d.vec3f(0, -0.3, 0.9), d.vec3f(0.34, 0.3, 0.42)), 0.08);
  s = press(s, (beard - 0.05 * locks) * 0.8, 0.03);
  // Moustache
  const hang = limb(p, d.vec3f(0.03, -0.385, 0.83), d.vec3f(0.3, -0.56, 0.68), 0.05, 0.03);
  s = press(s, (hang - 0.014 * lock(p.x * 9 + p.y * 14)) * 0.85, 0.02);
  // Brows, and the hair left round the back
  const bushy = limb(p, d.vec3f(0.12, 0.25, 0.7), d.vec3f(0.5, 0.24, 0.5), 0.05, 0.035);
  s = press(s, (bushy - 0.03 * lock(p.x * 13 - p.y * 9)) * 0.85, 0.03);
  const fringe = egg(p, d.vec3f(0, 0.1, -0.25), d.vec3f(0.78, 0.42, 0.76));
  const wreath = std.max(fringe, 0.02 - p.x * 0.2 + p.z - 0.05);
  s = press(s, (wreath - 0.045 * lock(p.y * 6 + std.atan2(p.x, p.z) * 3)) * 0.8, 0.03);
  return s;
};

/** Bald on top and bearded below, with a brow to raise. */
export const sage: Member = {
  name: 'Doxos',
  presence: 'do not disturb',
  greeting: 'yes?',
  lids: 0.3,
  lower: 0.42,
  pupilSize: 0.48,
  weight: 0.9,
  rest: -0.06,
  creases: 1,
  aloof: true,
  first: 0,
  sculpt: sageHead,
  body: 'mantle',
  eye: sageEye,
  mouth: [0, -0.5, 0.7, 0.2],
  pupil: 'round',
};

const warriorEye: Eye = { at: d.vec3f(0.29, 0.02, 0.44), radius: 0.2 };
const warriorFace = modelFace({
  eye: warriorEye,
  skull: 0.66,
  jaw: 0.44,
  chin: { low: -0.84, out: 0.5, size: 0.17 },
  bones: 1,
  cheeks: 0.8,
  brow: 1,
  droop: 0,
  nose: { bridge: 0.07, tip: 0.09, out: 0.84, low: -0.26 },
  mouth: { wide: 0.19, y: -0.5, full: 0.9, sour: 1.2 },
});

const warriorHead: Sculpt = (p) => {
  'use gpu';
  const face = warriorFace(p);
  // A Corinthian helmet: a dome, a flared neck guard and long cheek plates
  let dome = egg(p, d.vec3f(0, 0.26, -0.12), d.vec3f(0.82, 0.8, 0.95));
  dome = press(dome, limb(p, d.vec3f(0.3, 0, 0.1), d.vec3f(0.33, -0.95, 0.42), 0.52, 0.3), 0.14);
  dome = press(
    dome,
    limb(p, d.vec3f(0.3, -0.2, -0.45), d.vec3f(0.42, -0.86, -0.62), 0.45, 0.42),
    0.12,
  );
  dome = std.max(dome, -(p.y + 0.82 + 0.28 * std.smoothstep(-0.1, 0.5, p.z)));
  // The eyes' almond holes and the slot between the cheek plates, with a raised rim
  const hole = p - d.vec3f(0.3, 0.02, 0.75);
  const almond = egg(
    d.vec3f(hole.x, hole.y - 0.18 * hole.x, hole.z),
    d.vec3f(),
    d.vec3f(0.29, 0.2, 0.6),
  );
  const flare = 0.05 + 0.11 * std.saturate(-p.y - 0.3);
  const slot = std.max(std.max(p.x - flare, p.y + 0.27), 0.25 - p.z);
  const gap = std.min(almond, slot);
  const rim = std.max(dome - 0.03, std.abs(gap - 0.03) - 0.035);
  let helm = carve(dome, gap, 0.025);
  helm = press(helm, rim, 0.02);
  // The nose guard, and a brow line pressed into the bronze
  helm = press(helm, limb(p, d.vec3f(0, 0.24, 0.84), d.vec3f(0, -0.3, 0.92), 0.055, 0.06), 0.03);
  const arch = d.vec3f(p.x - 0.32, (p.y - 0.12) * 1.1, 0);
  helm = helm - 0.022 * std.exp(-(((std.length(arch) - 0.32) / 0.035) ** 2)) * std.step(0.1, p.y);
  // A second line round the eyes and cheeks, and a volute at each temple
  const trace = std.exp(-(((gap - 0.17) / 0.022) ** 2));
  const v = d.vec2f(p.z + 0.12, p.y - 0.06);
  const r = std.length(v);
  const coil =
    std.smoothstep(0.3, 0.9, std.cos(std.atan2(v.y, v.x) - r * 17)) * std.smoothstep(0.31, 0.27, r);
  helm =
    helm -
    0.034 *
      std.max(trace * std.step(-0.9, p.y), coil) *
      std.smoothstep(0.35, 0.5, p.x + 0.4 * trace);
  // The crest: a comb of bristles from the brow over to the nape
  const up = d.vec2f(p.y - 0.2, p.z + 0.15);
  const from = std.length(up);
  const angle = std.atan2(up.y, up.x);
  const bristles = 0.018 * lock(angle * 9);
  // Highest over the crown, and tapered to the brow and the nape
  const high = std.smoothstep(-1.6, -0.35, angle) * std.smoothstep(1.05, 0.45, angle);
  const tall = 0.05 + 0.135 * high;
  const comb = std.max(
    std.abs(from - 0.83 - tall) - tall,
    p.x - 0.05 - 0.1 * (from - 0.83) - bristles,
  );
  const swept = std.max(comb, std.abs(angle + 0.32) - 1.32);
  const holder = std.max(
    std.abs(from - 0.84) - 0.06,
    std.max(p.x - 0.05, std.abs(angle + 0.45) - 1.4),
  );
  return std.min(std.min(face, helm), std.min(swept * 0.85, holder) - 0.02);
};

/** All helmet: only his glare gets out. */
export const warrior: Member = {
  name: 'Hoplon',
  presence: 'in a meeting',
  greeting: 'halt!',
  lids: 0.44,
  lower: 0.42,
  pupilSize: 0.46,
  weight: 0.75,
  rest: -0.3,
  first: 2,
  sculpt: warriorHead,
  body: 'armour',
  eye: warriorEye,
  mouth: [0, -0.5, 0.7, 0.2],
  pupil: 'round',
};

const cherubEye: Eye = { at: d.vec3f(0.3, -0.07, 0.42), radius: 0.215 };
const cherubFace = modelFace({
  eye: cherubEye,
  skull: 0.76,
  jaw: 0.36,
  chin: { low: -0.74, out: 0.5, size: 0.15 },
  bones: 1.1,
  cheeks: 1.18,
  brow: 0.75,
  droop: 0.05,
  nose: { bridge: 0.045, tip: 0.1, out: 0.88, low: -0.28 },
  mouth: { wide: 0.13, y: -0.53, full: 1, sour: 2 },
});

const cherubHead: Sculpt = (p) => {
  'use gpu';
  let s = cherubFace(p);
  s = press(s, ear(p, d.vec3f(0.76, -0.12, -0.1), 0.85), 0.04);
  s = press(s, egg(p, d.vec3f(0, -0.86, 0.2), d.vec3f(0.36, 0.14, 0.3)), 0.08);
  // A cap of snail curls down to the brow, thicker at the temples
  const middle = d.vec3f(0, 0.22, -0.16);
  const cap = egg(p, middle, d.vec3f(0.83, 0.82, 0.88));
  const line =
    p.y - 0.42 + 0.75 * std.smoothstep(0.75, -0.1, p.z) + 0.14 * std.smoothstep(0.2, 0.6, p.x);
  const hair = std.max(cap, -line * 0.8);
  s = press(s, (hair - 0.12 * curls(p - middle, 0.36)) * 0.75, 0.02);
  // One curl fallen over the forehead
  s = press(s, egg(p, d.vec3f(0, 0.42, 0.72), d.vec3f(0.12, 0.13, 0.1)), 0.02);
  return s;
};

/** Eternally six and bored of it. */
export const cherub: Member = {
  name: 'Pipino',
  presence: 'bored since 1504',
  greeting: 'what.',
  lids: 0.2,
  lower: 0.42,
  pupilSize: 0.5,
  weight: 0.35,
  rest: -0.18,
  first: 1,
  sculpt: cherubHead,
  body: 'mantle',
  eye: cherubEye,
  mouth: [0, -0.52, 0.72, 0.13],
  pupil: 'round',
};

const museEye: Eye = { at: d.vec3f(0.28, 0, 0.41), radius: 0.2 };
const museFace = modelFace({
  eye: museEye,
  skull: 0.67,
  jaw: 0.36,
  chin: { low: -0.84, out: 0.5, size: 0.125 },
  bones: 1.05,
  cheeks: 1,
  brow: 0.7,
  droop: 0.03,
  nose: { bridge: 0.055, tip: 0.075, out: 0.88, low: -0.27 },
  mouth: { wide: 0.155, y: -0.52, full: 1.35, sour: -1 },
});

const museHead: Sculpt = (p) => {
  'use gpu';
  let s = museFace(p);
  // Hair parted in the middle and swept back over the ears in waves, to a knot
  const cap = egg(p, d.vec3f(0, 0.24, -0.16), d.vec3f(0.78, 0.8, 0.86));
  const side = egg(p, d.vec3f(0.62, 0.02, -0.02), d.vec3f(0.22, 0.42, 0.36));
  const mass = press(cap, side, 0.12);
  const line =
    p.y -
    0.56 +
    0.62 * std.pow(std.saturate(p.x / 0.66), 1.5) +
    0.7 * std.smoothstep(0.5, -0.3, p.z);
  const hair = std.max(mass, -line * 0.75);
  const flow = std.atan2(p.y - 0.62, p.x + 0.12) * 3.4 + 0.2 * std.sin(p.x * 13 - p.z * 5);
  s = press(s, (hair - 0.05 * lock(flow - p.z * 1.2)) * 0.75, 0.02);
  const knot = egg(p, d.vec3f(0, 0.92, -0.5), d.vec3f(0.34, 0.3, 0.34));
  s = press(s, (knot - 0.035 * lock(std.atan2(p.y - 0.92, p.x) * 2.5 + p.z * 5)) * 0.8, 0.03);
  // A diadem from ear to ear, risen to a point over the brow
  const across = (p.z - 0.42) * 0.8 - (p.y - 0.74) * 0.6;
  const rise = 0.035 + 0.075 * std.smoothstep(0.34, 0, p.x);
  const band = std.max(mass - 0.05 - rise * 0.9, std.abs(across) - 0.045);
  s = std.min(s, std.max(band, -p.y - 0.05) * 0.85 - 0.01);
  // Drop earrings
  s = std.min(s, egg(p, d.vec3f(0.72, -0.5, 0.06), d.vec3f(0.06, 0.1, 0.06)));
  return s;
};

/** Knows what you should have written. */
export const muse: Member = {
  name: 'Melia',
  presence: 'typing...',
  greeting: 'go on...',
  lids: 0.4,
  lower: 0.36,
  pupilSize: 0.52,
  weight: 0.3,
  rest: -0.16,
  first: 0,
  sculpt: museHead,
  body: 'mantle',
  eye: museEye,
  mouth: [0, -0.52, 0.72, 0.15],
  pupil: 'round',
};

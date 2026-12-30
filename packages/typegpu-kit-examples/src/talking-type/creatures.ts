import { opSmoothUnion, sdCapsule, sdRoundedBox3d } from '@typegpu/sdf';
import { d, std } from 'typegpu';

/** The kinds of creature an answer turns into. */
export const [JELLYFISH, WHALE, HAND, DRAGON] = [0, 1, 2, 3];

/** How a creature holds itself. World units are about a bell's or a palm's width. */
export const Stance = d.struct({
  kind: d.u32,
  /** Seconds, which drive what ripples. */
  time: d.f32,
  /** Turn about the vertical, and the nod toward the eye, in radians. */
  yaw: d.f32,
  pitch: d.f32,
  /** 0 open and 1 closed, of a bell, a fist, a jaw or an eye, and the gesture's phase in radians. */
  beat: d.f32,
  stroke: d.f32,
  /** How far the loose ends trail behind, across the picture. */
  lean: d.f32,
});

const TAU = Math.PI * 2;
/** Tentacles round a jellyfish's rim, and its frilled arms. */
const TENTACLES = 8;
const ARMS = 4;
/** How high the rim of its bell is. */
const BELL = 0.35;
/** How much larger a dragon's head is than its body asks for. */
const LARGE = 1.45;
/** How far behind its origin the middle of a whale is. */
const BEHIND = 0.4;

/** A signed distance that is safe to march for an ellipsoid of half-axes `r`. */
const ellipsoid = (p: d.v3f, r: d.v3f) => {
  'use gpu';
  const near = std.length(p / r);
  return (near * (near - 1)) / std.max(std.length(p / (r * r)), 1e-4);
};

const spin = (p: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(c * p.x - s * p.y, s * p.x + c * p.y);
};

// How a body bends: along it, with its head at positive x, for the two that are long, and down its
// strands for a jellyfish

const whaleBend = (x: number, stroke: number) => {
  'use gpu';
  const back = std.max(0.35 - x, 0);
  return std.sin(stroke - back * 1.1) * back * back * 0.15 + back * back * 0.04;
};

const dragonBend = (x: number, stroke: number) => {
  'use gpu';
  return std.sin(x * 2.7 + stroke) * 0.46 * std.smoothstep(1.5, 0, x);
};

const strandBend = (down: number, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  return stance.lean * down * down * 0.5 + std.sin(down * 1.5 - stance.time * 1.2) * 0.09 * down;
};

/** How wide and tall a jellyfish's bell is, open and closed. */
const bellOf = (beat: number) => {
  'use gpu';
  return d.vec2f(std.mix(1.3, 0.86, beat), std.mix(0.86, 1.16, beat));
};

/** How far a long body is off its axis at `x` across the picture. */
const spineAt = (x: number, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  const c = std.cos(stance.yaw);
  const sign = std.select(d.f32(-1), d.f32(1), c > 0);
  const along = std.clamp(x / (std.max(std.abs(c), 0.4) * sign), -2.6, 2.2);
  let bend = whaleBend(along - BEHIND, stance.stroke);
  if (stance.kind === DRAGON) bend = dragonBend(along, stance.stroke);
  // Seen from its end, as it turns round, there is no bend to see
  return bend * std.cos(stance.pitch) * std.smoothstep(0.1, 0.7, std.abs(c));
};

/**
 * Where a point of the grid lies on the creature, in its picture. The grid bends and breathes with
 * the body, so that a letter which keeps its cell keeps its place on the body.
 */
export const bentAt = (at: d.v2f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  if (stance.kind === HAND) return d.vec2f(at);
  if (stance.kind !== JELLYFISH) return at + d.vec2f(0, spineAt(at.x, stance));
  const bell = bellOf(stance.beat);
  const lean = strandBend(std.max(BELL - at.y, 0), stance);
  const up = std.max(at.y - BELL, 0) * (bell.y - 1);
  return d.vec2f(at.x * bell.x + lean, at.y + up);
};

/** Undoes `bentAt`. */
export const flatAt = (at: d.v2f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  if (stance.kind === HAND) return d.vec2f(at);
  if (stance.kind !== JELLYFISH) return at - d.vec2f(0, spineAt(at.x, stance));
  const bell = bellOf(stance.beat);
  const lean = strandBend(std.max(BELL - at.y, 0), stance);
  const down = std.max(at.y - BELL, 0) * (1 / bell.y - 1);
  return d.vec2f((at.x - lean) / bell.x, at.y + down);
};

/**
 * Each creature returns its distance in `x`, its place in the palette in `y`, and how dark its
 * markings are in `z`.
 */
const jellyfish = (p: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  const size = bellOf(stance.beat);
  const wide = size.x;
  const tall = size.y;
  const q = p - d.vec3f(0, BELL, 0);
  const around = std.atan2(q.z, q.x);
  const lobes = std.cos(around * TENTACLES);
  // The bell curls in at its rim, whose lobes hang between the tentacles
  const flare = 1 + 0.06 * std.smoothstep(0.35, 0, q.y);
  const dome = ellipsoid(q, d.vec3f(wide * flare, tall, wide * flare));
  const hollow = ellipsoid(q + d.vec3f(0, 0.16, 0), d.vec3f(wide * 0.94, tall * 0.88, wide * 0.94));
  const bell = std.max(std.max(dome, -hollow), (-0.06 + lobes * 0.05 - q.y) * 0.8);
  const ribs = std.smoothstep(0.7, 1, lobes) * std.smoothstep(tall, tall * 0.5, q.y);
  const hem = std.smoothstep(0.16, 0.02, q.y);
  const inside = std.step(hollow, 0.02) * std.step(0.02, -dome);
  let best = d.vec3f(bell, 0.25 + 0.5 * hem * (1 - inside), ribs * 0.42 + hem * 0.3 + inside * 1.1);

  // Below the bell, each strand is a rod whose axis sways more the lower it hangs
  const down = std.max(BELL - p.y, 0);
  const all = strandBend(down, stance) * d.vec2f(std.cos(stance.yaw), std.sin(stance.yaw));
  if (p.y < 0.8) {
    for (let i = d.u32(0); i < ARMS; i++) {
      const turn = (d.f32(i) + 0.35) * (TAU / ARMS);
      const wave = down * 2.9 - stance.time * 1.9 + d.f32(i) * 1.9;
      const axis = d.vec2f(
        std.cos(turn) * 0.19 + std.sin(wave) * 0.15 * down,
        std.sin(turn) * 0.19 + std.cos(wave * 0.8) * 0.13 * down,
      );
      const frill = 0.035 * std.sin(down * 15 - stance.time * 2.4 + d.f32(i));
      const thick = 0.17 * std.smoothstep(1.75, 0.35, down) + frill;
      const rod = std.length(p.xz - axis - all) - thick;
      const arm = std.max(rod, std.max(p.y - 0.8, -1.32 - p.y)) * 0.6;
      if (arm < best.x) best = d.vec3f(arm, 0.95, 0.1);
    }
    for (let i = d.u32(0); i < TENTACLES; i++) {
      const turn = (d.f32(i) + 0.5) * (TAU / TENTACLES);
      const wave = down * 2 - stance.time * 1.5 + d.f32(i) * 2.4;
      const out = wide * (0.97 + 0.12 * down) - down * 0.12;
      const axis = d.vec2f(
        std.cos(turn) * out + std.sin(wave) * 0.12 * down,
        std.sin(turn) * out + std.cos(wave) * 0.12 * down,
      );
      const ends = -1.6 - 0.42 * std.sin(d.f32(i) * 5.1);
      const thick = 0.05 - 0.012 * down;
      const rod = std.length(p.xz - axis - all) - thick;
      const tentacle = std.max(rod, std.max(p.y - 0.34, ends - p.y)) * 0.6;
      if (tentacle < best.x) best = d.vec3f(tentacle, 0.4, 0.55);
    }
  }
  return best;
};

const whale = (p: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  // The spine bends more toward the tail, which the stroke drives up and down
  const q = d.vec3f(p.x, p.y - whaleBend(p.x, stance.stroke), p.z);
  const along = (q.x + 1.95) / 3.25;
  const swell = std.smoothstep(-0.05, 0.72, along);
  const nose = std.sqrt(std.saturate(1 - (std.max(along - 0.64, 0) / 0.36) ** 2));
  const radius = std.mix(0.07, 0.6, swell) * std.max(nose, 0.02);
  const past = std.max(std.abs(q.x + 0.325) - 1.625, 0);
  const girth = std.length(d.vec2f(q.y * d.f32(1.08), q.z)) - radius;
  const body = std.length(d.vec2f(std.max(girth, 0), past)) + std.min(girth, 0);

  const side = std.abs(q.z);
  const tilt = std.cos(stance.stroke - 2.2) * 0.45;
  const f = d.vec3f(q.x + 1.95, q.y, side);
  const lifted = spin(f.xy, tilt);
  const swept = d.vec3f(lifted.x + side * 0.42 - 0.06, lifted.y, side - 0.36);
  const flukes = ellipsoid(swept, d.vec3f(0.27, 0.1, 0.5));
  const g = d.vec3f(q.x - 0.38, q.y + 0.34, side - 0.52);
  const paddled = spin(g.yz, 0.75 + std.sin(stance.stroke * 0.5) * 0.3);
  const fins = ellipsoid(d.vec3f(g.x + paddled.y * 0.5, paddled), d.vec3f(0.26, 0.09, 0.62));
  const ridge = ellipsoid(q - d.vec3f(-0.72, 0.33, 0), d.vec3f(0.24, 0.16, 0.05));
  const limbs = opSmoothUnion(std.min(flukes, ridge), fins, 0.02);
  const all = opSmoothUnion(body * 0.72, limbs * 0.72, 0.09);

  // Dark above and pale below, with the pleats of the throat, the line of the mouth and an eye
  const mouth = q.y + 0.14 - 0.14 * (q.x - 0.6);
  const belly = std.smoothstep(0.02, -0.12, mouth);
  const pleats = std.smoothstep(0, 0.8, std.sin(std.atan2(q.z, -q.y) * 17)) * belly;
  const jaw = std.smoothstep(0.05, 0.02, std.abs(mouth)) * std.smoothstep(0.3, 0.42, q.x);
  const back = std.smoothstep(-0.1, 0.3, q.y);
  const marks = pleats * std.smoothstep(-0.7, -0.1, q.x) * 0.85 + jaw - belly * 1.05 + back * 0.85;
  return d.vec3f(all, std.mix(0.2, 0.95, belly * (1 - pleats)), marks);
};

const hand = (q: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  const palm = sdRoundedBox3d(q - d.vec3f(0, -0.42, 0), d.vec3f(0.47, 0.5, 0.17), 0.16);
  const wrist = sdCapsule(q, d.vec3f(0, -0.9, -0.02), d.vec3f(0, -1.2, -0.05), 0.29);
  let all = opSmoothUnion(palm, wrist, 0.2);
  for (let i = d.u32(0); i < 4; i++) {
    const n = d.f32(i) - 1.5;
    const long = 0.5 - 0.055 * (n - 0.3) * (n - 0.3);
    const curl = 0.14 + 0.1 * std.sin(stance.stroke - n * 0.9) + stance.beat;
    const lean = n * 0.13;
    const base = d.vec3f(n * 0.27, 0.04 - n * n * 0.03, 0.02);
    const first = d.vec3f(std.sin(lean) * long, std.cos(curl) * long, std.sin(curl) * long);
    const more = curl * 2.1;
    const second = d.vec3f(std.sin(lean) * long, std.cos(more) * long, std.sin(more) * long) * 0.86;
    const lower = sdCapsule(q, base, base + first, 0.135);
    const upper = sdCapsule(q, base + first, base + first + second, 0.122);
    all = opSmoothUnion(all, std.min(lower, upper), 0.05);
  }
  const knuckle = d.vec3f(0.72, -0.2, 0.12);
  const thumb = std.min(
    sdCapsule(q, d.vec3f(0.36, -0.68, 0.05), knuckle, 0.16),
    sdCapsule(q, knuckle, d.vec3f(0.98 + stance.beat * -0.3, 0.16, 0.18), 0.135),
  );
  all = opSmoothUnion(all, thumb, 0.09);

  // The lines of the palm, and a cuff
  const heart = std.abs(q.y + 0.2 - q.x * q.x * 0.5 - q.x * 0.18);
  const life = std.abs(std.length(q.xy - d.vec2f(0.52, -0.78)) - 0.5);
  const creases =
    std.smoothstep(0.05, 0.02, std.min(heart, life)) *
    std.smoothstep(0.42, 0.36, std.abs(q.x)) *
    std.step(0, q.z);
  const cuff = std.smoothstep(-1, -1.04, q.y);
  return d.vec3f(all * 0.85, 0.35 + cuff * 0.6, creases * 0.75 + cuff * 0.35);
};

const dragon = (p: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  // The body is a rod round a wave that runs from the head to the tail
  const reach = std.smoothstep(1.5, 0, p.x);
  const run = p.x * 2.7 + stance.stroke;
  const height = dragonBend(p.x, stance.stroke);
  const depth = std.cos(run) * 0.22 * reach;
  const slope = std.length(d.vec3f(1, std.cos(run) * 1.24 * reach, std.sin(run) * 0.6 * reach));
  const q = d.vec3f(p.x, p.y - height, p.z - depth);
  const along = std.saturate((p.x + 2.2) / 3.4);
  // Flames stand along its back, swept toward the tail
  const flame = std.fract(p.x * 2.9 + q.y * 1.3);
  const spine = std.smoothstep(0.45, 0.95, q.y / std.max(std.length(q.yz), 1e-3));
  const crest = spine * flame * std.smoothstep(0.02, 0.3, along);
  const thick = std.mix(0.05, 0.33, std.smoothstep(0, 0.6, along));
  const girth = thick + crest * 0.24;
  const past = std.max(std.max(p.x - 1, -2.2 - p.x), 0);
  let all = std.length(d.vec2f(std.max((std.length(q.yz) - girth) / slope, 0), past)) * 0.7;
  if (past <= 0 && std.length(q.yz) < girth) all = (std.length(q.yz) - girth) / slope;

  const tuft = ellipsoid(q - d.vec3f(-2.05, 0.06, 0), d.vec3f(0.36, 0.26, 0.08)) * 0.7;

  // The head is large, with a long snout, its jaw open and its mane and horns swept back
  const h = d.vec3f(p.x - 1.1, p.y - 0.08, p.z) / LARGE;
  const flat = d.vec3f(h.xy, std.abs(h.z));
  const skull = ellipsoid(h, d.vec3f(0.34, 0.27, 0.26));
  const upper = spin(d.vec2f(h.x - 0.2, h.y - 0.01), -0.1);
  const snout = ellipsoid(d.vec3f(upper.x - 0.3, upper.y, h.z), d.vec3f(0.42, 0.12, 0.2));
  const nose = std.length(h - d.vec3f(0.8, 0.14, 0)) - 0.1;
  const drop = spin(d.vec2f(h.x + 0.02, h.y + 0.14), 0.42 + stance.beat * 0.24);
  const jaw = ellipsoid(d.vec3f(drop.x - 0.36, drop.y, h.z), d.vec3f(0.38, 0.075, 0.15));
  const horns = opSmoothUnion(
    sdCapsule(flat, d.vec3f(-0.02, 0.2, 0.08), d.vec3f(-0.22, 0.5, 0.12), 0.075),
    sdCapsule(flat, d.vec3f(-0.22, 0.5, 0.12), d.vec3f(-0.5, 0.72, 0.14), 0.05),
    0.04,
  );
  // Three locks of its mane blow back from its cheek, and a beard hangs from its jaw
  const blown = std.sin(stance.time * 2.6 + h.x * 5) * 0.05;
  const lock = d.vec3f(flat.x, flat.y + blown, flat.z);
  const mane = std.min(
    sdCapsule(lock, d.vec3f(-0.12, 0.14, 0.2), d.vec3f(-0.66, 0.34, 0.24), 0.075),
    sdCapsule(lock, d.vec3f(-0.12, -0.02, 0.24), d.vec3f(-0.74, 0.02, 0.28), 0.08),
    sdCapsule(lock, d.vec3f(-0.1, -0.16, 0.18), d.vec3f(-0.58, -0.36, 0.24), 0.075),
  );
  const face = opSmoothUnion(opSmoothUnion(skull, snout, 0.12), nose, 0.05);
  const head = LARGE * std.min(face, opSmoothUnion(jaw, skull, 0.06));

  const belly = std.smoothstep(-0.25, -0.65, q.y / std.max(std.length(q.yz), 1e-3));
  const scales = std.smoothstep(0.2, 0.9, std.sin(p.x * 26 + std.abs(q.z) * 9)) * 0.35;
  const lit = std.smoothstep(0.06, 0.13, crest * 0.24);
  const hue = std.mix(std.mix(0.3, 0.6, belly), 0.95, lit);
  let best = d.vec3f(all, hue, scales * (1 - lit) + lit * 0.3 - belly * 0.5);
  if (tuft < best.x) best = d.vec3f(tuft, 0.95, 0.25);
  if (head * 0.8 < best.x) {
    best = d.vec3f(head * 0.8, 0.3, std.smoothstep(0.02, -0.03, nose) * 0.5);
  }
  const hair = mane * LARGE * 0.7;
  if (hair < best.x) best = d.vec3f(hair, 0.3, 0.75);
  const horn = horns * LARGE * 0.7;
  if (horn < best.x) best = d.vec3f(horn, 0.95, 0.3);
  return best;
};

/** Where the eye that faces the reader is in the picture, far off it for the two without one. */
export const eyeAt = (stance: d.Infer<typeof Stance>) => {
  'use gpu';
  if (stance.kind === JELLYFISH || stance.kind === HAND) return d.vec2f(1e3);
  const side = std.select(d.f32(-1), d.f32(1), std.cos(stance.yaw) > 0);
  let at = d.vec3f(0.62 + BEHIND, 0.14 + whaleBend(0.62, stance.stroke), 0.5 * side);
  if (stance.kind === DRAGON) at = d.vec3f(1.1 + 0.1 * LARGE, 0.08 + 0.09 * LARGE, 0.36 * side);
  const turned = spin(at.xz, -stance.yaw);
  return d.vec2f(turned.x, spin(d.vec2f(at.y, turned.y), -stance.pitch).x);
};

/** The creature `stance` names, at `p` in the picture's frame, before its turn. */
export const creature = (p: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  const nodded = spin(p.yz, stance.pitch);
  const turned = spin(d.vec2f(p.x, nodded.y), stance.yaw);
  const q = d.vec3f(turned.x, nodded.x, turned.y);
  if (stance.kind === JELLYFISH) return jellyfish(q, stance);
  if (stance.kind === WHALE) return whale(q - d.vec3f(BEHIND, 0, 0), stance);
  if (stance.kind === HAND) return hand(q - d.vec3f(0, 0.14, 0), stance);
  return dragon(q, stance);
};

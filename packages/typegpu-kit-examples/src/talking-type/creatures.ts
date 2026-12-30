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
  /** 0 with the body open, 1 as it contracts, and the gesture's phase in radians. */
  beat: d.f32,
  stroke: d.f32,
  /** Where the loose ends trail to, against the way it swims. */
  trail: d.vec2f,
});

const TAU = Math.PI * 2;
/** Tentacles round a jellyfish's rim, and its frilled arms. */
const TENTACLES = 8;
const ARMS = 4;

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

/**
 * Each creature returns its distance in `x`, its place in the palette in `y`, and how dark its
 * markings are in `z`.
 */
const jellyfish = (p: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  const wide = std.mix(1.3, 0.86, stance.beat);
  const tall = std.mix(0.86, 1.16, stance.beat);
  const q = p - d.vec3f(0, 0.35, 0);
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
  let best = d.vec3f(
    bell,
    0.25 + 0.5 * hem * (1 - inside),
    ribs * 0.42 + hem * 0.3 + inside * 1.1,
  );

  // Below the bell, each strand is a rod whose axis sways more the lower it hangs
  const down = std.max(0.32 - p.y, 0);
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
      const rod = std.length(p.xz - axis - stance.trail * down * down * 0.5) - thick;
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
      const rod = std.length(p.xz - axis - stance.trail * down * down * 0.62) - thick;
      const tentacle = std.max(rod, std.max(p.y - 0.34, ends - p.y)) * 0.6;
      if (tentacle < best.x) best = d.vec3f(tentacle, 0.4, 0.55);
    }
  }
  return best;
};

const whale = (p: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  // The spine bends more toward the tail, which the stroke drives up and down
  const back = std.max(0.35 - p.x, 0);
  const bend = std.sin(stance.stroke - back * 1.1) * back * back * 0.16 + back * back * 0.035;
  const q = d.vec3f(p.x, p.y - bend, p.z);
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
  const flukes = ellipsoid(swept, d.vec3f(0.24, 0.07, 0.46));
  const g = d.vec3f(q.x - 0.38, q.y + 0.34, side - 0.52);
  const paddled = spin(g.yz, 0.75 + std.sin(stance.stroke * 0.5) * 0.3);
  const fins = ellipsoid(d.vec3f(g.x + paddled.y * 0.5, paddled), d.vec3f(0.2, 0.06, 0.52));
  const ridge = ellipsoid(q - d.vec3f(-0.72, 0.33, 0), d.vec3f(0.24, 0.16, 0.05));
  const limbs = opSmoothUnion(std.min(flukes, ridge), fins, 0.02);
  const all = opSmoothUnion(body * 0.72, limbs * 0.72, 0.09);

  const belly = std.smoothstep(-0.06, -0.2, q.y + 0.12 * (q.x - 0.6));
  const pleats = std.smoothstep(0.1, 0.8, std.sin(std.atan2(q.z, -q.y) * 19)) * belly;
  const jaw = std.smoothstep(0.035, 0.012, std.abs(q.y + 0.1 - 0.12 * (q.x - 0.6))) *
    std.smoothstep(0.42, 0.5, q.x);
  const eye = std.smoothstep(0.09, 0.06, std.length(d.vec2f(q.x - 0.5, q.y + 0.015)));
  const marks = pleats * std.smoothstep(-0.5, 0, q.x) * 0.5 + jaw * 0.9 + eye * 1.2 - belly * 0.5;
  return d.vec3f(all, std.mix(0.25, 0.95, belly * (1 - pleats)), marks);
};

const hand = (p: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  // It waves from the wrist
  const pivot = d.vec3f(0, -1.35, 0);
  const swung = spin(p.xy - pivot.xy, std.sin(stance.stroke) * 0.3);
  const q = d.vec3f(swung, p.z) + pivot;
  const palm = sdRoundedBox3d(q - d.vec3f(0, -0.42, 0), d.vec3f(0.47, 0.5, 0.17), 0.16);
  const wrist = sdCapsule(q, d.vec3f(0, -0.9, -0.02), d.vec3f(0, -1.62, -0.05), 0.29);
  let all = opSmoothUnion(palm, wrist, 0.2);
  for (let i = d.u32(0); i < 4; i++) {
    const n = d.f32(i) - 1.5;
    const long = 0.5 - 0.055 * (n - 0.3) * (n - 0.3);
    const curl = 0.16 + 0.24 * std.sin(stance.stroke * 1.5 - n * 0.9) + stance.beat;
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
  const creases = std.smoothstep(0.05, 0.02, std.min(heart, life)) *
    std.smoothstep(0.42, 0.36, std.abs(q.x)) * std.step(0, q.z);
  const cuff = std.smoothstep(-1.12, -1.16, q.y);
  return d.vec3f(all * 0.85, 0.35 + cuff * 0.6, creases * 0.75 + cuff * 0.35);
};

const dragon = (p: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  // The body is a rod round a wave that runs from the head to the tail
  const reach = std.smoothstep(1.55, 0.2, p.x);
  const run = p.x * 2.5 + stance.stroke;
  const height = std.sin(run) * 0.5 * reach;
  const depth = std.cos(run * 0.93) * 0.34 * reach;
  const slope = std.length(d.vec3f(1, std.cos(run) * 1.25 * reach, std.sin(run) * 0.8 * reach));
  const q = d.vec3f(p.x, p.y - height, p.z - depth);
  const along = std.saturate((p.x + 2.25) / 3.7);
  const crest = std.abs(std.fract(p.x * 3.4) - 0.5) * 2;
  const spine = std.smoothstep(0.35, 0.95, q.y / std.max(std.length(q.yz), 1e-3));
  const girth = std.mix(0.03, 0.27, std.smoothstep(0, 0.55, along)) + spine * crest * 0.13;
  const past = std.max(std.max(p.x - 1.45, -2.25 - p.x), 0);
  let all = std.length(d.vec2f(std.max((std.length(q.yz) - girth) / slope, 0), past)) * 0.75;
  if (past <= 0 && std.length(q.yz) < girth) all = (std.length(q.yz) - girth) / slope;

  const tuft = ellipsoid(q - d.vec3f(-2.25, 0.02, 0), d.vec3f(0.34, 0.2, 0.06)) * 0.7;
  // Two pairs of legs that paddle
  const leg = std.step(-0.1, p.x);
  const stand = std.mix(-0.95, 0.65, leg);
  const kick = std.sin(stance.stroke * 2 + leg * 2 + std.sign(q.z)) * 0.18;
  const side = d.vec3f(q.x - stand, q.y, std.abs(q.z));
  const knee = d.vec3f(0.08 + kick, -0.36, 0.3);
  const foot = d.vec3f(0.24 + kick * 1.6, -0.56, 0.32);
  const legs = std.min(
    sdCapsule(side, d.vec3f(0, -0.05, 0.12), knee, 0.085),
    sdCapsule(side, knee, foot, 0.07),
  ) * 0.6;

  const h = d.vec3f(p.x - 1.62, p.y - 0.06, p.z);
  const flat = d.vec3f(h.xy, std.abs(h.z));
  const skull = ellipsoid(h, d.vec3f(0.38, 0.29, 0.28));
  const snout = ellipsoid(h - d.vec3f(0.42, 0.02, 0), d.vec3f(0.4, 0.14, 0.2));
  const drop = spin(d.vec2f(h.x - 0.05, h.y + 0.12), 0.28 + stance.beat * 0.4);
  const jaw = ellipsoid(d.vec3f(drop.x - 0.3, drop.y, h.z), d.vec3f(0.36, 0.075, 0.15));
  const horns = std.min(
    sdCapsule(flat, d.vec3f(-0.05, 0.2, 0.12), d.vec3f(-0.42, 0.52, 0.2), 0.055),
    sdCapsule(flat, d.vec3f(-0.42, 0.52, 0.2), d.vec3f(-0.72, 0.56, 0.26), 0.04),
  );
  const mane = ellipsoid(
    h + d.vec3f(0.34, 0, 0),
    d.vec3f(0.36, 0.4 + 0.1 * std.sin(std.atan2(h.y, h.z) * 9), 0.36),
  );
  const curl = std.sin(h.x * 5 - stance.time * 4) * 0.1;
  const whisker = std.max(
    std.length(d.vec2f(h.y - 0.05 - curl - 0.12 * h.x, flat.z - 0.2)) - 0.035,
    std.abs(h.x - 0.95) - 0.38,
  );
  const head = opSmoothUnion(opSmoothUnion(skull, snout, 0.12), std.min(jaw, horns), 0.03);

  const belly = std.smoothstep(-0.25, -0.65, q.y / std.max(std.length(q.yz), 1e-3));
  const scales = std.smoothstep(0.2, 0.9, std.sin(p.x * 26 + std.abs(q.z) * 9)) * 0.35;
  let best = d.vec3f(all, std.mix(0.3, 0.95, belly), scales + spine * crest * 0.5);
  if (std.min(tuft, whisker) < best.x) best = d.vec3f(std.min(tuft, whisker), 0.95, 0.25);
  if (legs < best.x) best = d.vec3f(legs, 0.35, 0.2);
  if (mane * 0.6 < best.x) {
    best = d.vec3f(mane * 0.6, 0.95, 0.4 * std.sin(std.atan2(h.y, h.z) * 9));
  }
  if (head * 0.8 < best.x) {
    const eye = std.smoothstep(0.1, 0.07, std.length(d.vec2f(h.x - 0.2, h.y - 0.13)));
    const nostril = std.smoothstep(0.06, 0.03, std.length(d.vec2f(h.x - 0.7, h.y - 0.08)));
    best = d.vec3f(head * 0.8, 0.3, eye * 1.2 + nostril);
  }
  return best;
};

/** The creature `stance` names, at `p` in the picture's frame, before its turn. */
export const creature = (p: d.v3f, stance: d.Infer<typeof Stance>) => {
  'use gpu';
  const nodded = spin(p.yz, stance.pitch);
  const turned = spin(d.vec2f(p.x, nodded.y), stance.yaw);
  const q = d.vec3f(turned.x, nodded.x, turned.y);
  if (stance.kind === JELLYFISH) return jellyfish(q, stance);
  if (stance.kind === WHALE) return whale(q, stance);
  if (stance.kind === HAND) return hand(q, stance);
  return dragon(q, stance);
};

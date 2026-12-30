import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuUniform } from 'typegpu';

/** Faces on the table, the chosen one and those waiting beside it. */
export const FACES = 3;

/**
 * One face. Its own coordinates run right and towards the chin, with the island's rim at 1.
 */
export const Face = d.struct({
  /** Where it stands on the table, x and z in world units. */
  place: d.vec2f,
  /** World units to one of its own. */
  size: d.f32,
  /** From -1, sad, to 1, happy. */
  mood: d.f32,
  /** Where its eyes look, in its own units. */
  look: d.vec2f,
  /** How far its eyes are shut, from 0 to 1. */
  shut: d.f32,
  /** How far its brows are drawn down, or lifted below 0. */
  frown: d.f32,
  /** How deep tears have cut their way down its left and right cheek, from 0 to 1. */
  tears: d.align(16, d.vec2f),
  /** How far it is off the table while it changes places, in world units. */
  lift: d.f32,
  /** How far its lower lip drops to let a lake out, from 0 to 1. */
  spill: d.f32,
});

/** Every face, for shaders. */
export type Faces = TgpuUniform<d.WgslArray<typeof Face>>;

/** The lowest ground on an island, at its chin, and how far the forehead stands above it. */
const CHIN = 0.3;
const SLOPE = 0.2;
const DOME = 0.05;
const RIM = { from: 0.9, drop: 0.045 };

export const EYE = { x: 0.33, z: -0.25, rx: 0.135, rz: 0.18, depth: 0.15 };
const BROW = { x: 0.35, z: -0.6, half: 0.2, width: 0.06, height: 0.075 };
const MOUTH = { depth: 0.17, bank: 0.05, steps: 9 };
/** Channels from the eyes to the mouth, and from the mouth's corners off the chin. */
const TRACK = { width: 0.1, depth: 0.08 };
const OUTLET = { width: 0.12, depth: 0.06 };
/**
 * The way out over the chin that a dropped lip opens: half its width and its floor, each at the
 * mouth and at the rim, where the banks are low.
 */
const SPOUT = { half: 0.34, end: 0.28, from: 0.235, to: 0.1 };

/** What the ground is at a point: its height, and how much it belongs to each feature. */
export const Relief = d.struct({
  height: d.f32,
  eye: d.f32,
  mouth: d.f32,
  brow: d.f32,
  track: d.f32,
  /** Distance outside the mouth's edge, negative within. */
  lip: d.f32,
});

/** The share of happiness in a mood, from 0 to 1. */
const joyOf = (mood: number) => {
  'use gpu';
  return std.smoothstep(-1, 1, mood);
};

/** A point along the mouth, from -1 at its left corner to 1, with half its thickness in z. */
export const mouthAt = (t: number, mood: number) => {
  'use gpu';
  const joy = joyOf(mood);
  const reach = std.mix(0.5, 0.62, std.abs(mood));
  const bend = t * t;
  const sad = 0.3 + 0.27 * bend;
  const glad = 0.54 - 0.4 * bend;
  // Shut to a line when it feels nothing, open when it laughs or cries
  const gape = std.select(
    0.075 * std.smoothstep(0.15, 0.7, -mood),
    0.12 * std.smoothstep(0.15, 0.9, mood),
    mood > 0,
  );
  const thick = (0.035 + gape) * std.sqrt(std.max(1 - bend * 0.96, 0));
  return d.vec3f(t * reach, std.mix(sad, glad, joy), thick);
};

/** A point along the right brow, from -1 beside the nose to 1. */
export const browAt = (t: number, mood: number, frown: number) => {
  'use gpu';
  const joy = joyOf(mood);
  const tilt = std.mix(0.13, 0.0, joy) - frown * 0.07;
  const arch = std.mix(0.02, 0.06, joy);
  return d.vec2f(
    BROW.x + BROW.half * t,
    BROW.z + tilt * t + arch * t * t + frown * 0.05 - joy * 0.03,
  );
};

/** Distance from `p` to the segment `a` to `b`, and how far along it the nearest point is. */
const alongSegment = (p: d.v2f, a: d.v2f, b: d.v2f) => {
  'use gpu';
  const way = b - a;
  const t = std.saturate(std.dot(p - a, way) / std.dot(way, way));
  return d.vec2f(std.distance(p, a + way * t), t);
};

/** Where an eye sits, for the left at `side` -1 and the right at 1. */
export const eyeAt = (side: number, look: d.v2f) => {
  'use gpu';
  return d.vec2f(EYE.x * side, EYE.z) + look * 0.05;
};

/** The ground of an island at `p`, in its own units, without the noise and what water carved. */
export const reliefAt = (p: d.v2f, own: d.InferGPU<typeof Face>) => {
  'use gpu';
  const mood = own.mood;
  const joy = joyOf(mood);
  const sorrow = 1 - std.smoothstep(0.1, 0.45, joy);
  const radius = std.length(p);
  const tears = p.x < 0 ? own.tears.x : own.tears.y;
  const side = p.x < 0 ? d.f32(-1) : d.f32(1);
  const q = d.vec2f(std.abs(p.x), p.y);

  // Eyes: craters that close to a slit, which lifts what fills them
  const eye = eyeAt(side, own.look);
  const open = std.mix(1, 0.16, own.shut);
  const away = (p - eye) / d.vec2f(EYE.rx * std.mix(1, 1.15, own.shut), EYE.rz * open);
  const inEye = std.length(away);
  const crater = 1 - std.smoothstep(0.62, 1.08, inEye);

  // The mouth: the nearest of a few points along it, each with its own thickness
  let lip = d.f32(9);
  let last = mouthAt(d.f32(0), mood);
  for (let i = d.u32(1); i <= MOUTH.steps; i++) {
    const next = mouthAt(d.f32(i) / MOUTH.steps, mood);
    const near = alongSegment(q, last.xy, next.xy);
    lip = std.min(lip, near.x - std.mix(last.z, next.z, near.y));
    last = d.vec3f(next);
  }
  const mouth = 1 - std.smoothstep(-MOUTH.bank * 1.5, 0.012, lip);
  // The bank the lake leans on, all around a smile
  const bank = std.exp(-(((lip - 0.05) / 0.045) ** 2)) * 0.03 * joy;

  // Tears run from below each eye to the mouth's corner, and off the chin where it turns down
  const corner = mouthAt(d.f32(1), mood);
  const under = d.vec2f(EYE.x + 0.05, EYE.z + EYE.rz * 0.62);
  const cheek = d.vec2f(EYE.x + 0.2, 0.1);
  const lower = alongSegment(q, cheek, corner.xy - d.vec2f(0.02, 0.02));
  const run = std.min(
    alongSegment(q, under, cheek).x,
    // Wider and wider, to take in what gathers at its front
    lower.x - 0.045 * lower.y,
  );
  const track = (1 - std.smoothstep(0.004, TRACK.width, run)) * tears;
  const chin = alongSegment(q, corner.xy, d.vec2f(corner.x * 0.98, 1.02));
  const outlet = (1 - std.smoothstep(OUTLET.width * 0.35, OUTLET.width, chin.x)) * sorrow;

  // Lids: a low wall round each eye, open only where its tears run
  const lid =
    std.exp(-(((inEye - 1.4) / 0.24) ** 2)) * 0.034 * std.smoothstep(0.075, 0.15, run) * tears;

  // Brows: ridges that tilt and lift with the mood
  let ridge = d.f32(9);
  let from = browAt(d.f32(-1), mood, own.frown);
  for (let i = d.u32(1); i <= 4; i++) {
    const to = browAt(d.f32(i) * 0.5 - 1, mood, own.frown);
    ridge = std.min(ridge, alongSegment(q, from, to).x);
    from = d.vec2f(to);
  }
  const brow = std.exp(-((ridge / BROW.width) ** 2));

  const rolled = std.smoothstep(RIM.from, 1, radius);
  const base = CHIN + SLOPE * (1 - p.y) + DOME * (1 - radius * radius) - RIM.drop * rolled * rolled;
  const cut = std.max(mouth * std.mix(0.125, MOUTH.depth, joy), outlet * OUTLET.depth);
  const whole =
    base +
    bank * (1 - rolled) +
    lid +
    brow * BROW.height -
    std.max(
      crater * EYE.depth * std.mix(1, 0.12, own.shut),
      track * TRACK.depth * (1 + 0.5 * std.smoothstep(2.4, 1.2, inEye)),
    ) -
    cut;
  // The lower lip drops, and the lake leaves over the chin at once
  const spout = std.mix(SPOUT.from, SPOUT.to, std.smoothstep(0.55, 1, p.y));
  const half = std.mix(SPOUT.half, SPOUT.end, std.smoothstep(0.6, 0.95, p.y));
  const dropped = std.exp(-((p.x / half) ** 4)) * std.smoothstep(0.42, 0.56, p.y) * own.spill;
  const height = std.mix(whole, std.min(whole, spout), dropped);
  return Relief({ height, eye: crater, mouth, brow, track, lip });
};

/** Fine unevenness that makes water choose its way. */
export const roughAt = (p: d.v2f) => {
  'use gpu';
  return perlin2d.sample(p * 7 + 20) * 0.006 + perlin2d.sample(p * 23 + 40) * 0.0016;
};

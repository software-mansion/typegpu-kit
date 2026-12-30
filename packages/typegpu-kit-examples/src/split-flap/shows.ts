import { targets, unfilled, type Frame, type Target } from '@typegpu/kit';
import { opSmoothDifference, opSmoothUnion, sdCapsule, sdSphere } from '@typegpu/sdf';
import { common, d, std, tgpu, type TgpuReadonly, type TgpuRoot } from 'typegpu';
import { vec3 } from 'wgpu-matrix';
import { TILE, type Module } from './board.ts';
import { FACE, FLIGHTS, PLANE, WHALE, type Grid } from './flights.ts';
import { PITCH } from './reel.ts';

/** The eye's distance from the board's plane, and half the view's height there. */
const EYE = 10;
const HALF = 3.2;
/** The least half-width shown at the board's plane, so that a tall board fits the scene. */
const LEAST_WIDE = 4.6;
/** Seconds a scene runs ahead of the board, about what a reel takes to reach a new flap. */
const LEAD = 0.42;
const STEPS = 56;
/** How near a surface counts as met, for each unit from the eye. */
const NEAR = 0.0012;
const FAR = 90;

/** A subject's place, and which way its right, up and nose point. */
const Pose = d.struct({
  at: d.vec3f,
  right: d.vec3f,
  up: d.vec3f,
  nose: d.vec3f,
  scale: d.f32,
  /** Nothing of it is farther from its middle. */
  reach: d.f32,
});

const Staging = d.struct({
  /** Modules on the board, across and down. */
  grid: d.vec2u,
  /** World units half the board spans at its plane. */
  half: d.vec2f,
  seconds: d.f32,
  /** Where the face looks, from -1 to 1. */
  look: d.vec2f,
  /** How startled the face is, and 1 with its eyes shut. */
  startled: d.f32,
  shut: d.f32,
  /** The whale's blowhole, and seconds since it last blew. */
  spout: d.vec4f,
  /** Where each scene's subject is, by its number. */
  poses: d.arrayOf(Pose, 4),
});

/** What the scenes read, filled by `createShows`. */
const staging = tgpu.accessor(Staging, unfilled('`staging`', 'shows', 'the scenes'));

const ellipsoid = (p: d.v3f, r: d.v3f) => {
  'use gpu';
  const k0 = std.length(p / r);
  const k1 = std.length(p / (r * r));
  return (k0 * (k0 - 1)) / std.max(k1, 1e-4);
};

/** A tapering fin along x from the origin: its length, sweep, chord at the root and at the tip. */
const fin = (p: d.v3f, long: number, sweep: number, root: number, tip: number, thick: number) => {
  'use gpu';
  const along = std.saturate(p.x / long);
  const chord = std.mix(root, tip, along) / 2;
  const q = d.vec3f(p.x - long / 2, p.y, p.z + sweep * along);
  const flat = std.max(std.abs(q.z) - chord, std.abs(q.x) - long / 2);
  const edge = d.vec2f(std.max(flat, 0), std.max(std.abs(q.y) - thick * (1 - 0.6 * along), 0));
  return (std.length(edge) + std.min(flat, 0) * 0.1) * 0.72 - 0.02;
};

/** The aeroplane, its nose along +z, about 7 long. */
const planeAt = (p: d.v3f) => {
  'use gpu';
  const s = d.vec3f(std.abs(p.x), p.y, p.z);
  // The body tapers up towards the tail
  const back = std.saturate((-p.z - 1) / 2.6);
  const body = std.length(
    d.vec3f(p.x, p.y - back * 0.24, std.max(std.abs(p.z - 0.1) - 2.75, 0) * 0.62),
  );
  let shape = (body - 0.46 * (1 - back * 0.78)) * 0.85;
  const wing = d.vec3f(s.x, s.y + 0.18 - s.x * 0.1, s.z - 0.55);
  shape = std.min(shape, fin(wing, 3.7, 1.75, 1.55, 0.42, 0.09));
  const tail = d.vec3f(s.x, s.y - 0.28, s.z + 2.75);
  shape = std.min(shape, fin(tail, 1.35, 0.7, 0.75, 0.32, 0.06));
  const rudder = d.vec3f(p.y - 0.3, p.x, p.z + 2.6);
  shape = std.min(shape, fin(rudder, 1.35, 0.85, 1.01, 0.45, 0.07));
  const engine = d.vec3f(s.x - 1.35, s.y + 0.5, std.max(std.abs(s.z - 0.75) - 0.42, 0));
  return std.min(shape, std.length(engine) - 0.25);
};

/** How far the whale's body is off its axis, swimming, at `x` along it. */
const swimming = (x: number) => {
  'use gpu';
  const back = std.saturate((0.8 - x) / 4);
  return std.sin(x * 0.75 + staging.$.seconds * 1.15) * back * back * 0.8 + back * 0.12;
};

/** The whale, its head along +z, about 8 long. */
const whaleAt = (point: d.v3f) => {
  'use gpu';
  const p = d.vec3f(point.x, point.y - swimming(point.z), point.z);
  const s = d.vec3f(std.abs(p.x), p.y, p.z);
  // From the snout, 0, to where the flukes join, 1
  const along = std.saturate((3.1 - p.z) / 6.6);
  const girth = 1.28 * std.sqrt(std.saturate(along * 3.4)) * std.pow(1 - along * 0.985, 0.95);
  const past = std.max(std.abs(p.z + 0.2) - 3.3, 0);
  let shape = (std.length(d.vec3f(p.x * 0.94, p.y * 1.06 + 0.1 * girth, past)) - girth) * 0.55;
  // Flukes spread flat behind the tail
  const roll = 0.62;
  const tail = d.vec2f(
    p.x * std.cos(roll) + p.y * std.sin(roll),
    p.y * std.cos(roll) - p.x * std.sin(roll),
  );
  const half = std.abs(tail.x);
  const fluke = fin(d.vec3f(half, tail.y - half * 0.1, s.z + 3.3), 1.8, 1.01, 1.25, 0.24, 0.12);
  shape = opSmoothUnion(shape, fluke, 0.25);
  // Long flippers sweep down and back, and beat slowly
  const beat = std.sin(staging.$.seconds * 1.1) * 0.25 - 0.55;
  const f = d.vec3f(s.x - 0.85, s.y + 0.55, s.z - 1.15);
  const turned = d.vec3f(
    f.x * std.cos(beat) + f.y * std.sin(beat),
    f.y * std.cos(beat) - f.x * std.sin(beat),
    f.z,
  );
  shape = opSmoothUnion(
    shape,
    fin(
      d.vec3f(turned.x, turned.y + turned.x * turned.x * 0.06, turned.z),
      1.7,
      1.1,
      0.8,
      0.3,
      0.1,
    ),
    0.2,
  );
  const hump = ellipsoid(p - d.vec3f(0, 0.72, -1.05), d.vec3f(0.12, 0.26, 0.36));
  return opSmoothUnion(shape, hump, 0.25);
};

const EYES = d.vec3f(0.8, 0.3, 1.2);
const EYEBALL = 0.62;

/** Its hair, a mop from the brow to behind the ears. */
const hairAt = (p: d.v3f) => {
  'use gpu';
  const tuft = 0.05 * std.sin(p.x * 6 + p.y * 2);
  return ellipsoid(p - d.vec3f(0.1, 1.12, -0.34), d.vec3f(1.98, 1.72, 1.88)) - tuft;
};

/** The face, looking along +z, about 5 tall. */
const faceAt = (p: d.v3f) => {
  'use gpu';
  const s = d.vec3f(std.abs(p.x), p.y, p.z);
  let shape = ellipsoid(p - d.vec3f(0, 0.55, -0.2), d.vec3f(1.72, 2.05, 1.85));
  shape = opSmoothUnion(
    shape,
    ellipsoid(p - d.vec3f(0, -1.05, 0.22), d.vec3f(1.34, 1.3, 1.24)),
    0.7,
  );
  shape = opSmoothUnion(
    shape,
    ellipsoid(s - d.vec3f(0.86, -0.42, 1.02), d.vec3f(0.42, 0.36, 0.36)),
    0.35,
  );
  shape = opSmoothDifference(shape, sdSphere(s - d.vec3f(0.66, 0.26, 1.78), 0.44), 0.3);
  // Brows, raised as it wonders
  const worry = staging.$.look.y * 0.06 + staging.$.startled * 0.24;
  const brow = sdCapsule(s, d.vec3f(0.3, 1.1 + worry, 1.6), d.vec3f(1.1, 1.16 + worry, 1.24), 0.16);
  shape = opSmoothUnion(shape, brow, 0.12);
  shape = opSmoothUnion(
    shape,
    sdCapsule(p, d.vec3f(0, 0.55, 1.62), d.vec3f(0, -0.42, 2.12), 0.15),
    0.22,
  );
  shape = opSmoothUnion(shape, sdSphere(p - d.vec3f(0, -0.48, 2.08), 0.25), 0.14);
  shape = opSmoothUnion(shape, sdSphere(s - d.vec3f(0.24, -0.55, 1.84), 0.15), 0.1);
  shape = opSmoothUnion(
    shape,
    ellipsoid(p - d.vec3f(0, -1.1, 1.42), d.vec3f(0.62, 0.15, 0.34)),
    0.1,
  );
  shape = opSmoothUnion(
    shape,
    ellipsoid(p - d.vec3f(0, -1.44, 1.38), d.vec3f(0.52, 0.17, 0.34)),
    0.1,
  );
  shape = opSmoothUnion(
    shape,
    ellipsoid(s - d.vec3f(1.76, 0.1, -0.25), d.vec3f(0.18, 0.5, 0.34)),
    0.12,
  );
  shape = opSmoothUnion(
    shape,
    sdCapsule(p, d.vec3f(0, -1.6, -0.5), d.vec3f(0, -4.6, -0.8), 0.82),
    0.4,
  );
  const shoulders = ellipsoid(
    d.vec3f(p.x, std.max(p.y + 4.5, 0), p.z + 0.9),
    d.vec3f(3.9, 1.9, 1.5),
  );
  shape = opSmoothUnion(shape, shoulders, 0.5);
  // Lids over the eyeballs, which follow its gaze
  const eye = s - EYES;
  const awake = 0.36 + staging.$.look.y * 0.06 + staging.$.startled * 0.26;
  const open = std.mix(awake, -0.45, staging.$.shut);
  const lid = std.max(std.abs(std.length(eye) - EYEBALL - 0.05) - 0.035, open - eye.y);
  shape = std.min(shape, hairAt(p));
  return std.min(std.min(shape, sdSphere(eye, EYEBALL)), lid);
};

const subjectAt = (p: d.v3f, which: number) => {
  'use gpu';
  if (which === PLANE) return planeAt(p);
  if (which === WHALE) return whaleAt(p);
  return faceAt(p);
};

/** A point in the frame of a scene's subject. */
const toLocal = (point: d.v3f, which: number) => {
  'use gpu';
  const pose = Pose(staging.$.poses[which]);
  const from = (point - pose.at) / pose.scale;
  return d.vec3f(std.dot(from, pose.right), std.dot(from, pose.up), std.dot(from, pose.nose));
};

const facing = (v: d.v3f, which: number) => {
  'use gpu';
  const pose = Pose(staging.$.poses[which]);
  return d.vec3f(std.dot(v, pose.right), std.dot(v, pose.up), std.dot(v, pose.nose));
};

const normalAt = (p: d.v3f, which: number) => {
  'use gpu';
  const e = d.vec2f(1, -1) * 0.012;
  return std.normalize(
    e.xyy * subjectAt(p + e.xyy, which) +
      e.yyx * subjectAt(p + e.yyx, which) +
      e.yxy * subjectAt(p + e.yxy, which) +
      e.xxx * subjectAt(p + e.xxx, which),
  );
};

/** Paint: how light the surface is, how amber, and how much of its own light it gives. */
const paintPlane = (p: d.v3f) => {
  'use gpu';
  let paint = d.vec3f(0.62, 0, 0);
  const side = std.abs(p.x);
  if (side < 0.6 && p.y > -0.6) {
    const row = std.abs(p.y - 0.06) < 0.07 && p.z > -2 && p.z < 2;
    if (row && std.fract(p.z * 2.4) > 0.45) paint = d.vec3f(0.02, 0, 0);
    if (p.z > 2.5 && p.z < 3 && p.y > 0.1 && p.y < 0.3) paint = d.vec3f(0.02, 0, 0);
  }
  if (p.y > 0.42 && p.z < -2) paint = d.vec3f(1, 1, 0.35);
  if (p.y < -0.2 && side > 0.95 && side < 1.75 && p.z > 0.3 && p.z < 1.6) {
    paint = d.vec3f(1, 1, 0.3);
    if (std.length(d.vec2f(side - 1.35, p.y + 0.5)) < 0.17) paint = d.vec3f(0.02, 0, 0);
  }
  return paint;
};

const paintWhale = (point: d.v3f) => {
  'use gpu';
  const p = d.vec3f(std.abs(point.x), point.y - swimming(point.z), point.z);
  // A pale belly, pleated from the chin to the middle
  const belly = 1 - std.smoothstep(-0.32, -0.02, p.y - std.max(p.z - 1.6, 0) * 0.12);
  let light = std.mix(0.5, 1, belly);
  const pleats = std.smoothstep(-0.1, 0.35, std.sin(std.atan2(p.x, -p.y) * 11));
  if (p.z > -0.6 && p.z < 2.9 && p.x < 1.35) light *= std.mix(1, 0.4 + 0.6 * pleats, belly);
  // Its long mouth ends below the eye
  const mouth = p.y + 0.16 - (p.z - 1.5) * 0.12;
  if (p.z > 1.5 && std.abs(mouth) < 0.075) light = 0;
  if (p.x > 1.3 && p.y < -0.5) light *= 0.55;
  const eye = std.length(p - d.vec3f(1.14, 0.16, 1.4));
  if (eye < 0.36) light = 0;
  if (eye < 0.22) return d.vec3f(1, 1, 1);
  return d.vec3f(light, 0, 0);
};

const paintFace = (p: d.v3f) => {
  'use gpu';
  const s = d.vec3f(std.abs(p.x), p.y, p.z);
  const eye = p - d.vec3f(EYES.x * std.sign(p.x), EYES.yz);
  if (std.length(eye) < EYEBALL + 0.012) {
    const look = std.normalize(d.vec3f(staging.$.look * d.vec2f(0.95, 0.6), 1));
    const off = std.length(std.normalize(eye) - look);
    if (std.length(eye / EYEBALL - look - d.vec3f(-0.14, 0.16, 0)) < 0.13) return d.vec3f(1, 0, 1);
    if (off < 0.46 - 0.12 * staging.$.startled) return d.vec3f(0, 0, 0);
    return d.vec3f(1, 0, 1);
  }
  if (std.length(eye) < EYEBALL + 0.09) return d.vec3f(0.12, 0, 0);
  // Brows and lips
  const worry = staging.$.look.y * 0.06 + staging.$.startled * 0.24;
  if (s.y > 0.98 + worry && s.y < 1.32 + worry && s.z > 1.1 && s.x > 0.22 && s.x < 1.25)
    return d.vec3f(0.85, 1, 0);
  if (s.z > 1 && s.x < 0.78 && std.abs(s.y + 1.27) < 0.4) {
    if (std.abs(s.y + 1.27) < 0.13 - s.x * 0.06) return d.vec3f(0);
    const lips = std.length(d.vec2f(s.x / 0.66, (s.y + 1.27) / 0.33));
    if (lips < 1) return d.vec3f(1, 0, 0.12);
  }
  // A dark jacket over a pale collar
  if (s.y < -2.65 - s.x * 0.12) {
    return d.vec3f(std.select(d.f32(0.2), d.f32(1), s.x < 1.15 + (s.y + 2.65) * 0.55), 0, 0);
  }
  if (hairAt(p) < 0.012) {
    // Locks combed over from a parting
    const lock = std.sin((p.x + 0.7) * 4 + p.y * 3.4 + std.sin(p.y * 2.3) * 0.8);
    return d.vec3f(0.3 + 0.7 * std.smoothstep(-0.5, 0.6, lock), 1, 0);
  }
  return d.vec3f(0.27, 0, 0);
};

/** Towards the lamps that light the scenes: one key, high on the left, and a rim from behind. */
const KEY = d.vec3f(-0.48, 0.62, 0.62);
const RIM = d.vec3f(0.7, 0.35, -0.62);

/** Seconds each scene lasts. */
export const LASTS = [0, 5.6, 8.9, 9.6] as const;
/** Seconds into its scene the whale blows, and the drops it blows. */
const BLOWS = 4.1;
const DROPS = 40;

/**
 * Where the subject is, which way its nose points, its bank and its size, `t` seconds in. On a
 * `tall` board it is larger and travels steeply, along the longer side.
 */
function posed(which: number, t: number, tall: boolean) {
  if (which === PLANE) {
    // It takes off across the board and hangs there, rolling from side to side
    const s = t / LASTS[PLANE];
    const coming = (1 - Math.min(s / 0.3, 1)) ** 2;
    const climb = tall ? 0.7 : 0.22;
    return {
      at: [
        (tall ? 0.7 : 1.6) - s * 0.9 + coming * 15,
        -1 + s * 0.6 - coming * (tall ? 10 : 5),
        -2.5,
      ],
      nose: [-1, climb, tall ? 0.34 : 0.62],
      bank: (tall ? 0.15 : 0.5) + (tall ? 0.2 : 0.3) * Math.sin(s * 6),
      scale: tall ? 1.5 : 1.35,
      reach: 4.8,
    };
  }
  if (which === WHALE) {
    const steep = tall ? 0.75 : 0;
    return {
      at: [(tall ? 0.35 : 2.1) - t * 0.09, (tall ? -1.6 : -0.7) + Math.sin(t * 0.7) * 0.1, -1.6],
      nose: [-1, steep + 0.06 * Math.cos(t * 0.8), 0.46 + 0.12 * Math.sin(t * 0.6)],
      bank: -0.14 + 0.1 * Math.sin(t * 0.7),
      scale: 1.3,
      reach: 5.6,
    };
  }
  return {
    at: [tall ? 0.3 : 2.5, tall ? -0.3 : 0.1, -0.9],
    // Its head keeps still, for the reels to settle: only the eyes and brows move
    nose: [tall ? 0.05 : -0.1, 0, 1],
    bank: 0.03,
    scale: tall ? 1.5 : 1.08,
    reach: 8,
  };
}

export type Shows = ReturnType<typeof createShows>;

/** What the scenes are drawn into, `TILE` texels a module of the board. */
export function createStage(root: TgpuRoot, grid: () => Grid) {
  const size = {
    get width() {
      return grid().columns * TILE.x;
    },
    get height() {
      return grid().rows * TILE.y;
    },
  };
  return targets.create(root, size, { scene: { format: 'rgba8unorm', sampled: true } });
}

/**
 * The scenes behind the board, marched once per texel. Each module marches the scene it takes part
 * in, so a wave can run from one scene to the next. A texel holds how bright the scene is, how
 * amber, and whether it covers the timetable.
 */
export function createShows(
  root: TgpuRoot,
  scene: Target<{ format: 'rgba8unorm'; sampled: true }>,
  modules: TgpuReadonly<d.WgslArray<typeof Module>>,
  grid: () => Grid,
) {
  const uniform = root.createUniform(Staging);
  const poses = [0, 1, 2, 3].map(() => ({
    at: d.vec3f(0, 0, -200),
    right: d.vec3f(1, 0, 0),
    up: d.vec3f(0, 1, 0),
    nose: d.vec3f(0, 0, 1),
    scale: 1,
    reach: 0,
  }));
  const face = { look: d.vec2f(), startled: 0, shut: 0 };
  const half = d.vec2f(1);
  const since = [0, 0, 0, 0];

  /** How each drop of the whale's breath leaves: its velocity, when, and its radius. */
  const drops = root.createReadonly(
    d.arrayOf(d.vec4f, DROPS),
    Array.from({ length: DROPS }, (_, k) => {
      // A jet that parts into two arcs, one either side
      const parted = Math.min((2.2 * k) / DROPS, 1) * (0.55 + 0.45 * ((k * 0.618) % 1));
      const aside = k % 2 ? parted : -parted;
      const kick = 0.72 + 0.28 * ((k * 0.755) % 1);
      const high = 3.6 * kick * (1 - 0.18 * aside * aside);
      return d.vec4f(aside * 2.8, high, (k / DROPS) * 1.6, 0.13 + 0.08 * ((k * 0.57) % 1));
    }),
  );

  /** The whale's breath at a point of the plane it blows in: a jet that rains back as amber drops. */
  const breathAt = (point: d.v3f, which: number) => {
    'use gpu';
    const age = staging.$.spout.w;
    if (which !== WHALE || age < 0 || age > 5) return d.vec4f();
    const at = point.xy - staging.$.spout.xy;
    if (std.abs(at.x) > 0.5 + age * 2.4 || at.y > 3.8) return d.vec4f();
    const top = 1.85 * std.saturate(age * 3);
    // A tall board has less room beside the jet
    const spread = std.min(staging.$.half.x / 6.4, 1);
    const foot = std.max(age - 1.2, 0) * 3;
    let light =
      std.smoothstep(0.17 + at.y * 0.07, 0.06, std.abs(at.x)) *
      std.step(0, at.y) *
      std.step(foot, at.y) *
      std.step(at.y, top);
    for (let k = 0; k < DROPS; k++) {
      const drop = drops.$[k];
      const t = age - drop.z;
      if (t > 0) {
        const leaving = d.vec2f(drop.x * spread, drop.y);
        const now = leaving * t - d.vec2f(0, 1.65 * t * t);
        const along = leaving - d.vec2f(0, 3.3 * t);
        const back = std.saturate(std.dot(at - now, along) / std.dot(along, along) + 0.22) - 0.22;
        const apart = std.length(at - now - along * std.min(back, 0));
        light = std.max(light, std.smoothstep(drop.w * 1.3, drop.w * 0.5, apart));
      }
    }
    // What falls on its back stays there
    if (light < 0.15 || (at.y < 0 && at.x > -2.9)) return d.vec4f();
    return d.vec4f(light, 1, 1, 1);
  };

  const march = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
    'use gpu';
    const at = d.vec2u(uv * d.vec2f(staging.$.grid));
    const which = modules.$[at.y * staging.$.grid.x + at.x].show;
    if (which === FLIGHTS) return d.vec4f();

    const ndc = (uv * 2 - 1) * d.vec2f(1, -1);
    const origin = d.vec3f(0, 0, EYE);
    const ray = std.normalize(d.vec3f(ndc * staging.$.half, -EYE));
    const scale = staging.$.poses[which].scale;
    const middle = d.vec3f(staging.$.poses[which].at);
    const reach = staging.$.poses[which].reach * scale;
    const towards = std.dot(middle - origin, ray);
    const beside = std.length(origin + ray * towards - middle);
    const blown = breathAt(origin + ray * ((staging.$.spout.z - EYE) / ray.z), which);
    if (beside > reach) return blown;

    let far = std.max(towards - reach, 0.05);
    let closest = d.f32(1);
    let hit = false;
    for (let i = 0; i < STEPS; i++) {
      const apart = subjectAt(toLocal(origin + ray * far, which), which) * scale;
      closest = std.min(closest, apart / far);
      if (apart < NEAR * far) {
        hit = true;
        break;
      }
      far += apart;
      if (far > towards + reach || far > FAR) break;
    }
    // A dark margin keeps the timetable off the silhouette
    if (!hit) {
      if (blown.z > 0) return blown;
      return d.vec4f(0, 0, std.step(closest, 0.04), 1);
    }

    const p = toLocal(origin + ray * far, which);
    const n = normalAt(p, which);
    const eye = facing(ray * -1, which);
    let paint = d.vec3f();
    if (which === PLANE) {
      paint = paintPlane(p);
    } else if (which === WHALE) {
      paint = paintWhale(p);
    } else {
      paint = paintFace(p);
    }
    let lamp = d.vec3f(KEY);
    // The face holds still while its lamp goes round it
    if (which === FACE) lamp.x = std.sin(staging.$.seconds * 0.5) * 0.9;
    const key = std.saturate(std.dot(n, facing(std.normalize(lamp), which)) * 0.85 + 0.15);
    const rim = std.saturate(std.dot(n, facing(std.normalize(RIM), which)) + 0.1);
    const edge = std.pow(1 - std.saturate(std.dot(n, eye)), 3);
    const lit = paint.x * (0.14 + key * 0.95) + rim * 0.3 * paint.x + edge * 0.5;
    return d.vec4f(std.saturate(std.max(lit, paint.z)), paint.y, 1, 1);
  });
  const pipeline = root.with(staging, uniform).createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: march,
    targets: { format: 'rgba8unorm' },
  });

  return {
    /** What the face does, for the director to set. */
    face,

    /** Where on the board, in its world units, the nose of a scene's subject is. */
    noseOf(which: number): [number, number] {
      const { at, nose, scale } = poses[which]!;
      const { columns, rows } = grid();
      const near = EYE / (EYE - at.z - nose.z * scale * 3);
      return [
        (((at.x + nose.x * scale * 3) * near) / half.x) * columns * PITCH.x * 0.5,
        (((at.y + nose.y * scale * 3) * near) / half.y) * rows * 0.5,
      ];
    },

    /** Starts a scene over, as a wave brings it. */
    start(which: number, time: number) {
      since[which] = time;
    },

    record(frame: Frame) {
      const { columns, rows } = grid();
      const aspect = (columns * PITCH.x) / rows;
      half.y = Math.max(HALF, LEAST_WIDE / aspect);
      half.x = half.y * aspect;
      for (const which of [PLANE, WHALE, FACE]) {
        const t = frame.time - since[which]! + LEAD;
        const { at, nose, bank, scale, reach } = posed(which, t, aspect < 1);
        const pose = poses[which]!;
        pose.at = d.vec3f(at[0]!, at[1]!, at[2]!);
        pose.scale = scale;
        pose.reach = reach;
        vec3.normalize(nose, pose.nose);
        vec3.normalize(vec3.cross([Math.sin(bank), Math.cos(bank), 0], pose.nose), pose.right);
        vec3.cross(pose.nose, pose.right, pose.up);
      }
      // The blowhole is on top of the head
      const whale = poses[WHALE]!;
      const hole = [0, 1, 2].map(
        (k) => whale.at[k]! + (whale.up[k]! * 0.95 + whale.nose[k]! * 1.35) * whale.scale,
      ) as [number, number, number];
      uniform.write({
        grid: d.vec2u(columns, rows),
        half,
        seconds: frame.time + LEAD,
        look: face.look,
        startled: face.startled,
        shut: face.shut,
        spout: d.vec4f(...hole, frame.time - since[WHALE]! + LEAD - BLOWS),
        poses,
      });
      const pass = frame.encoder.beginRenderPass({
        colorAttachments: { view: scene.view },
      });
      pipeline.with(pass).draw(3);
      pass.end();
    },
  };
}

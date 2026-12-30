import { targets, unfilled, type Frame } from '@typegpu/kit';
import { opSmoothDifference, opSmoothUnion, sdCapsule, sdSphere } from '@typegpu/sdf';
import { common, d, std, tgpu, type TgpuReadonly, type TgpuRoot } from 'typegpu';
import { vec3 } from 'wgpu-matrix';
import { TILE, type Module } from './board.ts';
import { FACE, FLIGHTS, PLANE, WHALE, type Grid } from './flights.ts';

/** The eye's distance from the board's plane, and half the view's height there. */
const EYE = 10;
const HALF = 3.2;
/** The least half-width shown at the board's plane, so that a tall board fits the scene. */
const WIDE = 4.6;
/** Seconds a scene runs ahead of the board, about what a reel takes to reach a new flap. */
const LEAD = 0.42;
const STEPS = 56;
const FAR = 90;

/** A subject's place, and which way its right, up and nose point. */
const Pose = d.struct({ at: d.vec3f, right: d.vec3f, up: d.vec3f, nose: d.vec3f, scale: d.f32 });

const Show = d.struct({
  /** Modules on the board, across and down. */
  grid: d.vec2u,
  /** World units half the board spans at its plane. */
  half: d.vec2f,
  seconds: d.f32,
  /** Where the face looks, from -1 to 1. */
  look: d.vec2f,
  /** 1 with the face's eyes shut. */
  blink: d.f32,
  /** Where each scene's subject is, by its number. */
  poses: d.arrayOf(Pose, 4),
});

/** What the scenes read, filled by `createShows`. */
const show = tgpu.accessor(Show, unfilled('`show`', 'shows', 'the scenes'));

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
  return std.sin(x * 0.75 + show.$.seconds * 1.6) * back * back * 0.95 + back * 0.12;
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
  const beat = std.sin(show.$.seconds * 1.1) * 0.25 - 0.55;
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
      2.15,
      1.35,
      0.95,
      0.3,
      0.1,
    ),
    0.2,
  );
  const hump = ellipsoid(p - d.vec3f(0, 0.72, -1.05), d.vec3f(0.12, 0.26, 0.36));
  return opSmoothUnion(shape, hump, 0.25);
};

const EYES = d.vec3f(0.74, 0.3, 1.28);
const EYEBALL = 0.54;
/** The rims of its spectacles. */
const RIMS = 0.69;

/** The face, looking along +z, about 5 tall. */
const faceAt = (p: d.v3f) => {
  'use gpu';
  const s = d.vec3f(std.abs(p.x), p.y, p.z);
  let shape = ellipsoid(p - d.vec3f(0, 0.55, -0.2), d.vec3f(1.72, 2.05, 1.85));
  shape = opSmoothUnion(
    shape,
    ellipsoid(p - d.vec3f(0, -1.05, 0.22), d.vec3f(1.16, 1.25, 1.2)),
    0.7,
  );
  shape = opSmoothUnion(
    shape,
    ellipsoid(s - d.vec3f(0.86, -0.42, 1.02), d.vec3f(0.42, 0.36, 0.36)),
    0.35,
  );
  shape = opSmoothDifference(shape, sdSphere(s - d.vec3f(0.66, 0.26, 1.78), 0.44), 0.3);
  // Brows, raised as it wonders
  const worry = show.$.look.y * 0.1;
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
    ellipsoid(p - d.vec3f(0, -1.13, 1.42), d.vec3f(0.56, 0.12, 0.3)),
    0.1,
  );
  shape = opSmoothUnion(
    shape,
    ellipsoid(p - d.vec3f(0, -1.4, 1.36), d.vec3f(0.46, 0.14, 0.32)),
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
  // Lids over the eyeballs, which close as it blinks
  const eye = s - EYES;
  const open = std.mix(0.3, -0.42, show.$.blink) + show.$.look.y * 0.06;
  const lid = std.max(std.abs(std.length(eye) - EYEBALL - 0.05) - 0.035, open - eye.y);
  const rim = d.vec2f(
    std.length(s.xy - EYES.xy * d.vec2f(1.06, 1)) - RIMS,
    s.z - 1.86 + s.x * 0.12,
  );
  const bridge = sdCapsule(s, d.vec3f(0, 0.42, 1.9), d.vec3f(0.14, 0.36, 1.86), 0.09);
  const glasses = std.min(std.length(rim) - 0.12, bridge);
  return std.min(std.min(std.min(shape, glasses), sdSphere(eye, EYEBALL)), lid);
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
  const pose = Pose(show.$.poses[which]);
  const from = (point - pose.at) / pose.scale;
  return d.vec3f(std.dot(from, pose.right), std.dot(from, pose.up), std.dot(from, pose.nose));
};

const facing = (v: d.v3f, which: number) => {
  'use gpu';
  const pose = Pose(show.$.poses[which]);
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
  let light = std.mix(0.36, 1, belly);
  const pleats = std.smoothstep(-0.1, 0.35, std.sin(std.atan2(p.x, -p.y) * 11));
  if (p.z > -0.6 && p.z < 2.9 && p.x < 1.35) light *= std.mix(1, 0.02 + 0.98 * pleats, belly);
  const eye = std.length(p - d.vec3f(1.12, 0.08, 1.72));
  if (eye < 0.4) light = 0;
  if (eye < 0.24) return d.vec3f(1, 1, 1);
  return d.vec3f(light, 0, 0);
};

const paintFace = (p: d.v3f) => {
  'use gpu';
  const s = d.vec3f(std.abs(p.x), p.y, p.z);
  const eye = p - d.vec3f(EYES.x * std.sign(p.x), EYES.yz);
  const rim = std.length(
    d.vec2f(std.length(s.xy - EYES.xy * d.vec2f(1.06, 1)) - RIMS, s.z - 1.86 + s.x * 0.12),
  );
  if (rim < 0.135 || (s.x < 0.15 && s.z > 1.82 && s.y > 0.3)) return d.vec3f(1, 1, 0.7);
  if (std.length(eye) < EYEBALL + 0.012) {
    const look = std.normalize(d.vec3f(show.$.look * d.vec2f(0.7, 0.55), 1));
    const off = std.length(std.normalize(eye) - look);
    if (std.length(eye / EYEBALL - look - d.vec3f(-0.14, 0.16, 0)) < 0.13) return d.vec3f(1, 0, 1);
    if (off < 0.52) return d.vec3f(0, 0, 0);
    return d.vec3f(1, 0, 1);
  }
  if (std.length(eye) < EYEBALL + 0.12) return d.vec3f(0.12, 0, 0);
  // Brows, the line between the lips, and hair
  if (s.y > 1.02 && s.y < 1.32 && s.z > 1.1 && s.x > 0.22 && s.x < 1.25) return d.vec3f(0.03, 0, 0);
  if (std.abs(s.y + 1.265) < 0.035 && s.x < 0.6 && s.z > 1) return d.vec3f(0.02, 0, 0);
  if (s.y > 1.75 - s.x * 0.25 - std.max(0.4 - s.z, 0) * 0.8 && s.x < 1.9) {
    return d.vec3f(0.35 + 0.65 * std.smoothstep(-0.2, 0.6, std.sin(p.x * 7 + s.y * 2)), 0, 0);
  }
  return d.vec3f(0.4, 0, 0);
};

/** Towards the lamps that light the scenes: one key, high on the left, and a rim from behind. */
const KEY = d.vec3f(-0.48, 0.62, 0.62);
const RIM = d.vec3f(0.7, 0.35, -0.62);

/** Seconds each scene lasts. */
export const LASTS = [0, 8.5, 11, 11] as const;

/** Where the subject is, which way its nose points, its bank and its size, `t` seconds in. */
function posed(which: number, t: number, blink: { look: d.v2f }) {
  if (which === PLANE) {
    // It comes out of the distance, hangs a moment as it banks, and leaves over the viewer
    const s = t / LASTS[PLANE];
    const near = -34 * (1 - Math.min(s / 0.4, 1)) ** 2 - 2 + Math.max(s - 0.52, 0) ** 2 * 60;
    const away = Math.max(s - 0.52, 0) ** 2;
    return {
      at: [2.6 - s * 4 - away * 9, 0.9 - s * 1.2 + away * 10, near],
      nose: [-0.52 - 0.25 * Math.sin(s * 3), 0.05 + away, 1],
      bank: 0.42 * Math.sin(s * 5 - 0.6),
      scale: 1.6,
    };
  }
  if (which === WHALE) {
    const gone = Math.max(t - 5.6, 0);
    return {
      at: [0.75 - t * 0.12 - gone * gone * 0.55, 0.3 + Math.sin(t * 0.7) * 0.12, -1.6],
      nose: [-1, 0.06 * Math.cos(t * 0.8), 0.46 + 0.14 * Math.sin(t * 0.6)],
      bank: -0.14 + 0.1 * Math.sin(t * 0.7),
      scale: 1.55,
    };
  }
  return {
    at: [0, -0.1, -0.9],
    nose: [blink.look.x * 0.13, blink.look.y * 0.07, 1],
    bank: 0.03 * Math.sin(t * 0.5),
    scale: 1.22,
  };
}

export type Shows = ReturnType<typeof createShows>;

/**
 * The scenes behind the board, marched once per texel at `TILE` texels a module. Each module
 * marches the scene it takes part in, so a wave can run from one scene to the next. A texel holds
 * how bright the scene is, how amber, and whether it covers the timetable.
 */
export function createShows(root: TgpuRoot, grid: () => Grid) {
  const size = {
    get width() {
      return grid().columns * TILE.x;
    },
    get height() {
      return grid().rows * TILE.y;
    },
  };
  const screen = targets.create(root, size, {
    scene: { format: 'rgba8unorm', sampled: true },
  });
  const uniform = root.createUniform(Show);
  const poses = [0, 1, 2, 3].map(() => ({
    at: d.vec3f(0, 0, -200),
    right: d.vec3f(1, 0, 0),
    up: d.vec3f(0, 1, 0),
    nose: d.vec3f(0, 0, 1),
    scale: 1,
  }));
  const look = d.vec2f();
  const since = [0, 0, 0, 0];

  const createPipeline = (modules: TgpuReadonly<d.WgslArray<typeof Module>>) => {
    const march = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
      'use gpu';
      const at = d.vec2u(uv * d.vec2f(show.$.grid));
      const which = modules.$[at.y * show.$.grid.x + at.x].show;
      if (which === FLIGHTS) return d.vec4f();

      const ndc = (uv * 2 - 1) * d.vec2f(1, -1);
      const origin = d.vec3f(0, 0, EYE);
      const ray = std.normalize(d.vec3f(ndc * show.$.half, -EYE));
      const scale = show.$.poses[which].scale;
      const middle = d.vec3f(show.$.poses[which].at);
      // Nothing of a subject is farther from its middle than this
      const reach = 5 * scale;
      const towards = std.dot(middle - origin, ray);
      const beside = std.length(origin + ray * towards - middle);
      if (beside > reach) return d.vec4f();

      let far = std.max(towards - reach, 0.05);
      let closest = d.f32(1);
      let hit = false;
      for (let i = 0; i < STEPS; i++) {
        const apart = subjectAt(toLocal(origin + ray * far, which), which) * scale;
        closest = std.min(closest, apart / far);
        if (apart < 0.004 * far * 0.3) {
          hit = true;
          break;
        }
        far += apart;
        if (far > towards + reach || far > FAR) break;
      }
      // A dark margin keeps the timetable off the silhouette
      if (!hit) return d.vec4f(0, 0, std.step(closest, 0.034), 1);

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
      const key = std.saturate(std.dot(n, facing(std.normalize(KEY), which)) * 0.85 + 0.15);
      const rim = std.saturate(std.dot(n, facing(std.normalize(RIM), which)) + 0.1);
      const edge = std.pow(1 - std.saturate(std.dot(n, eye)), 3);
      const lit = paint.x * (0.14 + key * 0.95) + rim * 0.3 * paint.x + edge * 0.5;
      return d.vec4f(std.saturate(std.max(lit, paint.z)), paint.y, 1, 1);
    });
    return root.with(show, uniform).createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: march,
      targets: { format: 'rgba8unorm' },
    });
  };

  return {
    scene: screen.scene,
    look,
    createPipeline,

    /** Starts a scene over, as a wave brings it. */
    start(which: number, time: number) {
      since[which] = time;
    },

    record(frame: Frame, pipeline: ReturnType<typeof createPipeline>) {
      const { columns, rows } = grid();
      const aspect = (columns * 0.66) / rows;
      const high = Math.max(HALF, WIDE / aspect);
      for (const which of [PLANE, WHALE, FACE]) {
        const t = frame.time - since[which]! + LEAD;
        const { at, nose, bank, scale } = posed(which, t, { look });
        const pose = poses[which]!;
        pose.at = d.vec3f(at[0]!, at[1]!, at[2]!);
        pose.scale = scale;
        vec3.normalize(nose, pose.nose);
        vec3.normalize(vec3.cross([Math.sin(bank), Math.cos(bank), 0], pose.nose), pose.right);
        vec3.cross(pose.nose, pose.right, pose.up);
      }
      const nap = (frame.time * 0.23) % 1;
      uniform.write({
        grid: d.vec2u(columns, rows),
        half: d.vec2f(high * aspect, high),
        seconds: frame.time + LEAD,
        look,
        blink: nap < 0.1 ? Math.sin((nap / 0.1) * Math.PI) : 0,
        poses,
      });
      const pass = frame.encoder.beginRenderPass({
        colorAttachments: { view: screen.scene.view },
      });
      pipeline.with(pass).draw(3);
      pass.end();
    },
  };
}

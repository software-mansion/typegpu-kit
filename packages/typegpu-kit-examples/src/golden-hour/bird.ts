import { d, std, type TgpuUniform } from 'typegpu';
import { Fan } from './plumes.ts';

export const FANS = 3;

/** The sitter's joints in metres, its feet on the ground and the camera towards +z. */
export const Bird = d.struct({
  centre: d.vec3f,
  /** How closed the upper lids are, 0 to 1. */
  lid: d.f32,
  size: d.vec3f,
  /** How far the lower lids are pushed up, 0 to 1. */
  low: d.f32,
  bend: d.vec3f,
  /** How open the beak is. */
  beak: d.f32,
  head: d.vec3f,
  /** How far it has run into a puddle, 0 to 1. */
  melt: d.f32,
  headRight: d.vec3f,
  gazeX: d.f32,
  headUp: d.vec3f,
  gazeY: d.f32,
  /** How far one eye alone is open, in a rage, 0 to 1. */
  glare: d.f32,
  headForward: d.vec3f,
  time: d.f32,
  elbowA: d.vec3f,
  elbowB: d.vec3f,
  handA: d.vec3f,
  handB: d.vec3f,
  kneeA: d.vec3f,
  kneeB: d.vec3f,
  footA: d.vec3f,
  footB: d.vec3f,
  fans: d.arrayOf(Fan, FANS),
});

const EYE = d.vec3f(0.108, 0.05, 0.128);
const EYE_SIZE = 0.1;
const LID = 0.108;

const smin = (a: number, b: number, k: number) => {
  'use gpu';
  const h = std.max(k - std.abs(a - b), 0) / k;
  return std.min(a, b) - h * h * k * 0.25;
};

const stick = (p: d.v3f, a: d.v3f, b: d.v3f, thick: number, thin: number) => {
  'use gpu';
  const along = b - a;
  const h = std.saturate(std.dot(p - a, along) / std.max(std.dot(along, along), 1e-8));
  return std.length(p - a - along * h) - std.mix(thick, thin, h);
};

const egg = (p: d.v3f, size: d.v3f) => {
  'use gpu';
  const k = std.length(p / size);
  return (k * (k - 1)) / std.max(std.length(p / (size * size)), 1e-4);
};

/** Distance to a curve from `a` to `c` that bends towards `b`, thinner as it goes. */
const curve = (p: d.v3f, a: d.v3f, b: d.v3f, c: d.v3f, thick: number, thin: number) => {
  'use gpu';
  const first = b - a;
  const second = a - b * 2 + c;
  let t = std.saturate(std.dot(p - a, c - a) / std.dot(c - a, c - a));
  for (let i = 0; i < 3; i++) {
    const at = a + first * (2 * t) + second * (t * t);
    const slope = first * 2 + second * (2 * t);
    t = std.saturate(t + std.dot(p - at, slope) / std.max(std.dot(slope, slope), 1e-4));
  }
  const at = a + first * (2 * t) + second * (t * t);
  return std.length(p - at) - std.mix(thick, thin, t);
};

/** Distance to the tongue, in the head's space, which hangs out of a beak that gapes. */
const tongue = (q: d.v3f, beak: number) => {
  'use gpu';
  const out = std.saturate(beak * 1.6 - 0.5);
  const root = d.vec3f(0, -0.06, 0.2);
  const middle = root + d.vec3f(0.012, -0.045, 0.13) * out;
  const tip = middle + d.vec3f(0.03, -0.15, 0.03) * out;
  return (
    std.min(stick(q, root, middle, 0.03, 0.036), stick(q, middle, tip, 0.036, 0.042)) +
    0.03 * (1 - out)
  );
};

/** Distances to the feathers, the horn, the eyes and their lids. */
export const Parts = d.struct({ down: d.f32, horn: d.f32, eye: d.f32, lid: d.f32 });

/** The sitter as a distance field over joints that the CPU poses. */
export function createBird(bird: TgpuUniform<typeof Bird>) {
  const inHead = (v: d.v3f) => {
    'use gpu';
    const b = bird.$;
    return d.vec3f(std.dot(v, b.headRight), std.dot(v, b.headUp), std.dot(v, b.headForward));
  };

  const partsAt = (p: d.v3f) => {
    'use gpu';
    const b = bird.$;
    const c = b.centre;
    const s = b.size;
    // The body, its rump and its chest
    let down = egg(p - c, s);
    down = smin(
      down,
      std.length(p - c - d.vec3f(0, s.y * 0.22, s.z * 0.4)) - std.min(s.x, s.y) * 0.72,
      0.16,
    );
    const root = c + d.vec3f(0, s.y * 0.5, s.z * 0.2);
    down = smin(down, curve(p, root, b.bend, b.head, 0.17, 0.095), 0.2);
    // Wings, whose tips are three long fingers
    const shoulder = d.vec3f(s.x * 0.74, s.y * 0.42, 0.02);
    const from = std.min(
      stick(p, c + shoulder * d.vec3f(-1, 1, 1), b.elbowA, 0.13, 0.1),
      stick(p, c + shoulder, b.elbowB, 0.13, 0.1),
    );
    const to = std.min(
      stick(p, b.elbowA, b.handA, 0.1, 0.035),
      stick(p, b.elbowB, b.handB, 0.1, 0.035),
    );
    down = smin(down, smin(from, to, 0.08), 0.07);
    if (b.melt > 0.01) {
      // It runs down over the salt
      const lobes =
        0.1 * std.sin(std.atan2(p.x, p.z) * 3 + 0.6) + 0.07 * std.sin(std.atan2(p.x, p.z) * 7);
      const pool = egg(
        p - d.vec3f(c.x * 0.4, 0, c.z + 0.2),
        d.vec3f(1.3 + lobes, 0.07, 0.86 + lobes) * std.max(b.melt, 0.05),
      );
      down = smin(down, pool, 0.2 * b.melt + 0.01);
    }
    let horn = std.min(
      std.min(
        stick(p, c + d.vec3f(-0.13, -s.y * 0.7, 0), b.kneeA, 0.036, 0.024),
        stick(p, b.kneeA, b.footA, 0.032, 0.022),
      ),
      std.min(
        stick(p, c + d.vec3f(0.13, -s.y * 0.7, 0), b.kneeB, 0.036, 0.024),
        stick(p, b.kneeB, b.footB, 0.032, 0.022),
      ),
    );
    horn = smin(
      horn,
      egg(p - b.footA - d.vec3f(-0.02, 0, 0.07), d.vec3f(0.085, 0.024, 0.13)),
      0.04,
    );
    horn = smin(horn, egg(p - b.footB - d.vec3f(0.02, 0, 0.07), d.vec3f(0.085, 0.024, 0.13)), 0.04);

    const q = inHead(p - b.head);
    const around = std.length(q - d.vec3f(0, 0, 0.1)) - 0.42;
    if (around > 0.12) {
      return Parts({
        down: std.min(down, around),
        horn,
        eye: around,
        lid: around,
      });
    }
    const m = d.vec3f(std.abs(q.x), q.yz);
    down = smin(down, egg(q, d.vec3f(0.215, 0.2, 0.205)), 0.09);
    // Cheeks
    down = smin(down, std.length(m - d.vec3f(0.11, -0.075, 0.1)) - 0.085, 0.06);
    const gape = b.beak * 0.16;
    const upper = smin(
      stick(q, d.vec3f(0, -0.01, 0.15), d.vec3f(0, 0.012, 0.31), 0.078, 0.052),
      stick(q, d.vec3f(0, 0.012, 0.31), d.vec3f(0, -0.085, 0.42), 0.052, 0.014),
      0.05,
    );
    const lower = stick(
      q,
      d.vec3f(0, -0.055, 0.15),
      d.vec3f(0, -0.085 - gape, 0.33 - gape * 0.3),
      0.052,
      0.026,
    );
    horn = std.min(horn, std.min(std.min(upper, lower), tongue(q, b.beak)));

    const e = m - EYE;
    const eye = std.length(e) - EYE_SIZE;
    const shell = std.length(e) - LID;
    const rage = b.glare * std.step(0, q.x);
    const edge = std.mix(0.1, -0.075, std.mix(b.lid, 0.3, rage));
    // Lids hang to the outside, and in a rage to the beak
    const drop = e.y + e.x * std.mix(0.32, -0.55, rage);
    let lid = std.max(shell, edge - drop);
    lid = std.min(lid, std.max(shell, e.y + 0.085 - b.low * 0.075));
    // Lashes, three to an eye
    const line = edge * 0.9;
    for (let i = 0; i < 3; i++) {
      const k = d.f32(i);
      const start = d.vec3f(0.062 + k * 0.014, line - 0.02 - k * 0.006, 0.088 - k * 0.03);
      const end = start + d.vec3f(0.045 + k * 0.012, 0.028 + k * 0.014, 0.04 - k * 0.022);
      lid = std.min(lid, stick(m - EYE, start, end, 0.0085, 0.003));
    }
    return Parts({ down, horn, eye, lid });
  };

  const gapAt = (p: d.v3f) => {
    'use gpu';
    const parts = partsAt(p);
    return std.min(std.min(parts.down, parts.horn), std.min(parts.eye, parts.lid));
  };

  return {
    partsAt,
    gapAt,
    inHead,
    normalAt: (p: d.v3f) => {
      'use gpu';
      const e = d.vec2f(1, -1) * 0.0012;
      return std.normalize(
        e.xyy * gapAt(p + e.xyy) +
          e.yyx * gapAt(p + e.yyx) +
          e.yxy * gapAt(p + e.yxy) +
          e.xxx * gapAt(p + e.xxx),
      );
    },
    /** The colour of the surface at `p`, whose nearest part is known. */
    paintAt: (p: d.v3f, parts: d.InferGPU<typeof Parts>) => {
      'use gpu';
      const b = bird.$;
      const q = inHead(p - b.head);
      const m = d.vec3f(std.abs(q.x), q.yz);
      const least = std.min(std.min(parts.down, parts.horn), std.min(parts.eye, parts.lid));
      if (parts.eye <= least) {
        const e = std.normalize(m - EYE);
        const side = std.sign(q.x);
        const look = std.normalize(d.vec3f(b.gazeX * side - 0.12, b.gazeY, 1));
        const away = std.length(e - look);
        let color = d.vec3f(0.93, 0.9, 0.86);
        color = std.mix(color, d.vec3f(0.03, 0.22, 0.26), std.smoothstep(0.66, 0.6, away));
        color = std.mix(color, d.vec3f(0.006), std.smoothstep(0.42, 0.37, away));
        return color;
      }
      if (parts.lid <= least) {
        const lash = std.step(LID + 0.004, std.length(m - EYE));
        return std.mix(d.vec3f(0.36, 0.12, 0.5), d.vec3f(0.02, 0.01, 0.03), lash);
      }
      if (parts.horn <= least) {
        if (tongue(q, b.beak) <= parts.horn + 1e-4) {
          return d.vec3f(0.95, 0.3, 0.4);
        }
        const tip = std.smoothstep(0.35, 0.39, q.z) * std.step(std.length(q), 0.6);
        return std.mix(d.vec3f(0.95, 0.2, 0.08), d.vec3f(0.05, 0.03, 0.05), tip);
      }
      const blush = std.smoothstep(0.1, 0.02, std.length(m - d.vec3f(0.175, -0.05, 0.125)));
      const base = std.mix(d.vec3f(0.86, 0.82, 0.78), d.vec3f(0.95, 0.4, 0.33), blush * 0.75);
      // Rows of scales, each a feather, over the body alone
      const from = p - b.centre;
      const row = from.y * 12;
      const turn = std.atan2(from.x, from.z) * 4.14;
      const line = std.floor(row);
      const shift = 0.5 * std.fract(line * 0.5) * 2;
      const cell = d.vec2f(std.fract(turn + shift) - 0.5, std.fract(row));
      const scale = std.length(d.vec2f(cell.x * 1.5, cell.y - 0.75)) - 0.62;
      const on =
        std.smoothstep(b.size.y * 1.1, b.size.y * 0.3, std.abs(from.y)) *
        std.smoothstep(1.2, 1.02, std.length(from.xz / b.size.xz)) *
        (1 - b.melt * 0.7);
      return base * (1 - 0.07 * on * std.smoothstep(-0.12, 0.08, scale));
    },
  };
}

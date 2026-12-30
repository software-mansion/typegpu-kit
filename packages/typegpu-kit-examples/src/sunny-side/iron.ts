import { d, std, type TgpuUniform } from 'typegpu';
import { PAN, Shot } from './shot.ts';

/** Materials a ray can meet. */
export const IRON = 0;
export const STEEL = 1;
export const SHELL = 2;
export const RAW = 3;

/** The handle: where it leaves the rim, its direction, length and half-thicknesses. */
const HANDLE = { turn: -0.62, length: 1.5, wide: 0.1, thick: 0.035, rise: 0.17 };
const ALONG = d.vec2f(Math.cos(HANDLE.turn), Math.sin(HANDLE.turn));
/** The spatula's blade: half its width, thickness and length, and its slots. */
const BLADE = d.vec3f(1.6, 0.022, 0.95);

export const Hit = d.struct({ away: d.f32, kind: d.i32 });

const box2 = (p: d.v2f, half: d.v2f, round: number) => {
  'use gpu';
  const q = std.abs(p) - half + round;
  return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - round;
};

const smin = (a: number, b: number, k: number) => {
  'use gpu';
  const h = std.max(k - std.abs(a - b), 0) / k;
  return std.min(a, b) - h * h * k * 0.25;
};

/** The skillet's wall, rim and handle as a distance field, without its flat floor. */
export const panField = (point: d.v3f) => {
  'use gpu';
  const flat = point.xz - PAN.middle;
  const r = std.length(flat);
  // The wall, a slanted sheet turned round the middle, thickest at its lip
  const foot = d.vec2f(PAN.floor, 0);
  const lean = d.vec2f(PAN.rim - PAN.floor, PAN.height);
  const from = d.vec2f(r, point.y) - foot;
  const share = std.saturate(std.dot(from, lean) / std.dot(lean, lean));
  const bow = std.sin(share * Math.PI) * 0.02;
  const wall = std.length(from - lean * share - d.vec2f(bow, 0)) - std.mix(0.03, 0.017, share);
  const lip = std.length(d.vec2f(r - PAN.rim, point.y - PAN.height)) - 0.026;

  const out = std.dot(flat, ALONG);
  const across = flat.x * -ALONG.y + flat.y * ALONG.x;
  const share2 = std.saturate((out - PAN.rim) / HANDLE.length);
  const wide = HANDLE.wide * (0.55 + 0.45 * share2 * share2 + 0.6 * (1 - share2) ** 8);
  const middle = PAN.height - 0.03 + HANDLE.rise * std.sin(share2 * 1.7);
  const slab = box2(d.vec2f(across, point.y - middle), d.vec2f(wide, HANDLE.thick), 0.03);
  const ends = std.abs(out - PAN.rim - HANDLE.length * 0.5) - HANDLE.length * 0.5;
  const hole = 0.045 - std.length(d.vec2f(out - PAN.rim - HANDLE.length * 0.86, across));
  const handle = std.max(std.max(slab, ends), hole);
  return smin(std.min(wall, lip), handle, 0.05);
};

/** Everything solid but the egg. */
export function createIron(shot: TgpuUniform<typeof Shot>) {
  const spatula = (point: d.v3f) => {
    'use gpu';
    const pose = shot.$.spatula;
    const q = point - pose.xyz;
    const c = std.cos(pose.w);
    const s = std.sin(pose.w);
    const p = d.vec3f(q.x, q.y * c - q.z * s, q.y * s + q.z * c);
    // Its front edge is thin, its corners round, and its back curls up into the handle
    const bend = std.max(0, -p.z - 0.55);
    const y = p.y - bend * bend * 0.8;
    const plan = box2(p.xz, BLADE.xz, 0.16);
    const cell = p.x - std.clamp(std.round(p.x / 0.5), -2, 2) * 0.5;
    const slot = box2(d.vec2f(cell, p.z), d.vec2f(0.085, 0.55), 0.084);
    const blade = std.max(std.max(plan, -slot), std.abs(y) - BLADE.y * std.mix(1, 0.3, std.saturate(p.z / 0.5 + 0.3)));
    const stem = std.max(
      std.length(d.vec2f(p.x, p.y - 0.05 - std.max(0, -p.z - 0.85) * 0.3)) - 0.11,
      std.max(p.z + 0.8, -p.z - 5),
    );
    return smin(blade, stem, 0.08) * 0.8;
  };

  /** Half a shell, open along a jagged edge. `side` is -1 for the left. */
  const shell = (point: d.v3f, side: number) => {
    'use gpu';
    const pose = shot.$.shells;
    const q = point - pose.xyz - d.vec3f(side * pose.w * 0.3, pose.w * 0.05, 0);
    const turn = side * pose.w * -1.1;
    const c = std.cos(turn);
    const s = std.sin(turn);
    const p = d.vec3f(q.x * c - q.y * s, q.x * s + q.y * c, q.z);
    const long = p * d.vec3f(0.8, 1, 1);
    const wall = std.abs(std.length(long) - 0.165) - 0.005;
    const jag = std.abs(std.fract(std.atan2(p.y, p.z) * 1.9) - 0.5) * 0.045;
    return std.max(wall, -side * p.x + jag - 0.01) * 0.75;
  };

  const drop = (point: d.v3f) => {
    'use gpu';
    const size = shot.$.drop.y;
    const q = point - d.vec3f(0, shot.$.drop.x, 0);
    return std.length(q * d.vec3f(1, 0.62, 1)) * 0.8 - size;
  };

  const field = (point: d.v3f) => {
    'use gpu';
    let away = panField(point);
    if (shot.$.spatula.y < 50) {
      away = std.min(away, spatula(point));
    }
    if (shot.$.shells.y < 50) {
      away = std.min(away, std.min(shell(point, d.f32(-1)), shell(point, d.f32(1))));
      away = std.min(away, drop(point));
    }
    return away;
  };

  return {
    field,

    /** What is nearest to a point on something solid. */
    kindAt: (point: d.v3f) => {
      'use gpu';
      let kind = d.i32(IRON);
      let away = panField(point);
      if (shot.$.spatula.y < 50) {
        const next = spatula(point);
        if (next < away) {
          away = next;
          kind = STEEL;
        }
      }
      if (shot.$.shells.y < 50) {
        const next = std.min(shell(point, d.f32(-1)), shell(point, d.f32(1)));
        if (next < away) {
          away = next;
          kind = SHELL;
        }
        if (drop(point) < away) {
          kind = RAW;
        }
      }
      return kind;
    },
  };
}

export type Iron = ReturnType<typeof createIron>;

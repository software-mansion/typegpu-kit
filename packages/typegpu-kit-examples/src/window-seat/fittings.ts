import { opSmoothUnion, sdCapsule, sdSphere } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { DUSK, ENGINE, type Light, type View } from './views.ts';

// What is bolted to the plane outside the glass, in metres from a window's middle: the engine that
// makes a seat cheap, and a wing with somebody on it

const STEPS = 56;
/** Metres the view is searched for them. */
const FAR = 26;

/** The engine: its axis runs along x at this height and distance, and its fan sits in from the lip. */
const NACELLE = { y: -0.5, z: -4.4, radius: 0.72, lip: -0.5, fan: -0.12, end: 2.6 };
/** How far the engine is toed towards the glass, in radians, so its fan shows. */
const TOE = 0.78;
const BLADES = 18;

const NOTHING = 0;
const METAL = 1;
const FAN = 2;
const FUR = 3;
const EYE = 4;
const PALE = 5;

/** Somebody on the wing. */
export const Guest = d.struct({
  /** Where it sits, from the window's middle, and its size. */
  seat: d.vec3f,
  size: d.f32,
  /** Which way it looks, right and up, and how far its lids are shut. */
  gaze: d.vec2f,
  blink: d.f32,
  /** Its raised arm, from 0 to 1, and the arm's swing. */
  wave: d.f32,
  swing: d.f32,
  /** Where the wing's middle crosses the view, in metres along the plane. */
  wing: d.f32,
  /** Where the engine stands along the plane, and the turn of its fan in radians. */
  engine: d.f32,
  fan: d.f32,
});

const Hit = d.struct({ away: d.f32, what: d.u32 });

const nearer = (a: d.Infer<typeof Hit>, away: number, what: number) => {
  'use gpu';
  if (away < a.away) return Hit({ away, what: d.u32(what) });
  return Hit(a);
};

/** A point in the engine's own axes, for an engine standing at `x`. */
const engineSpace = (p: d.v3f, x: number) => {
  'use gpu';
  const q = p - d.vec3f(x, NACELLE.y, NACELLE.z);
  const c = Math.cos(TOE);
  const s = Math.sin(TOE);
  return d.vec3f(q.x * c - q.z * s, q.y, q.x * s + q.z * c);
};

const engine = (q: d.v3f) => {
  'use gpu';
  const across = std.length(q.yz);
  const along = std.max((q.x - NACELLE.lip) / (NACELLE.end - NACELLE.lip), 0);
  // Fullest a third of the way back, with a rounded lip
  const body =
    NACELLE.radius * (1 - 0.32 * std.pow(std.abs(along - 0.3), 2) - 0.05 * std.exp(-along * 22));
  const ring = std.length(d.vec2f(q.x - NACELLE.lip - 0.06, across - body + 0.06)) - 0.06;
  const shell = std.max(std.max(across - body, NACELLE.lip + 0.06 - q.x), q.x - NACELLE.end);
  const mouth = std.max(across - body + 0.09 + (q.x - NACELLE.lip) * 0.05, q.x - NACELLE.fan);
  let hit = Hit({ away: std.min(std.max(shell, -mouth), ring), what: METAL });
  const spinner = std.length(d.vec2f(across, (q.x - NACELLE.fan) * 0.7)) - 0.16;
  hit = nearer(hit, std.max(std.abs(q.x - NACELLE.fan) - 0.02, across - body + 0.1), FAN);
  return nearer(hit, spinner, FAN);
};

/** The wing's thickness over its chord, swept back and raised towards its tip. */
const wing = (p: d.v3f, middleAt5: number) => {
  'use gpu';
  const out = -p.z;
  const run = std.saturate(out / 17);
  const chord = std.mix(1.9, 0.62, run);
  const middle = middleAt5 + (out - 5) * 0.3;
  const top = -0.98 + out * 0.055 + run * run * run * 0.5;
  const across = (p.x - middle) / chord;
  const camber = std.sqrt(std.max(1 - across * across, 0)) * (0.15 - 0.09 * run);
  const slab = std.length(
    std.max(
      d.vec3f(std.abs(p.x - middle) - chord, std.abs(p.y - top) - camber, out - 16.4),
      d.vec3f(),
    ),
  );
  const tip = d.vec3f(
    p.x - middle - (p.y - top) * 0.45,
    p.y - top - 0.8,
    out - 16.4 - (p.y - top) * 0.16,
  );
  const fin = std.length(std.max(std.abs(tip) - d.vec3f(0.42, 0.8, 0.03), d.vec3f()));
  return (std.min(slab, fin) - 0.012) * 0.8;
};

export type Fittings = ReturnType<typeof createFittings>;

/** Traces the engine and the wing, lit by the same sun and sky as the clouds behind them. */
export function createFittings(root: TgpuRoot) {
  const guest = root.createUniform(Guest);

  const creature = (p: d.v3f) => {
    'use gpu';
    const g = guest.$;
    const q = (p - g.seat) / g.size;
    // It turns its head to look, more than its body
    const lean = g.gaze.x * 0.5;
    const c = std.cos(lean);
    const s = std.sin(lean);
    const h = d.vec3f(q.x * c - q.z * s, q.y - 0.5, q.x * s + q.z * c);
    // Fur in two sizes of tuft, combed downwards
    const comb = d.vec3f(q.x * 74, q.y * 30 + std.abs(q.x) * 40, q.z * 74);
    const tuft =
      std.sin(comb.x + std.sin(comb.y * 1.7) * 1.6) * std.sin(comb.y) * std.sin(comb.z) * 0.0036 +
      std.sin(comb.x * 2.7) * std.sin(comb.y * 1.9 + comb.x) * 0.002;
    let body = std.length(q * d.vec3f(1, 0.82, 1) - d.vec3f(0, 0.09, 0)) - 0.3;
    body = opSmoothUnion(body, std.length(h * d.vec3f(0.94, 1.08, 1)) - 0.29, 0.1);
    const side = d.vec3f(std.abs(h.x), h.y, h.z);
    const ear = sdCapsule(
      side,
      d.vec3f(0.2, 0.18, 0),
      d.vec3f(0.36, 0.46, -0.03),
      0.055 - side.y * 0.06,
    );
    body = opSmoothUnion(body, ear, 0.07);
    const legs = d.vec3f(std.abs(q.x), q.y, q.z);
    body = opSmoothUnion(
      body,
      sdCapsule(legs, d.vec3f(0.14, -0.1, 0.18), d.vec3f(0.17, -0.34, 0.34), 0.075),
      0.06,
    );
    // One arm rests, the other waves
    body = opSmoothUnion(
      body,
      sdCapsule(q, d.vec3f(0.24, 0.16, 0.08), d.vec3f(0.36, -0.12, 0.2), 0.058),
      0.05,
    );
    const hand = std.mix(
      d.vec3f(-0.36, -0.12, 0.2),
      d.vec3f(-0.52 - g.swing * 0.12, 0.62, 0.12),
      g.wave,
    );
    body = opSmoothUnion(body, sdCapsule(q, d.vec3f(-0.24, 0.16, 0.08), hand, 0.058), 0.05);
    let hit = Hit({ away: body + tuft, what: FUR });
    hit = nearer(hit, sdSphere(side - d.vec3f(0.115, 0.035, 0.235), 0.098), EYE);
    const smile =
      std.length(d.vec2f(std.length(h.xy - d.vec2f(0, -0.02)) - 0.13, h.z - 0.262)) - 0.011;
    hit = nearer(hit, std.max(smile, h.y + 0.1), PALE);
    return Hit({ away: hit.away * g.size * 0.8, what: hit.what });
  };

  const field = (kind: number, p: d.v3f) => {
    'use gpu';
    if (kind === ENGINE) return engine(engineSpace(p, guest.$.engine));
    const hit = creature(p);
    return nearer(hit, wing(p, guest.$.wing), METAL);
  };

  const normalAt = (kind: number, p: d.v3f, e: number) => {
    'use gpu';
    const a = d.vec3f(1, -1, -1);
    const b = d.vec3f(-1, -1, 1);
    const c = d.vec3f(-1, 1, -1);
    const f = d.vec3f(1);
    return std.normalize(
      a * field(kind, p + a * e).away +
        b * field(kind, p + b * e).away +
        c * field(kind, p + c * e).away +
        f * field(kind, p + f * e).away,
    );
  };

  return {
    guest,

    /** Colour and coverage along a ray that left window `kind` at `from`, in the cabin's axes. */
    seen: (
      kind: number,
      view: d.Infer<typeof View>,
      light: d.Infer<typeof Light>,
      from: d.v3f,
      dir: d.v3f,
    ) => {
      'use gpu';
      if (kind !== ENGINE && kind !== DUSK) return d.vec4f();
      let t = d.f32(0);
      let what = d.u32(NOTHING);
      let closest = d.f32(1);
      for (let i = d.u32(0); i < STEPS; i++) {
        const hit = field(kind, from + dir * t);
        closest = std.min(closest, hit.away / (0.0016 * (t + 1.6)));
        if (hit.away < 0.0007 * (t + 1)) {
          what = hit.what;
          break;
        }
        t += hit.away;
        if (t > FAR) break;
      }
      if (what === NOTHING) return d.vec4f();

      const p = from + dir * t;
      const n = normalAt(kind, p, 0.002 + t * 0.0004);
      const sky = std.mix(light.sky, light.top, std.saturate(n.y * 0.5 + 0.5));
      const facing = std.saturate(std.dot(n, view.sunIn));
      const mirrored = std.reflect(dir, n);
      const rim = std.pow(1 - std.saturate(std.dot(n, dir * -1)), 4);
      let base = d.vec3f(0.62, 0.64, 0.67);
      let shine = d.f32(0.5);
      let glow = d.vec3f();
      if (what === METAL && kind === ENGINE) {
        const q = engineSpace(p, guest.$.engine);
        // A polished lip, a coral band and panel lines
        const lip = std.smoothstep(NACELLE.lip + 0.17, NACELLE.lip + 0.155, q.x);
        base = std.mix(d.vec3f(0.78, 0.76, 0.72), d.vec3f(0.5), lip);
        const band = std.smoothstep(0.01, 0, std.abs(q.x - 0.42) - 0.11);
        base = std.mix(base, d.vec3f(0.75, 0.13, 0.07), band);
        const seam = std.min(std.abs(q.x - 0.12), std.abs(q.x - 1.1));
        base *= 0.55 + 0.45 * std.smoothstep(0.004, 0.011, seam);
        const rivet = std.length(
          d.vec2f(std.abs(q.x - 0.12) - 0.035, (std.fract(std.atan2(q.y, q.z) * 14) - 0.5) * 0.08),
        );
        base *= 0.7 + 0.3 * std.smoothstep(0.005, 0.009, rivet);
        shine = 0.5 + lip * 0.9;
      }
      if (what === FAN) {
        const q = engineSpace(p, guest.$.engine).yz;
        const r = std.length(q);
        const turn = std.atan2(q.y, q.x) + guest.$.fan;
        const blade = std.fract((turn / (2 * Math.PI)) * BLADES + r * 1.1);
        base = d.vec3f(0.05 + 0.2 * blade * blade) * std.smoothstep(0.75, 0.3, r);
        base = std.mix(base, d.vec3f(0.12, 0.12, 0.14), std.smoothstep(0.17, 0.16, r));
        // The white swirl painted on a spinner
        const swirl = std.fract(turn / (2 * Math.PI) + r * 4);
        const paint =
          std.smoothstep(0.16, 0.14, r) * std.smoothstep(0.2, 0.16, std.abs(swirl - 0.5));
        base = std.mix(base, d.vec3f(0.9), paint);
        shine = 0.12;
      }
      if (what === METAL && kind === DUSK) {
        const middle = guest.$.wing - (p.z + 5) * 0.3;
        const line = std.min(
          std.abs(p.x - middle - 0.75),
          std.abs(std.fract(-p.z * 0.42) - 0.5) * 2,
        );
        base *= 0.36 + 0.14 * std.smoothstep(0.004, 0.02, line);
      }
      if (what === FUR) {
        base = std.mix(d.vec3f(0.085, 0.045, 0.12), d.vec3f(0.62, 0.36, 0.6), std.sqrt(rim) * 0.8);
        shine = 0.05;
      }
      if (what === PALE) base = d.vec3f(0.9, 0.82, 0.7);
      let color = base * (light.sun * (facing * 0.32) + sky * 0.95);
      const reflected = std.mix(light.sky, light.top, std.saturate(mirrored.y * 1.4 + 0.3));
      const spark = std.pow(std.saturate(std.dot(mirrored, view.sunIn)), 90) * 1.6;
      color += (reflected * 0.5 + light.sun * spark) * (shine * (0.16 + 0.84 * rim));
      color += light.sky * (rim * 0.5);
      if (what === EYE) {
        const g = guest.$;
        const look = std.normalize(d.vec3f(g.gaze * d.vec2f(0.75, 0.5), 1));
        const on = std.dot(n, look);
        const pupil = std.smoothstep(0.86, 0.89, on);
        const lid = std.smoothstep(-0.03, 0.03, n.y - 1.05 + g.blink * 2.1);
        const lamp = d.vec3f(1.5, 0.98, 0.22);
        glow = std.mix(lamp * (0.75 + 0.5 * on), d.vec3f(0.01), pupil);
        const gleam = std.smoothstep(
          0.93,
          0.96,
          std.dot(n, std.normalize(d.vec3f(-0.35, 0.5, 0.8))),
        );
        glow = std.mix(glow, d.vec3f(2), gleam);
        color = std.mix(glow, d.vec3f(0.05, 0.025, 0.07) + sky * 0.05, lid);
      }
      return d.vec4f(color, 1);
    },
  };
}

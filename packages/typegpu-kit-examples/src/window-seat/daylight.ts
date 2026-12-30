import { d, std } from 'typegpu';
import { WINDOWS } from './atmosphere.ts';
import { HALF, opening, PANE, seats, SHUT, type Shape } from './shape.ts';
import type { Meter } from './views.ts';

/** Metres a shaft's edge is soft over. */
const BLUR = 0.035;

/** What six skies and the airline's lamps throw into the cabin. */
export function createDaylight(
  { cabin }: Shape,
  { views, lights }: Meter,
  sample: (p: d.v3f) => d.v4f,
) {
  /** Share of window `index` open to the sun as seen from `p`, soft at its edges. */
  const sunThrough = (index: number, p: d.v3f) => {
    'use gpu';
    const view = views.$[index];
    const sun = view.sunIn;
    if (sun.z > -0.03) return d.f32(0);
    const t = (p.z - PANE) / -sun.z;
    if (t < 0.002) return d.f32(0);
    const q = p.xy + sun.xy * t - d.vec2f(view.x, 0);
    const soft = 0.0025 + t * 0.011;
    const past = std.smoothstep(soft, -soft, opening(q));
    const under = std.smoothstep(soft, -soft, q.y - view.edge);
    return past * under;
  };

  /** Light on a surface from every window: the sun's patch, the sky's glow and the bounce. */
  const lightAt = (p: d.v3f, n: d.v3f, open: number) => {
    'use gpu';
    let light = d.vec3f();
    for (let i = d.i32(0); i < WINDOWS; i++) {
      const view = views.$[i];
      const height = view.edge + HALF.y;
      const lamp = lights.$[i];
      const facing = std.dot(n, view.sunIn);
      if (facing > 0) {
        const lit = sunThrough(i, p + n * 0.003);
        if (lit > 0.004) {
          // Seats stand in each other's sun
          let clear = d.f32(1);
          let t = d.f32(0.03);
          for (let k = d.u32(0); k < 9; k++) {
            const near = seats(p + n * 0.004 + view.sunIn * t);
            clear = std.min(clear, (near * 26) / t);
            t += std.max(near, 0.028);
          }
          light += lamp.sun * (facing * 0.62 * lit * std.saturate(clear));
        }
      }
      const area = 2 * HALF.x * std.max(height, 0) * 0.92;
      const from = d.vec3f(view.x, (view.edge - HALF.y) * 0.5, PANE) - p;
      const far = std.dot(from, from);
      const towards = from / std.sqrt(far);
      const sky = lamp.sky + d.vec3f(0.5, 0.6, 1) * (view.flash * 1.6);
      const meets = std.saturate(std.dot(n, towards)) * std.saturate(-towards.z);
      light += sky * ((area * meets * 1.1) / (far + 0.035));
      // Sun that crossed the cabin and came back off whatever it landed on, warmer for it
      const entering = std.max(-view.sunIn.z, 0) * area;
      if (entering > 0) {
        const landed = d.vec3f(view.x, 0, 0) - view.sunIn * (1 / std.max(-view.sunIn.z, 0.25));
        const back = landed - p;
        const reach = std.dot(back, back);
        const cosine = std.saturate(std.dot(n, back / std.sqrt(reach)) * 0.7 + 0.3);
        light +=
          lamp.sun *
          d.vec3f(1, 0.84, 0.66) *
          ((entering * cosine * 0.095) / (reach * reach * 0.9 + 0.28));
      }
      // The glow close round an opening
      const around = p - d.vec3f(view.x, 0, 0.12);
      const spread = std.dot(around, around) + 0.05;
      light += sky * ((area * 0.03) / (spread * std.sqrt(spread)));
    }
    // The airline's mood lighting, from a cove over the bins and under the strip
    const lamps = cabin.$.lamps;
    const cove = std.saturate(0.5 + 0.5 * n.y) * 0.3 + 0.2 + std.exp(-std.abs(p.y - 0.5) * 7) * 0.5;
    light += d.vec3f(0.3, 0.2, 0.62) * (lamps * cove);
    light +=
      d.vec3f(0.95, 0.42, 0.3) *
      (lamps * 0.13 * std.saturate(0.4 - n.y) * std.smoothstep(0.1, -0.9, p.y));
    return light * (0.35 + 0.65 * open);
  };

  /** Sunlight caught by the haze between the eye and `reach`, found from chords, without steps. */
  const shafts = (eye: d.v3f, dir: d.v3f, reach: number) => {
    'use gpu';
    let caught = d.vec3f();
    for (let i = d.i32(0); i < WINDOWS; i++) {
      const view = views.$[i];
      const sun = view.sunIn;
      if (sun.z > -0.03 || view.edge < SHUT + 0.004) continue;
      // The ray's shadow on the glass along the sun is a line there: `a + b t`
      const a = eye.xy + sun.xy * ((eye.z - PANE) / -sun.z) - d.vec2f(view.x, 0);
      const b = dir.xy + sun.xy * (dir.z / -sun.z);
      const middle = d.vec2f(0, (view.edge - HALF.y) * 0.5);
      const half = d.vec2f(HALF.x, std.max((view.edge + HALF.y) * 0.5, 0.001)) + BLUR;
      const safe = d.vec2f(
        std.select(b.x, d.f32(1e-5), std.abs(b.x) < 1e-5),
        std.select(b.y, d.f32(1e-5), std.abs(b.y) < 1e-5),
      );
      const t1 = (middle - half - a) / safe;
      const t2 = (middle + half - a) / safe;
      const low = std.min(t1, t2);
      const high = std.max(t1, t2);
      // Corners go round with an ellipse a fifth wider than the opening
      const ea = a / (HALF * 1.2);
      const eb = safe / (HALF * 1.2);
      const qa = std.dot(eb, eb);
      const qb = std.dot(ea, eb);
      const disc = qb * qb - qa * (std.dot(ea, ea) - 1);
      if (disc <= 0) continue;
      const root1 = std.sqrt(disc);
      const start = std.max(std.max(low.x, low.y), std.max((-qb - root1) / qa, 0));
      const stop = std.min(std.min(high.x, high.y), std.min((-qb + root1) / qa, reach));
      // A ray that only grazes a shaft catches less than its length, which softens the edges
      const length = std.max(stop - start, 0);
      const chord = (length * length) / (length + 0.22);
      const mid = (start + stop) * 0.5;
      // The sun has a width, so a shaft seen along its side fades there
      const inside = std.smoothstep(
        d.vec2f(),
        d.vec2f(BLUR * 2.4),
        half - std.abs(a + b * mid - middle),
      );
      const p = eye + dir * mid;
      const drift = d.vec3f(0, cabin.$.time * 0.008, cabin.$.time * 0.013);
      const wisp = 0.5 + sample(p * d.vec3f(0.5, 0.8, 0.5) + drift).x;
      const mu = std.dot(dir, sun);
      const glow = 0.1 + 0.55 / std.pow(std.max(1.3 - 1.1 * mu, 0.1), 1.5);
      caught +=
        lights.$[i].sun *
        (chord * inside.x * inside.y * glow * wisp * std.exp(-std.max(p.z, 0) * 0.75));
    }
    return caught * (cabin.$.haze * 0.012);
  };

  return { lightAt, shafts };
}

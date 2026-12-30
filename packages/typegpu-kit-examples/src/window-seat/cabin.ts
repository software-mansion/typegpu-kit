import { opSmoothUnion, sdRoundedBox2d, sdRoundedBox3d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { WINDOWS } from './atmosphere.ts';
import { keepsake } from './keepsake.ts';
import type { Meter } from './views.ts';

// The cabin in metres: a wall of windows at z = 0, bins over it, pale seats in front of it, all
// lit by what comes through the glass

/** Metres from window to window, and from a window's middle to its opening's edges. */
export const PITCH = 0.56;
export const HALF = d.vec2f(0.185, 0.275);
const CORNER = 0.165;
/** The window right of the middle, x = 0. */
const MIDDLE = WINDOWS / 2;
/** Where the glass and the shades hang behind the wall. */
export const PANE = -0.085;
const SHADE = -0.042;
/** How far the wall's opening flares past the glass. */
const FLARE = 0.03;
/** A shade's lower edge, shut and open: a lip stays in reach. */
export const SHUT = -HALF.y - 0.004;
export const OPEN = HALF.y - 0.052;

/** The nearest the cabin comes to the camera, so rays can start there. */
export const FRONT = 0.7;
/** Where the plaques sit over the windows, and their half size. */
export const PLAQUE = { y: 0.427, half: d.vec2f(0.14, 0.047) };
/** The lit strip under the bins. */
export const STRIP = { y: 0.6, half: 0.043, z: 0.2 };
/** Metres of strip the sign's text covers. */
export const SIGN_WIDTH = 1.35;

const WALL = 1;
const BLIND = 2;
const LIP = 3;
const SEAT = 4;
const BIN = 5;
const TICKER = 6;
const TAG = 7;

export const Cabin = d.struct({
  /** Where the wall parts after a sale, and the metres the windows left and right of it slid. */
  split: d.f32,
  slides: d.vec2f,
  /** The last window left of the split. */
  last: d.i32,
  /** Where the sign's text is centred along the strip. */
  signX: d.f32,
  /** The text's size beside the strip's. */
  signScale: d.f32,
  /** The cabin's own lamps. */
  lamps: d.f32,
  time: d.f32,
  frost: d.f32,
  /** Haze that shows the sun's shafts. */
  haze: d.f32,
  /** The window sold, or -1, and how brightly its plaque blinks. */
  sold: d.f32,
  blink: d.f32,
  /** The consolation taped to a wall without a window: where it hangs, and its size from 0 to 1. */
  drawingX: d.f32,
  drawing: d.f32,
});

/** A point on the wall in its window's own axes, and which window it is, or -1 on blank wall. */
const Place = d.struct({ local: d.vec2f, index: d.i32 });

const Hit = d.struct({ away: d.f32, what: d.u32 });

const nearer = (a: d.Infer<typeof Hit>, away: number, what: number) => {
  'use gpu';
  if (away < a.away) return Hit({ away, what: d.u32(what) });
  return Hit(a);
};

/** How far the wall leans into the cabin at height `y`, as a fuselage does. */
const wallAt = (y: number) => {
  'use gpu';
  const up = std.max(std.abs(y) - 0.12, 0);
  return up * up * 0.42;
};

/** The window whose stretch of wall holds `x`. Outside 0 to 5 the wall is blank. */
const cellOf = (x: number) => {
  'use gpu';
  return d.i32(std.floor(x / PITCH)) + MIDDLE;
};

export const opening = (q: d.v2f) => {
  'use gpu';
  return sdRoundedBox2d(q, HALF, CORNER);
};

export interface Signs {
  /** `'use gpu'`: coverage of the sign's text at 0 to 1 across the strip. */
  readonly header: (uv: d.v2f) => number;
  /** `'use gpu'`: coverage of the seat, in x, and the price, in y, on a window's plaque. */
  readonly plaque: (index: number, uv: d.v2f) => d.v2f;
}

export type Room = ReturnType<typeof createRoom>;

/** The room's shape, surfaces and light. */
export function createRoom(
  root: TgpuRoot,
  meter: Meter,
  signs: Signs,
  sample: (p: d.v3f) => d.v4f,
) {
  const cabin = root.createUniform(Cabin);
  const { views, lights } = meter;

  const placeOf = (p: d.v2f) => {
    'use gpu';
    const c = cabin.$;
    const right = p.x > c.split;
    const along = p.x - std.select(c.slides.x, c.slides.y, right);
    const index = cellOf(along);
    const real = index >= 0 && index < WINDOWS && index > c.last === right;
    return Place({
      local: d.vec2f(along - PITCH * (std.floor(along / PITCH) + 0.5), p.y),
      index: std.select(d.i32(-1), index, real),
    });
  };

  const seats = (p: d.v3f) => {
    'use gpu';
    const x = p.x - PITCH * std.round(p.x / PITCH);
    const lean = x - (p.y + 0.6) * 0.15;
    const wing = (p.z - 0.4) / 0.22;
    const back = sdRoundedBox3d(
      d.vec3f(lean + wing * wing * 0.03, p.y + 0.76, p.z - 0.4),
      d.vec3f(0.052, 0.52, 0.22),
      0.05,
    );
    const head = sdRoundedBox3d(
      d.vec3f(lean + 0.014 + wing * wing * 0.05, p.y + 0.165, p.z - 0.4),
      d.vec3f(0.05, 0.1, 0.16),
      0.046,
    );
    const base = sdRoundedBox3d(
      p - d.vec3f(p.x - x - 0.24, -1.2, 0.4),
      d.vec3f(0.24, 0.1, 0.22),
      0.05,
    );
    return std.min(opSmoothUnion(back, head, 0.035), base) * 0.94;
  };

  const field = (p: d.v3f) => {
    'use gpu';
    const place = placeOf(p.xy);
    const x = place.local.x;
    const real = place.index >= 0;
    const out = std.select(d.f32(0.2), opening(place.local), real);
    const depth = p.z - wallAt(p.y);
    const flare = FLARE * std.smoothstep(-0.05, 0.004, p.z);
    let wall = std.max(depth, flare - out);
    // A raised rim round the opening
    const rim = std.length(d.vec2f(out - 0.041, depth + 0.004)) - 0.013;
    wall = opSmoothUnion(wall, std.select(d.f32(1), rim, real), 0.018);
    let hit = Hit({ away: wall, what: WALL });

    if (real) {
      const edge = views.$[place.index].edge;
      const blind = std.max(std.max(std.abs(p.z - SHADE) - 0.005, out - 0.012), edge - p.y);
      hit = nearer(hit, blind, BLIND);
      const lip = sdRoundedBox3d(
        d.vec3f(x, p.y - edge - 0.017, p.z - SHADE - 0.009),
        d.vec3f(0.07, 0.011, 0.012),
        0.009,
      );
      hit = nearer(hit, std.max(lip, out - 0.004), LIP);
    }
    // Plaques belong to seats, so they stay where they are when the windows slide
    if (p.x > -PITCH * MIDDLE && p.x < PITCH * MIDDLE) {
      const tag = sdRoundedBox3d(
        d.vec3f(p.x - PITCH * (std.floor(p.x / PITCH) + 0.5), p.y - PLAQUE.y, depth - 0.004),
        d.vec3f(PLAQUE.half, 0.007),
        0.006,
      );
      hit = nearer(hit, tag, TAG);
    }
    const strip = sdRoundedBox2d(
      d.vec2f(p.y - STRIP.y, p.z - STRIP.z * 0.5),
      d.vec2f(STRIP.half + 0.012, STRIP.z * 0.5),
      0.012,
    );
    hit = nearer(hit, strip, TICKER);
    const gap =
      0.006 * std.smoothstep(0.006, 0.002, std.abs(p.x - PITCH * 2 * std.round(p.x / (PITCH * 2))));
    const bin = sdRoundedBox2d(d.vec2f(p.y - 0.99, p.z - 0.2), d.vec2f(0.3, 0.32), 0.09) + gap;
    hit = nearer(hit, bin, BIN);
    return nearer(hit, seats(p), SEAT);
  };

  const normalAt = (p: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.0012;
    return std.normalize(
      e.xyy * field(p + e.xyy).away +
        e.yyx * field(p + e.yyx).away +
        e.yxy * field(p + e.yxy).away +
        e.xxx * field(p + e.xxx).away,
    );
  };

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
          ((entering * cosine * 0.15) / (reach * reach * 0.9 + 0.28));
      }
      // The glow close round an opening
      const around = p - d.vec3f(view.x, 0, 0.25);
      light += sky * ((area * 0.05) / (std.dot(around, around) + 0.16));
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
      const half = d.vec2f(HALF.x, std.max((view.edge + HALF.y) * 0.5, 0.001));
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
      const chord = std.max(stop - start, 0);
      const z = eye.z + dir.z * (start + stop) * 0.5;
      const mu = std.dot(dir, sun);
      const glow = 0.1 + 0.55 / std.pow(std.max(1.3 - 1.1 * mu, 0.1), 1.5);
      caught += lights.$[i].sun * (chord * glow * std.exp(-std.max(z, 0) * 0.75));
    }
    return caught * (cabin.$.haze * 0.012);
  };

  const surface = (what: number, p: d.v3f, n: d.v3f, dir: d.v3f, open: number) => {
    'use gpu';
    const c = cabin.$;
    const place = placeOf(p.xy);
    const index = std.max(place.index, 0);
    const local = place.local;
    const view = views.$[index];
    const grain = sample(p * 6.1).w - 0.5;
    let base = d.vec3f(0.74, 0.7, 0.66);
    let gloss = d.f32(0.12);
    let glow = d.vec3f();
    if (what === WALL) {
      const seam = std.abs(std.abs(local.x) - PITCH * 0.5);
      base *= 1 - 0.55 * std.smoothstep(0.0032, 0.001, seam);
      base *= 0.97 + grain * 0.1;
      if (c.drawing > 0) {
        const drawn = keepsake((p.xy - d.vec2f(c.drawingX, -0.01)) / std.max(c.drawing, 0.01));
        base = std.mix(base * (1 - 0.5 * drawn.under), drawn.color.xyz, drawn.color.w);
      }
      const dado = std.smoothstep(-0.52, -0.525, p.y);
      base = std.mix(base, d.vec3f(0.33, 0.19, 0.27) * (0.9 + grain * 0.5), dado);
    }
    if (what === BLIND) {
      const rib = std.fract((p.y - view.edge) * 22);
      const crease = std.smoothstep(0.16, 0, std.min(rib, 1 - rib));
      base = d.vec3f(0.8, 0.74, 0.66) * (1 - 0.2 * crease);
      // Thin plastic: daylight behind it comes through warm, most where the sun stands
      const lamp = lights.$[index];
      const through = lamp.sun * (std.max(-view.sunIn.z, 0) * 0.024) + lamp.sky * 0.05;
      const spot = local - d.vec2f(view.sunIn.x * 0.25, view.sunIn.y * 0.3 - 0.03);
      const pool = 0.3 + 0.9 * std.exp(-std.dot(spot, spot) * 26);
      glow = through * d.vec3f(1, 0.62, 0.34) * (pool * (1 - 0.35 * crease));
    }
    if (what === LIP) {
      base = d.vec3f(0.85, 0.79, 0.71);
      gloss = 0.3;
    }
    if (what === SEAT) {
      const x = p.x - PITCH * std.round(p.x / PITCH) - (p.y + 0.6) * 0.15;
      const cover = std.smoothstep(-0.215, -0.21, p.y);
      const stitch = std.smoothstep(0.004, 0.0015, std.abs(p.y + 0.218));
      const cloth = d.vec3f(0.86, 0.79, 0.7);
      base = std.mix(
        cloth,
        d.vec3f(0.83, 0.23, 0.15),
        cover * std.smoothstep(0.151, 0.146, std.abs(p.z - 0.4)),
      );
      base *= 1 - stitch * 0.5;
      const channel = std.abs(std.fract((p.z - 0.4) * 8.4) - 0.5);
      base *=
        1 - 0.3 * std.smoothstep(0.46, 0.5, channel) * (1 - cover) * std.smoothstep(0, -0.02, x);
      base *= 0.94 + grain * 0.24;
      gloss = 0.1;
    }
    if (what === BIN) {
      base = d.vec3f(0.78, 0.74, 0.7);
      const joint = std.abs(p.x - PITCH * 2 * std.round(p.x / (PITCH * 2)));
      base *= 1 - 0.7 * std.smoothstep(0.005, 0.002, joint);
      const latch = sdRoundedBox2d(
        d.vec2f(std.abs(joint - PITCH), p.y - 0.755),
        d.vec2f(0.06, 0.013),
        0.012,
      );
      base = std.mix(base, d.vec3f(0.2, 0.16, 0.24), std.smoothstep(0.002, 0, latch));
      gloss = 0.3;
    }
    if (what === TICKER) {
      base = d.vec3f(0.035, 0.028, 0.045);
      gloss = 0.5;
      if (n.z > 0.5) {
        const at = d.vec2f(p.x - c.signX, STRIP.y - p.y) / c.signScale;
        const uv = at / d.vec2f(SIGN_WIDTH, STRIP.half * 2) + 0.5;
        const fade = std.smoothstep(0, 0.03, uv.x) * std.smoothstep(1, 0.97, uv.x);
        glow = d.vec3f(1.9, 0.86, 0.2) * (signs.header(uv) * fade);
        glow += d.vec3f(0.03, 0.013, 0.004);
      }
    }
    if (what === TAG) {
      const seat = std.clamp(cellOf(p.x), 0, WINDOWS - 1);
      const from = p.x - PITCH * (std.floor(p.x / PITCH) + 0.5);
      const uv = d.vec2f(from, PLAQUE.y - p.y) / (PLAQUE.half * 2) + 0.5;
      const ink = signs.plaque(seat, uv);
      const sold = std.select(d.f32(0), c.blink, std.abs(c.sold - d.f32(seat)) < 0.5);
      const card = std.mix(d.vec3f(0.07, 0.03, 0.09), d.vec3f(0.75, 0.19, 0.1), sold);
      base = d.vec3f(card);
      gloss = 0.35;
      glow =
        card * 0.3 + d.vec3f(1.05, 0.96, 0.84) * (ink.x * 0.95) + d.vec3f(1.25, 0.72, 0.24) * ink.y;
    }

    const light = lightAt(p, n, open);
    let color = base * light;
    // A satin sheen that picks the windows out of the plastic
    const mirrored = std.reflect(dir, n);
    const rim = std.pow(1 - std.saturate(std.dot(n, dir * -1)), 5);
    color += light * (gloss * (0.05 + 0.4 * rim));
    if (what === LIP || what === TAG || what === BIN) {
      color +=
        d.vec3f(0.3, 0.2, 0.55) * (gloss * 0.35 * c.lamps * std.smoothstep(0.35, 0.9, mirrored.y));
    }
    return color + glow;
  };

  return {
    cabin,
    placeOf,

    /** Follows a ray to the first surface. Gives its distance, and 0 for a ray out of a window. */
    trace: (eye: d.v3f, dir: d.v3f) => {
      'use gpu';
      let t = std.max((FRONT - eye.z) / std.min(dir.z, -1e-3), 0);
      let what = d.u32(0);
      for (let i = d.u32(0); i < 88; i++) {
        const p = eye + dir * t;
        if (p.z < PANE) break;
        const hit = field(p);
        what = hit.what;
        if (hit.away < 0.0004 + t * 0.00015) break;
        t += hit.away;
        what = 0;
        if (t > 9) break;
      }
      return d.vec2f(t, d.f32(what));
    },

    /** Light leaving the cabin's surface at `p`. */
    shade: (what: number, p: d.v3f, dir: d.v3f) => {
      'use gpu';
      const n = normalAt(p);
      const open =
        std.saturate(field(p + n * 0.05).away / 0.05) * 0.5 +
        std.saturate(field(p + n * 0.16).away / 0.16) * 0.5;
      return surface(what, p, n, dir, open);
    },

    shafts,
  };
}

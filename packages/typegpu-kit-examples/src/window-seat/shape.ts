import { opSmoothUnion, sdRoundedBox2d, sdRoundedBox3d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { WINDOWS } from './atmosphere.ts';
import type { Meter } from './views.ts';

// The cabin's shape in metres: a wall of windows at z = 0, bins over it, pale seats in front of it

/** Metres from window to window, and from a window's middle to its opening's edges. */
export const PITCH = 0.48;
export const HALF = d.vec2f(0.198, 0.292);
const CORNER = 0.176;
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
export const PLAQUE = { y: 0.452, half: d.vec2f(0.138, 0.052) };
/** The lit strip under the bins. */
export const STRIP = { y: 0.63, half: 0.05, z: 0.2 };
/** Metres of strip the sign's text covers. */
export const SIGN_WIDTH = 1.35;

/** What a ray met. */
export const WALL = 1;
export const BLIND = 2;
export const LIP = 3;
export const SEAT = 4;
export const BIN = 5;
export const TICKER = 6;
export const TAG = 7;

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
  /** Metres of wall a pixel covers. */
  pixel: d.f32,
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

export const seats = (p: d.v3f) => {
  'use gpu';
  const x = p.x - PITCH * std.round(p.x / PITCH);
  const lean = x - (p.y + 0.6) * 0.15;
  const wing = (p.z - 0.4) / 0.22;
  const back = sdRoundedBox3d(
    d.vec3f(lean + wing * wing * 0.03, p.y + 0.9, p.z - 0.4),
    d.vec3f(0.052, 0.52, 0.22),
    0.05,
  );
  const head = sdRoundedBox3d(
    d.vec3f(lean + 0.014 + wing * wing * 0.05, p.y + 0.305, p.z - 0.4),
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

export type Shape = ReturnType<typeof createShape>;

/** The cabin's distance field, which parts and slides as `cabin` says. */
export function createShape(root: TgpuRoot, { views }: Meter) {
  const cabin = root.createUniform(Cabin);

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

  /** The plaque that hangs at `x`, and where across it `x` is. */
  const tagAt = (x: number, place: d.Infer<typeof Place>) => {
    'use gpu';
    const last = cabin.$.last;
    const from = x - PITCH * (d.f32(last - MIDDLE) + 0.5);
    if (std.abs(from) < PITCH * 0.5) return Place({ local: d.vec2f(from, 0), index: last });
    const index = std.select(place.index, d.i32(-1), place.index === last);
    return Place({ local: place.local, index });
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
    // A plaque goes where its window goes, but the sold one stays with its seat
    const tag = tagAt(p.x, place);
    if (tag.index >= 0) {
      const card = sdRoundedBox3d(
        d.vec3f(tag.local.x, p.y - PLAQUE.y, depth - 0.004),
        d.vec3f(PLAQUE.half, 0.007),
        0.006,
      );
      hit = nearer(hit, card, TAG);
    }
    const strip = sdRoundedBox2d(
      d.vec2f(p.y - STRIP.y, p.z - STRIP.z * 0.5),
      d.vec2f(STRIP.half + 0.012, STRIP.z * 0.5),
      0.012,
    );
    hit = nearer(hit, strip, TICKER);
    const gap =
      0.006 * std.smoothstep(0.006, 0.002, std.abs(p.x - PITCH * 2 * std.round(p.x / (PITCH * 2))));
    const bin = sdRoundedBox2d(d.vec2f(p.y - 1.03, p.z - 0.2), d.vec2f(0.3, 0.32), 0.09) + gap;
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

  return {
    cabin,
    placeOf,
    tagAt,
    normalAt,

    /** Share of the sky a surface sees past the cabin's corners. */
    openAt: (p: d.v3f, n: d.v3f) => {
      'use gpu';
      return (
        std.saturate(field(p + n * 0.05).away / 0.05) * 0.5 +
        std.saturate(field(p + n * 0.16).away / 0.16) * 0.5
      );
    },

    /** Follows a ray to the first surface. Gives its distance, and 0 for a ray out of a window. */
    trace: (eye: d.v3f, dir: d.v3f) => {
      'use gpu';
      let t = std.max((FRONT - eye.z) / std.min(dir.z, -1e-3), 0);
      let what = d.u32(0);
      for (let i = d.u32(0); i < 88; i++) {
        const p = eye + dir * t;
        if (p.z < PANE) {
          what = 0;
          break;
        }
        const hit = field(p);
        what = hit.what;
        if (hit.away < 0.0004 + t * 0.00015) break;
        t += hit.away;
        if (t > 9) {
          what = 0;
          break;
        }
      }
      return d.vec2f(t, d.f32(what));
    },
  };
}

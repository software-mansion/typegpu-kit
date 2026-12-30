// The balance's numerals, drawn here with a broad pen: fat upright strokes and hairline turns

import { d, std, type TgpuRoot } from 'typegpu';
import { createWheels, WHEELS } from './wheels.ts';

/** A numeral's cell in the atlas, in texels, and the ten numerals and the comma it holds. */
const CELL = { width: 96, height: 136 };
const SHAPES = 11;
const COMMA = 10;
/** Texels to a numeral's height, and the texels left and below its corner. */
const SCALE = 100;
const MARGIN = { x: 16, y: 22 };
/** The farthest distance the atlas holds, in numeral heights. */
const REACH = 0.16;
/** From a numeral to the next, and what the comma adds, in numeral heights. */
export const PITCH = 0.7;
const COMMA_ROOM = 0.24;
/** Width of a numeral in its own height. */
const WIDE = 0.62;
/** The balance's width, in numeral heights. */
export const WIDTH = PITCH * WHEELS + COMMA_ROOM - (PITCH - WIDE);
/** Hairline and broad half-widths of the pen. */
const [HAIR, FAT] = [0.03, 0.105];

/** A round nib somewhere along a stroke: x, y and radius. */
type Nib = readonly [number, number, number];
/** Distance from a point to a shape, negative inside. */
type Shape = (x: number, y: number) => number;

const TAU = Math.PI * 2;
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** A stroke that swells between nibs, along a smooth curve through them. */
function pen(...nibs: Nib[]): Shape {
  const discs: Nib[] = [];
  const at = (i: number) => nibs[Math.min(Math.max(i, 0), nibs.length - 1)]!;
  for (let i = 0; i < nibs.length - 1; i++) {
    const [a, b, c, e] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    for (let k = 0; k <= 12; k++) {
      const t = k / 12;
      const along = (n: 0 | 1 | 2) =>
        b[n] +
        0.5 *
          t *
          (c[n] -
            a[n] +
            t * (2 * a[n] - 5 * b[n] + 4 * c[n] - e[n] + t * (3 * (b[n] - c[n]) + e[n] - a[n])));
      discs.push([along(0), along(1), Math.max(along(2), 0.008)]);
    }
  }
  const [left, right] = [
    Math.min(...discs.map(([cx, , r]) => cx - r)),
    Math.max(...discs.map(([cx, , r]) => cx + r)),
  ];
  const [low, high] = [
    Math.min(...discs.map(([, cy, r]) => cy - r)),
    Math.max(...discs.map(([, cy, r]) => cy + r)),
  ];
  const round = box(left, low, right, high);
  return (x, y) => {
    let near = round(x, y);
    // Too far for the atlas to tell
    if (near > REACH) return near;
    near = Infinity;
    for (const [cx, cy, r] of discs) {
      // `Math.hypot` is several times slower
      near = Math.min(near, Math.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r);
    }
    return near;
  };
}

/** Part of a bowl from turn `from` to turn `to`, broad at its sides and thin at its top and foot. */
function bowl(cx: number, cy: number, rx: number, ry: number, from = 0, to = 1, fat = FAT): Shape {
  const nibs = Array.from({ length: 13 }, (_, k): Nib => {
    const angle = mix(from, to, k / 12) * TAU;
    const side = Math.abs(Math.cos(angle)) ** 1.6;
    return [cx + rx * Math.cos(angle), cy + ry * Math.sin(angle), mix(HAIR, fat, side)];
  });
  return pen(...nibs);
}

function box(left: number, bottom: number, right: number, top: number): Shape {
  return (x, y) => {
    const dx = Math.max(left - x, x - right);
    const dy = Math.max(bottom - y, y - top);
    return Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0);
  };
}

const ball =
  (cx: number, cy: number, r: number): Shape =>
  (x, y) =>
    Math.hypot(x - cx, y - cy) - r;

const joined =
  (...shapes: Shape[]): Shape =>
  (x, y) => {
    let near = Infinity;
    for (const shape of shapes) near = Math.min(near, shape(x, y));
    return near;
  };

const six = joined(
  bowl(0.32, 0.3, 0.2, 0.27),
  pen(
    [0.51, 0.86, 0.05],
    [0.42, 0.97, HAIR],
    [0.24, 0.84, 0.06],
    [0.12, 0.56, FAT],
    [0.12, 0.3, FAT],
  ),
  ball(0.5, 0.84, 0.075),
);

const DRAWN: readonly Shape[] = [
  bowl(0.31, 0.5, 0.205, 0.47),
  joined(
    box(0.21, 0, 0.43, 1),
    box(0.06, 0, 0.58, 0.055),
    pen([0.05, 0.84, 0.02], [0.2, 0.9, 0.03], [0.3, 0.99, 0.02]),
  ),
  joined(
    ball(0.13, 0.75, 0.085),
    bowl(0.3, 0.72, 0.21, 0.25, 0.47, -0.04),
    pen([0.51, 0.68, 0.1], [0.42, 0.42, 0.055], [0.2, 0.2, HAIR], [0.06, 0.06, HAIR]),
    pen(
      [0.06, 0.07, 0.05],
      [0.26, 0.1, 0.085],
      [0.46, 0.06, 0.06],
      [0.56, 0.12, HAIR],
      [0.59, 0.26, 0.018],
    ),
  ),
  joined(
    ball(0.13, 0.81, 0.08),
    bowl(0.29, 0.745, 0.19, 0.225, 0.45, -0.23, 0.095),
    bowl(0.29, 0.265, 0.215, 0.235, 0.24, -0.46),
    ball(0.12, 0.19, 0.085),
  ),
  joined(
    pen([0.43, 0.98, HAIR], [0.2, 0.62, HAIR], [0.03, 0.29, HAIR]),
    box(0.02, 0.255, 0.62, 0.315),
    box(0.34, 0, 0.53, 0.99),
    box(0.24, 0, 0.62, 0.05),
  ),
  joined(
    pen([0.13, 0.92, 0.05], [0.34, 0.9, 0.075], [0.55, 0.96, 0.03]),
    pen([0.12, 0.92, HAIR], [0.11, 0.7, HAIR], [0.1, 0.48, HAIR]),
    bowl(0.29, 0.32, 0.215, 0.29, 0.4, -0.42),
    ball(0.12, 0.19, 0.085),
  ),
  six,
  joined(
    pen([0.06, 0.9, 0.05], [0.24, 0.92, 0.085], [0.42, 0.88, 0.05], [0.58, 0.94, HAIR]),
    pen([0.05, 0.94, 0.02], [0.045, 0.82, 0.02], [0.04, 0.72, 0.016]),
    pen([0.58, 0.94, HAIR], [0.42, 0.66, 0.045], [0.29, 0.34, 0.09], [0.27, 0.1, FAT]),
  ),
  joined(bowl(0.31, 0.745, 0.165, 0.225, 0, 1, 0.09), bowl(0.31, 0.27, 0.2, 0.24)),
  (x, y) => six(WIDE - x, 1 - y),
  joined(
    ball(0.08, 0.08, 0.085),
    pen([0.14, 0.06, 0.035], [0.12, -0.06, 0.022], [0.03, -0.14, 0.01]),
  ),
];

/** The atlas's texels: 1 inside a numeral, 0.5 at its edge and 0 outside. */
function draw() {
  const texels = new Uint8Array(CELL.width * SHAPES * CELL.height);
  DRAWN.forEach((shape, cell) => {
    for (let row = 0; row < CELL.height; row++) {
      for (let column = 0; column < CELL.width; column++) {
        const x = (column + 0.5 - MARGIN.x) / SCALE;
        const y = (CELL.height - row - 0.5 - MARGIN.y) / SCALE;
        const inside = Math.min(Math.max(0.5 - shape(x, y) / (2 * REACH), 0), 1);
        texels[row * CELL.width * SHAPES + cell * CELL.width + column] = Math.round(inside * 255);
      }
    }
  });
  return texels;
}

export function createNumerals(root: TgpuRoot, start: number) {
  const wheels = createWheels(start);
  /** Where each wheel has turned to, and how many digits its smear spans. */
  const turning = root.createUniform(d.arrayOf(d.vec4f, WHEELS));
  const atlas = root
    .createTexture({ size: [CELL.width * SHAPES, CELL.height], format: 'r8unorm' })
    .$usage('sampled');
  atlas.write(draw());
  const view = atlas.createView();
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** Distance from `p` to a shape whose lower left corner is the origin, in numeral heights. */
  const shapeAt = (shape: number, p: d.v2f) => {
    'use gpu';
    const texel = d.vec2f(p.x * SCALE + MARGIN.x, CELL.height - MARGIN.y - p.y * SCALE);
    const held = std.clamp(texel, d.vec2f(1), d.vec2f(CELL.width - 1, CELL.height - 1));
    const uv = (held + d.vec2f(shape * CELL.width, 0)) / d.vec2f(CELL.width * SHAPES, CELL.height);
    const inside = std.textureSampleLevel(view.$, smooth.$, uv, 0).x;
    return (0.5 - inside) * 2 * REACH + std.length(texel - held) / SCALE;
  };

  /** Distance from a point to what a wheel turned to `turned` shows in its window. */
  const wheelAt = (turned: number, across: number, y: number) => {
    'use gpu';
    // Two numerals show while a wheel turns, 1.3 heights apart
    const row = std.floor(turned);
    const near = y + 0.5 + (turned - row) * 1.3;
    const shown = std.select(d.f32(0), d.f32(1), near > 1.15);
    const digit = (d.i32(row + shown) + 10) % 10;
    return shapeAt(d.f32(digit), d.vec2f(across, near - shown * 1.3));
  };

  /** Distance from `p` to the balance, in numeral heights from its middle. */
  const balanceAt = (p: d.v2f) => {
    'use gpu';
    const x = p.x + WIDTH / 2;
    const split = PITCH * 2 - (PITCH - WIDE) / 2;
    const comma = shapeAt(COMMA, d.vec2f(x - split - 0.05, p.y + 0.5));
    const slid = std.select(x, x - COMMA_ROOM, x > split + COMMA_ROOM / 2);
    const past = std.select(d.f32(0), d.f32(2), slid < x);
    const nearest = std.floor((slid + (PITCH - WIDE) / 2) / PITCH);
    const wheel = std.clamp(nearest, past, std.select(d.f32(1), WHEELS - 1, slid < x));
    const across = slid - wheel * PITCH;

    const state = turning.$[d.i32(wheel)];
    const turned = state.x;
    const smear = state.y;
    let seen = wheelAt(turned, across, p.y);
    if (std.abs(smear) > 0.06) {
      // A turning numeral drags its ink behind it, in threads that thin as they trail
      const thread = (std.abs(std.fract(across * 13) - 0.5) - 0.5) / 13;
      for (const k of std.range(1, 7)) {
        const trail = d.f32(k) / 6;
        const ghost = wheelAt(turned - smear * trail, across, p.y);
        seen = std.min(seen, std.max(ghost + 0.012, thread + 0.012 + trail * 0.02));
      }
    }
    // The window the wheels turn behind, whose rims thin the ink
    seen += std.smoothstep(0.5, 0.64, std.abs(p.y)) * 0.09;
    return std.min(comma, std.max(seen, std.abs(p.y) - 0.62));
  };

  return {
    balanceAt,

    /** Turns the wheels toward the digits of `aim`, the way `shown` goes. */
    turn(dt: number, shown: number, aim: number) {
      if (!wheels.turn(dt, shown, aim)) return;
      turning.write(wheels.wheels.map(({ at, smear }) => d.vec4f(at, smear, 0, 0)));
    },
  };
}

export type Numerals = ReturnType<typeof createNumerals>;

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

/** The digits an alarm between seven and nine shows. */
const DIGITS = '01234578';
const KINDS = DIGITS.length;
/** Texels across and down one digit, and the digit heights they span. */
const TEXELS = [192, 256] as const;
const SIZE = d.vec2f(...TEXELS);
const SPAN = d.vec2f(1.2, 1.6);
/** Half the stroke's width, in digit heights. */
export const STROKE = 0.115;
const MOST = 72;

type Dot = [x: number, y: number];

/** Points along an ellipse from one angle to another, counter-clockwise from the right. */
const arc = (x: number, y: number, rx: number, ry: number, from: number, to: number): Dot[] =>
  Array.from({ length: 30 }, (_, i) => {
    const angle = from + ((to - from) * i) / 29;
    return [x + Math.cos(angle) * rx, y + Math.sin(angle) * ry];
  });

const PI = Math.PI;
/** Each digit as one stroke, a line through points, within half a unit of the middle. */
const STROKES: Record<string, Dot[]> = {
  0: [...arc(0, 0.17, 0.24, 0.22, 0, PI), ...arc(0, -0.17, 0.24, 0.22, PI, 2 * PI), [0.24, 0.17]],
  1: [
    [-0.13, 0.25],
    [0.05, 0.39],
    [0.05, -0.39],
  ],
  2: [...arc(0, 0.16, 0.23, 0.23, PI * 0.9, -PI * 0.2), [-0.23, -0.39], [0.25, -0.39]],
  3: [
    ...arc(-0.01, 0.2, 0.21, 0.19, PI * 0.82, -PI * 0.5),
    ...arc(-0.01, -0.19, 0.24, 0.2, PI * 0.5, -PI * 0.82),
  ],
  4: [
    [0.12, -0.39],
    [0.12, 0.39],
    [-0.26, -0.14],
    [0.27, -0.14],
  ],
  5: [
    [0.21, 0.39],
    [-0.17, 0.39],
    [-0.21, 0.04],
    ...arc(-0.01, -0.13, 0.25, 0.26, PI * 0.72, -PI * 0.8),
  ],
  7: [
    [-0.25, 0.39],
    [0.25, 0.39],
    [-0.07, -0.39],
  ],
  8: [
    ...arc(0, 0.2, 0.19, 0.19, -PI * 0.5, PI * 1.5),
    ...arc(0, -0.19, 0.24, 0.2, PI * 0.5, PI * 2.5),
  ],
};

/** One digit on the wall. */
export const Digit = d.struct({
  /** Middle, in digit heights from the middle of the clock. */
  at: d.align(16, d.vec2f),
  /** Which of the baked digits it shows. */
  shows: d.f32,
  /** How flat it is squashed while it changes, from 0 to 1. */
  squash: d.f32,
  tilt: d.f32,
});

/** Changes of a digit a second. */
const FLIPS = 5;
/** Where the hour and the minutes' two digits stand, in digit heights, and the colon between them. */
const PLACES = [-0.76, 0.22, 0.95];
const COLON = -0.29;
/** Half the box, in digit heights, past which the wall is bare, with room for the shadows. */
export const REACH = d.vec2f(1.9, 1.1);

/** The time in stuffed numerals: distances to every digit baked once, and the time shown. */
export function createNumerals(root: TgpuRoot) {
  const sheet = root
    .createTexture({
      size: [TEXELS[0] * KINDS, TEXELS[1]],
      format: 'rgba16float',
    })
    .$usage('storage', 'sampled');
  const target = sheet.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const view = sheet.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const dots = [...DIGITS].flatMap((digit) => {
    const stroke = STROKES[digit];
    return Array.from({ length: MOST }, (_, i) => {
      const [x, y] = stroke[Math.min(i, stroke.length - 1)];
      return d.vec2f(x, y);
    });
  });
  const stroke = root.createReadonly(d.arrayOf(d.vec2f, dots.length), dots);
  const bake = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const digit = std.intdiv(gid.x, TEXELS[0]);
    if (digit >= KINDS || gid.y >= TEXELS[1]) return;
    const texel = d.vec2f(d.f32(gid.x % TEXELS[0]), d.f32(gid.y)) + 0.5;
    const part = texel / SIZE - 0.5;
    const p = d.vec2f(part.x, -part.y) * SPAN;
    let near = d.f32(9);
    for (let i = d.u32(0); i < MOST - 1; i++) {
      const a = stroke.$[digit * MOST + i];
      const b = stroke.$[digit * MOST + i + 1];
      const pa = p - a;
      const ba = b - a;
      const t = std.saturate(std.dot(pa, ba) / std.max(std.dot(ba, ba), 1e-9));
      near = std.min(near, std.length(pa - ba * t));
    }
    std.textureStore(target.$, gid.xy, d.vec4f(near - STROKE, 0, 0, 1));
  });
  const baking = root.createComputePipeline({ compute: bake });

  const digits = root.createUniform(d.arrayOf(Digit, 3));

  /** Distance to the numerals from `p`, in digit heights from the clock's middle. */
  const distance = (p: d.v2f) => {
    'use gpu';
    let near = d.f32(0.45);
    for (const k of tgpu.unroll(std.range(3))) {
      const digit = digits.$[k];
      const off = p - digit.at;
      const c = std.cos(digit.tilt);
      const s = std.sin(digit.tilt);
      const flat = 1 - digit.squash * 0.9;
      const local = d.vec2f(off.x * c + off.y * s, (off.y * c - off.x * s) / flat);
      const uv = d.vec2f(local.x, -local.y) / SPAN + 0.5;
      const inside = std.clamp(uv, d.vec2f(0.01), d.vec2f(0.99));
      const beyond = std.length((uv - inside) * SPAN);
      const at = d.vec2f((inside.x + digit.shows) / KINDS, inside.y);
      const sampled = std.textureSampleLevel(view.$, smooth.$, at, 0).x;
      near = std.min(near, sampled * std.mix(1, flat, 0.5) + beyond);
    }
    const colon = d.vec2f(p.x - COLON, std.abs(p.y) - 0.19);
    return std.min(near, std.length(colon) - STROKE * 0.92);
  };

  let shown = -1;
  let changing = 0;
  const state = PLACES.map((x) => ({
    at: d.vec2f(x, 0),
    shows: 0,
    squash: 0,
    tilt: 0,
  }));
  const next = [0, 0, 0];

  return {
    distance,

    /** Bakes the digits, before anything draws them. */
    bake(pass: TgpuComputePass) {
      baking.with(pass).dispatchWorkgroups(Math.ceil((TEXELS[0] * KINDS) / 8), TEXELS[1] / 8);
    },

    /** Shows `minutes` past seven, squashing each digit that changes, and rattles by `shake`. */
    update(dt: number, minutes: number, shake: number, seconds: number) {
      if (minutes !== shown) {
        const hour = 7 + Math.floor(minutes / 60);
        const past = minutes % 60;
        const digitsOf = [hour, Math.floor(past / 10), past % 10];
        for (const [k, value] of digitsOf.entries()) next[k] = DIGITS.indexOf(String(value));
        if (shown < 0) for (const [k, each] of state.entries()) each.shows = next[k];
        shown = minutes;
        changing = 1;
      }
      changing = Math.max(0, changing - dt * FLIPS);
      for (const [k, each] of state.entries()) {
        const turning = next[k] !== each.shows || each.squash > 0;
        if (changing < 0.5) each.shows = next[k];
        each.squash = turning ? 1 - Math.abs(changing * 2 - 1) : 0;
        if (changing === 0) each.squash = 0;
        const beat = seconds * 47 + k * 2.1;
        each.tilt = Math.sin(beat) * 0.05 * shake;
        each.at.y = Math.abs(Math.sin(beat * 0.71)) * 0.045 * shake;
      }
      digits.write(state);
    },
  };
}

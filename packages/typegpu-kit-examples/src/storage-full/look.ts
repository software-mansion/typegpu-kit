import { passes } from '@typegpu/kit';
import { linearToSrgb, srgbToLinear } from '@typegpu/color';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import {
  APP,
  CHAT,
  KINDS,
  localOf,
  OTHER,
  PACKED,
  PHOTO,
  SCREENSHOT,
  sdCase,
  sdItem,
  VIDEO,
  VOICE,
} from './files.ts';
import type { Packing } from './packing.ts';

const hex = (value: number) =>
  srgbToLinear(d.vec3f((value >> 16) & 255, (value >> 8) & 255, value & 255).div(255));

const COLORS = tgpu.const(d.arrayOf(d.vec3f, KINDS.length), [
  hex(0xffbe1a),
  hex(0x2f80ff),
  hex(0x8a55f7),
  hex(0x10c4b0),
  hex(0xff7a2f),
  hex(0x3dc955),
  hex(0xff4a86),
  hex(0x9aa3b2),
]);
const SKY = hex(0xbfe0ff);
const HAZE = hex(0xe6f3ff);
const SHELL = hex(0xec3b2c);
const LINING = hex(0xfff0dc);
const STITCH = hex(0xf0d3b4);
const BRASS = hex(0xffd06b);
const INK = hex(0x18233f);
const WHITE = d.vec3f(1);
/** Width of the case's rim, in world units. */
export const RIM = 0.085;
const NONE = 0xffffffff;
const LIGHT = std.normalize(d.vec3f(-0.42, -0.62, 0.72));

export const View = d.struct({
  /** The page in pixels. */
  size: d.vec2f,
  /** Pixels of the case's centre, and pixels per world unit. */
  centre: d.vec2f,
  scale: d.f32,
  /** 1 while a finger is on the button. */
  pressed: d.f32,
  /** Pixel centre and half size of the storage bar and of the button. */
  bar: d.vec4f,
  button: d.vec4f,
  /** Where Other looks, in world units. */
  gaze: d.vec2f,
  /** How open its eyes are. */
  open: d.f32,
  gloss: d.f32,
  /** Turn and shake of the case. */
  tilt: d.f32,
  shake: d.vec2f,
  /** Share of the case each kind covers. */
  shares: d.arrayOf(d.vec4f, 2),
});

const cover = (distance: number, pixel: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / pixel);
};

/** How much of a kind's white glyph covers a point in the file's own frame. */
const glyph = (q: d.v2f, kind: number, seed: number, w: number) => {
  'use gpu';
  if (kind === PHOTO) {
    const inset = cover(sdRoundedBox2d(q, d.vec2f(0.84, 0.62), 0.09), w);
    const sun = cover(std.distance(q, d.vec2f(0.42, -0.26)) - 0.16, w);
    const hills = std.max(q.y * -1 - 0.62 + std.abs(q.x + 0.3) * 0.95 + 0.42, q.y - 0.62);
    const hill = std.max(q.y * -1 + 0.02 + std.abs(q.x - 0.4) * 0.9, q.y - 0.62);
    return inset * std.max(0.3, std.max(sun, cover(std.min(hills, hill), w)));
  }
  if (kind === APP) {
    if (seed < 0.4) {
      const c = std.abs(q) - 0.29;
      return cover(sdRoundedBox2d(c, d.vec2f(0.19), 0.08), w);
    }
    if (seed < 0.7) return cover(std.abs(std.length(q) - 0.42) - 0.12, w);
    const c = std.abs(q);
    const plus = std.min(
      sdRoundedBox2d(c, d.vec2f(0.52, 0.13), 0.12),
      sdRoundedBox2d(c, d.vec2f(0.13, 0.52), 0.12),
    );
    return cover(plus, w);
  }
  if (kind === VIDEO) {
    const tip = std.max(std.abs(q.y) * 0.86 + q.x * 0.5 - 0.2, -q.x - 0.26);
    return cover(tip - 0.06, w);
  }
  if (kind === SCREENSHOT) {
    const screen = cover(sdRoundedBox2d(q, d.vec2f(0.46, 1.0), 0.1), w) * 0.32;
    const row = d.vec2f(q.x + 0.06, std.fract((q.y + 0.55) / 0.36) * 0.36 - 0.18);
    const line = cover(sdRoundedBox2d(row, d.vec2f(0.28, 0.065), 0.06), w);
    const rows = std.step(-0.55, q.y) * std.step(q.y, 0.52);
    const notch = cover(sdRoundedBox2d(q + d.vec2f(0, 0.8), d.vec2f(0.16, 0.05), 0.05), w);
    return std.max(screen, std.max(line * rows, notch));
  }
  if (kind === VOICE) {
    const column = std.clamp(std.floor(q.x / 0.24 + 0.5), -4, 4);
    const tall = 0.1 + 0.2 * std.abs(std.sin(column * 1.9 + seed * 20));
    return cover(sdRoundedBox2d(q - d.vec2f(column * 0.24, 0), d.vec2f(0.06, tall), 0.06), w);
  }
  if (kind === CHAT) {
    const column = std.clamp(std.floor(q.x / 0.46 + 0.5), -1, 1);
    return cover(std.length(q - d.vec2f(column * 0.46, 0)) - 0.15, w);
  }
  return d.f32(0);
};

/** Draws the page, the open case, every packed file and the one in the hand, in one pass. */
export function createLook(root: TgpuRoot, packing: Packing) {
  const view = root.createUniform(View);
  const { step, items, hand } = packing;

  const slopeOf = (index: number, point: d.v2f) => {
    'use gpu';
    const e = 0.0025;
    const time = step.$.time;
    return (
      d.vec2f(
        sdItem(items.$[index], point + d.vec2f(e, 0), time) -
          sdItem(items.$[index], point - d.vec2f(e, 0), time),
        sdItem(items.$[index], point + d.vec2f(0, e), time) -
          sdItem(items.$[index], point - d.vec2f(0, e), time),
      ) /
      (2 * e)
    );
  };

  /** Lights a plump surface: a soft key, sky from above, a window's reflection and a warm bounce. */
  const plump = (base: d.v3f, normal: d.v3f, gloss: number) => {
    'use gpu';
    const key = std.saturate(std.dot(normal, LIGHT) * 0.62 + 0.38);
    // Shade keeps the hue, as light through soft plastic does
    const shade = std.mix(base * base * 0.55 + base * 0.12, base * 1.06, key);
    const half = std.normalize(LIGHT + d.vec3f(0, 0, 1));
    const spot = std.pow(std.saturate(std.dot(normal, half)), 70);
    const bounce = d.vec3f(1, 0.92, 0.85) * std.saturate(normal.y) * (1 - normal.z) * 0.16;
    // A softbox overhead, seen where the surface leans towards it
    const box = d.vec2f(normal.x + 0.3, normal.y + 0.52);
    const window = std.smoothstep(0.05, 0, sdRoundedBox2d(box, d.vec2f(0.17, 0.09), 0.05));
    const rim = std.pow(1 - normal.z, 3) * 0.12;
    return shade + bounce + (spot * 0.35 + window * 0.62 + rim) * gloss;
  };

  /** A file's colour at a point `inside` its outline by that much, which leans `out` there. */
  const skin = (index: number, point: d.v2f, inside: number, out: d.v2f, pixel: number) => {
    'use gpu';
    const kind = items.$[index].kind;
    const size = items.$[index].size;
    const seed = items.$[index].seed;
    const round = std.clamp(size * 0.62, 0.012, 0.13);
    const lean = 1 - std.saturate(inside / round);
    const tilt = out * lean * 0.94;
    const normal = d.vec3f(tilt, std.sqrt(std.max(1 - std.dot(tilt, tilt), 0.02)));
    let base = COLORS.$[kind] * (0.93 + 0.14 * seed);
    let gloss = d.f32(view.$.gloss);
    const w = pixel / size;
    if (kind === OTHER) {
      // Two eyes, upright whatever way it lies
      const q = (point - items.$[index].position) / size;
      const look = view.$.gaze - items.$[index].position;
      const pupil = (look / (std.length(look) + 0.25)) * 0.085;
      const eye = d.vec2f(std.abs(q.x) - 0.3, q.y + 0.12);
      const lid = std.max(view.$.open, 0.08);
      const white = cover(std.length(eye / d.vec2f(1, lid)) - 0.23, w / lid);
      const dark = d.vec2f(q.x - std.sign(q.x) * 0.3 - pupil.x, q.y + 0.12 - pupil.y);
      const black = cover(std.length(dark) - 0.12, w) * white;
      const glint = cover(std.length(dark + d.vec2f(0.045, 0.05)) - 0.04, w) * white;
      base = std.mix(base, WHITE, white);
      base = std.mix(base, INK * 0.4, black);
      base = std.mix(base, WHITE, glint);
      const mouth = d.vec2f(q.x, q.y - 0.3);
      base = std.mix(base, INK * 0.6, cover(sdRoundedBox2d(mouth, d.vec2f(0.12, 0.025), 0.025), w));
      gloss *= 1 - white * 0.8;
    } else {
      const mark = glyph(localOf(items.$[index], point), kind, seed, w);
      base = std.mix(base, WHITE, mark * 0.93);
    }
    const seam = std.smoothstep(-0.1, 0.42, inside / round);
    return plump(base, normal, gloss) * std.mix(0.42, 1, seam);
  };

  /** The case with everything in it, over the page. */
  const suitcase = (page: d.v3f, point: d.v2f, pixel: number) => {
    'use gpu';
    const bag = step.$.bag;
    const wall = sdCase(point, bag);
    let color = d.vec3f(page);

    const under = sdCase(point - d.vec2f(0.03, 0.09), bag) - RIM;
    color *= std.mix(d.vec3f(0.55, 0.66, 0.86), WHITE, std.smoothstep(-0.05, 0.22, under));

    // The handle, standing off the rim
    const grip = point + d.vec2f(0, bag.half.y * (1 + bag.bulge) + RIM + 0.05);
    const ring = std.abs(sdRoundedBox2d(grip, d.vec2f(0.27, 0.09), 0.075)) - 0.028;
    const ringLean = std.clamp(grip.y * 6, -0.7, 0.7);
    const leather = plump(SHELL * 0.62, std.normalize(d.vec3f(0, ringLean, 0.8)), d.f32(0.6));
    color = std.mix(color, leather, cover(ring, pixel));

    if (wall < RIM + pixel) {
      const e = 0.004;
      const out =
        d.vec2f(
          sdCase(point + d.vec2f(e, 0), bag) - sdCase(point - d.vec2f(e, 0), bag),
          sdCase(point + d.vec2f(0, e), bag) - sdCase(point - d.vec2f(0, e), bag),
        ) /
        (2 * e);
      // The rim is half a tube, with a zip's teeth along its inside
      const across = std.clamp((wall / RIM) * 2 - 1, -0.96, 0.96);
      const tube = d.vec3f(out * across, std.sqrt(1 - across * across));
      const rim = plump(SHELL, tube, d.f32(1));
      color = std.mix(color, rim, cover(wall - RIM, pixel));

      // Latches on the front
      const latch = d.vec2f(std.abs(point.x) - bag.half.x * 0.56, wall - RIM * 0.55);
      const side = std.step(0, -point.y) * std.step(std.abs(latch.x), 0.2);
      const plate = sdRoundedBox2d(latch, d.vec2f(0.085, 0.05), 0.022);
      const metal = plump(
        BRASS,
        std.normalize(d.vec3f(0, latch.y * -9, 1)),
        d.f32(1),
      );
      color = std.mix(color, metal, cover(plate, pixel) * side);

      // Quilted lining, darker under the rim
      const quilt = std.abs(std.fract(d.vec2f(point.x + point.y, point.x - point.y) * 2.6) - 0.5);
      const stitch = std.smoothstep(0.035, 0.0, std.min(quilt.x, quilt.y));
      const deep = std.smoothstep(0, 0.16, -wall - point.y * 0.03 + 0.01);
      const cloth =
        std.mix(LINING, STITCH, stitch * 0.7) * std.mix(d.vec3f(0.6, 0.45, 0.42), WHITE, deep);
      color = std.mix(color, cloth, cover(wall, pixel));
    }

    const near = packing.nearest(point, 1);
    if (near.a !== NONE) {
      const packed = items.$[near.a].state === PACKED;
      const own = step.$.swell - near.da;
      const shared = (near.db - near.da) * 0.5;
      let inside = std.min(own, shared);
      const edge = std.saturate((own - shared) / 0.012 + 0.5);
      let out = slopeOf(near.a, point);
      if (near.b !== NONE && edge > 0) {
        out = std.mix(out, (out - slopeOf(near.b, point)) * 0.5, edge);
      }
      if (packed) inside = std.min(inside, -wall);
      if (inside > -pixel) {
        out /= std.max(std.length(out), 0.6);
        color = std.mix(color, skin(near.a, point, inside, out, pixel), cover(-inside, pixel));
      }
      if (inside < pixel * 0.5 && wall < 0) {
        const cast = packing.nearest(point - d.vec2f(0.012, 0.022), 0);
        const dark = 1 - std.smoothstep(-0.012, 0.03, cast.da);
        const tone = std.mix(WHITE, d.vec3f(0.5, 0.33, 0.33), dark * cover(inside, pixel));
        color *= tone;
      }
    }
    return color;
  };

  const page = (at: d.v2f) => {
    'use gpu';
    let color = std.mix(HAZE, SKY, std.saturate(at.y / view.$.size.y + 0.1));

    const bar = view.$.bar;
    const track = sdRoundedBox2d(at - bar.xy, bar.zw, bar.w);
    if (track < bar.w * 3) {
      color *= std.mix(0.86, 1, std.smoothstep(-2, bar.w * 1.4, track - 0.5));
      let share = (at.x - bar.x + bar.z) / (bar.z * 2);
      let fill = WHITE * 0.92;
      let gap = d.f32(9);
      for (let k = d.u32(0); k < KINDS.length; k++) {
        const part = view.$.shares[k >>> 2][k & 3];
        if (share >= 0 && share < part) {
          fill = d.vec3f(COLORS.$[k]);
          gap = std.min(share, part - share) * bar.z * 2;
        }
        share -= part;
      }
      const lean = std.clamp((at.y - bar.y) / bar.w, -0.95, 0.95);
      const lit = plump(fill, d.vec3f(0, lean, std.sqrt(1 - lean * lean)), 0.7);
      const cut = std.mix(WHITE, lit, std.smoothstep(0.4, 1.6, gap));
      color = std.mix(color, cut, cover(track, 1));
    }

    const button = view.$.button;
    const pill = sdRoundedBox2d(at - button.xy, button.zw, button.w);
    const drop = sdRoundedBox2d(at - button.xy - d.vec2f(0, button.w * 0.3), button.zw, button.w);
    color *= std.mix(0.8, 1, std.smoothstep(-2, button.w * 0.8, drop));
    const lift = std.saturate((button.y - at.y) / button.w + 0.5);
    const blue = COLORS.$[APP] * std.mix(0.85, 1.12, lift) * (1 - view.$.pressed * 0.25);
    return std.mix(color, blue, cover(pill, 1));
  };

  const pixelOf = (corner: d.Infer<typeof passes.ScreenVertex>) => {
    'use gpu';
    const position = corner.uv * view.$.size;
    const pixel = 1 / view.$.scale;
    const c = std.cos(view.$.tilt);
    const s = std.sin(view.$.tilt);
    const away = (position - view.$.centre) * pixel - view.$.shake;
    const point = d.vec2f(c * away.x + s * away.y, c * away.y - s * away.x);
    let color = suitcase(page(position), point, pixel);

    const held = hand.$[0];
    if (held !== NONE) {
      const time = step.$.time;
      const drop = sdItem(items.$[held], point - d.vec2f(0.05, 0.1), time);
      color *= std.mix(d.vec3f(0.5, 0.45, 0.55), WHITE, std.smoothstep(-0.08, 0.09, drop));
      const distance = sdItem(items.$[held], point, time);
      if (distance < pixel) {
        const out = slopeOf(held, point);
        const top = skin(held, point, -distance, out, pixel);
        color = std.mix(color, top, cover(distance, pixel));
      }
    }
    return d.vec4f(linearToSrgb(std.saturate(color)), 1);
  };

  return { view, drawing: passes.drawing({ ...passes.fullScreen, pixelOf, only: 'color' }) };
}

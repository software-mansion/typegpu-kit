import { randf } from '@typegpu/noise';
import { sdDisk, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import { Expression } from './moods.ts';
import { arc, cover, ellipse, heart } from './shapes.ts';

const palette = (...hexes: number[]) =>
  tgpu.const(
    d.arrayOf(d.vec3f, hexes.length),
    hexes.map((h) => d.vec3f((h >> 16) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255)),
  );

const SKINS = palette(
  0xffdcc4,
  0xf6c3a0,
  0xe5a67c,
  0xc68359,
  0x9a5d3c,
  0x6e4029,
  0xffcfae,
  0xb87449,
);
const HAIRS = palette(
  0x2a1f2d,
  0x4a2c24,
  0x8a4b2a,
  0xd98b3a,
  0xf0c56a,
  0xc7453a,
  0xd9d3cf,
  0x3a4a86,
);
/** Six quiet backdrops, so that a mood's colour stands out. */
const BACKDROPS = palette(0xf7d9c4, 0xcfe3d4, 0xd4def2, 0xf4e3b2, 0xe7d3ea, 0xc9e4e8);
const CLOTHES = palette(
  0xef6f5e,
  0x2f6f73,
  0x3b4a8f,
  0xf2b544,
  0x7b4e8c,
  0xffffff,
  0x2b2f3a,
  0x7fb069,
);

/** Head radii in tile inradii. */
const HEAD = d.vec2f(0.56, 0.62);
const INK = d.vec3f(0.13, 0.08, 0.12);
const WHITE = d.vec3f(1, 0.995, 0.98);
/** Styles of hair, by number; the one after these is spikes. */
const [SHORT, BOB, LONG, CURLS, BUN, BALD, BEANIE] = [0, 1, 2, 3, 4, 5, 6];
const STYLES = 8;

/** What a member looks like. */
export const Member = d.struct({
  skin: d.vec3f,
  hair: d.vec3f,
  backdrop: d.vec3f,
  clothes: d.vec3f,
  style: d.u32,
  glasses: d.u32,
  beard: d.u32,
  /** 1 or -1: the side the hair is parted on. */
  side: d.f32,
  /** From 0 to 1, for timing such as blinks. */
  beat: d.f32,
});

/** The person in tile `id`: always the same one, and hardly ever another's double. */
export const memberOf = (id: d.v3u) => {
  'use gpu';
  randf.seed3(d.vec3f(id) + 0.5);
  const skin = d.u32(randf.sample() * 8);
  const hair = d.u32(randf.sample() * 8);
  const backdrop = d.u32(randf.sample() * 6);
  const clothes = d.u32(randf.sample() * 8);
  const style = d.u32(randf.sample() * STYLES);
  const glasses = std.select(d.u32(0), d.u32(1), randf.sample() < 0.24);
  const beard = std.select(
    d.u32(0),
    d.u32(1),
    randf.sample() < 0.3 && style % 2 === 1 && style > 3,
  );
  const side = std.select(d.f32(-1), d.f32(1), randf.sample() < 0.5);
  return Member({
    skin: SKINS.$[skin],
    hair: HAIRS.$[hair],
    backdrop: BACKDROPS.$[backdrop],
    clothes: CLOTHES.$[clothes],
    style,
    glasses,
    beard,
    side,
    beat: randf.sample(),
  });
};

/** `paint` over `under`, as far as `amount`. */
const laid = (under: d.v3f, paint: d.v3f, amount: number) => {
  'use gpu';
  return under + (paint - under) * amount;
};

/** The hair behind the head. */
const backHair = (p: d.v2f, style: number) => {
  'use gpu';
  if (style === BOB) return sdRoundedBox2d(p - d.vec2f(0, -0.06), d.vec2f(0.69, 0.62), 0.42);
  if (style === LONG) return sdRoundedBox2d(p - d.vec2f(0, -0.3), d.vec2f(0.7, 0.92), 0.5);
  if (style === CURLS) {
    const angle = std.atan2(p.y - 0.14, p.x);
    return (sdDisk(p - d.vec2f(0, 0.14), 0.79) - 0.035 * std.cos(angle * 13)) * 0.85;
  }
  if (style === BUN) return sdDisk(p - d.vec2f(0, 0.74), 0.24);
  return d.f32(9);
};

/** The hair, or hat, over the forehead. */
const frontHair = (p: d.v2f, style: number, side: number) => {
  'use gpu';
  const cap = ellipse(p - d.vec2f(0, 0.03), HEAD + 0.045);
  const x = p.x * side;
  if (style === BALD) return d.f32(9);
  if (style === SHORT) return std.max(cap, 0.27 + 0.32 * x * x - 0.2 * x - p.y);
  if (style === BOB) return std.max(cap, 0.24 + 0.05 * std.cos(p.x * 6) - p.y);
  if (style === LONG) return std.max(cap, (0.56 - 0.62 * std.abs(x - 0.12) - p.y) * 0.85);
  if (style === CURLS) return std.max(cap, 0.36 + 0.03 * std.cos(p.x * 22) - p.y);
  if (style === BUN) return std.max(cap, 0.42 - 0.5 * p.x * p.x - p.y);
  if (style === BEANIE) {
    const dome = std.max(ellipse(p - d.vec2f(0, 0.16), d.vec2f(0.61, 0.62)), 0.36 - p.y);
    return std.min(dome, sdDisk(p - d.vec2f(0, 0.8), 0.12));
  }
  // Spikes: a saw along the top of the head
  const saw = std.abs(std.fract(p.x * 3.2 + 0.5) - 0.5);
  const top = ellipse(p - d.vec2f(0, 0.06), HEAD + 0.12) + saw * 0.24 - 0.06;
  return std.max(top * 0.75, 0.31 + 0.1 * std.cos(p.x * 14) - p.y);
};

/**
 * A member's portrait at `at`, in inradii from the tile's middle with y up. `look` is where they
 * look, up to 1 long, `shut` a blink from 0 to 1, and `pixel` how wide a pixel is there.
 */
export const portrait = (
  who: d.InferGPU<typeof Member>,
  mood: d.InferGPU<typeof Expression>,
  at: d.v2f,
  look: d.v2f,
  shut: number,
  pixel: number,
) => {
  'use gpu';
  // The tile, lit from above
  const own = who.backdrop + (mood.tint - who.backdrop) * mood.tinted;
  const varied = own * (0.95 + 0.1 * who.beat);
  let color = laid(varied, WHITE, 0.2 * std.smoothstep(-0.6, 1.2, at.y - at.x * 0.4));

  // A head turned toward `look`: near things move farther than what is behind them
  const head = at - d.vec2f(0, -0.05 + 0.04 * mood.tip) - look * 0.075;
  const back = head + look * 0.05;
  const front = head - look * 0.03;
  const face = head - look * 0.1 - d.vec2f(0, 0.06 * mood.tip);

  color = color * (1 - 0.2 * std.exp(-7 * std.max(ellipse(head + d.vec2f(-0.03, 0.12), HEAD), 0)));

  const body = ellipse(at - d.vec2f(0, -1.2), d.vec2f(0.86, 0.58));
  const hairBack = backHair(back, who.style);
  color = laid(color, who.hair * 0.72, cover(hairBack, pixel));
  const cloth = who.clothes * (0.82 + 0.25 * std.smoothstep(-1.1, -0.62, at.y));
  color = laid(color, cloth, cover(body, pixel));
  const neck = sdRoundedBox2d(at - d.vec2f(0, -0.62) - look * 0.03, d.vec2f(0.18, 0.2), 0.12);
  color = laid(color, who.skin * d.vec3f(0.8, 0.7, 0.7), cover(neck, pixel));

  const ears = ellipse(d.vec2f(std.abs(back.x) - HEAD.x, back.y + 0.03), d.vec2f(0.11, 0.14));
  color = laid(color, who.skin * d.vec3f(0.9, 0.8, 0.8), cover(ears, pixel));

  // The head as a soft ball, with light from the upper left and warmth in its shade
  const skull = ellipse(head, HEAD);
  const ball = head / HEAD;
  const height = std.sqrt(std.max(1 - std.dot(ball, ball), 0));
  const light = std.dot(d.vec3f(ball, height), d.vec3f(-0.38, 0.52, 0.76));
  const shade = std.mix(
    d.vec3f(0.78, 0.65, 0.68),
    d.vec3f(1.05, 1.04, 1.03),
    std.smoothstep(-0.15, 0.85, light),
  );
  let skin = who.skin * shade;
  const cheek = d.vec2f(std.abs(face.x) - 0.33, face.y + 0.17);
  skin = laid(
    skin,
    d.vec3f(0.97, 0.36, 0.36),
    0.5 * mood.blush * std.exp(-std.dot(cheek, cheek) * 55),
  );

  if (who.beard === 1) {
    const jaw = (face.y + 0.38 - 1.8 * face.x * face.x) * 0.6;
    const beard = std.min(jaw, arc(face - d.vec2f(0, -0.17), 0.15, -0.05, 0.04));
    skin = laid(skin, who.hair * (0.64 + 0.25 * height), cover(beard, pixel));
  }

  // The mouth
  const width = std.max(mood.mouth, 0.02);
  const m = face + d.vec2f(0, 0.25);
  const n = std.clamp(m.x / width, -1, 1);
  const upper = mood.smile * n * n + mood.open * 0.3 * (1 - n * n);
  const lower = mood.smile * n * n - mood.open * 0.75 * (1 - n * n);
  // Round at the corners of the lips
  const lips = d.vec2f(std.max(m.y - upper, lower - m.y) * 0.8, std.abs(m.x) - width);
  const grin = std.length(std.max(lips, d.vec2f())) + std.min(std.max(lips.x, lips.y), 0) - 0.026;
  // Without a smile it opens into an oval
  const oval = ellipse(
    m + d.vec2f(0, mood.open * 0.24),
    d.vec2f(width + 0.02, mood.open * 0.53 + 0.03),
  );
  const gap = grin + (oval - grin) * std.saturate(mood.open * 10) * (1 - mood.teeth);
  const mouth = cover(gap, pixel);
  let inside = d.vec3f(0.34, 0.07, 0.12);
  inside = laid(
    inside,
    d.vec3f(0.95, 0.42, 0.42),
    cover(
      ellipse(m - d.vec2f(0, -mood.open * 0.72), d.vec2f(width * 0.72, 0.09 + mood.open * 0.12)),
      pixel,
    ) * std.saturate(mood.open * 9),
  );
  inside = laid(inside, WHITE, cover(upper - 0.065 - m.y, pixel) * mood.teeth);
  skin = laid(skin, inside, mouth);

  // A nose, by its shadow
  const nose = arc(face - d.vec2f(0, -0.09), 0.05, 0.03, 0.017);
  skin = laid(skin, who.skin * d.vec3f(0.72, 0.52, 0.52), cover(nose, pixel) * 0.75);

  // The eyes, mirrored about the nose, with pupils that aren't
  const outward = std.select(d.f32(-1), d.f32(1), face.x > 0);
  const eye = d.vec2f(std.abs(face.x) - 0.235, face.y - 0.05);
  const lids = std.max(mood.lids, shut);
  const size = d.vec2f(0.128, 0.155) * mood.eyes;
  // Lids meet a little below the middle, so a half-shut eye keeps its pupil
  const slit = std.abs(eye.y + 0.25 * size.y * lids) - size.y * (1 - lids);
  const white = std.max(ellipse(eye, size), slit);
  const seen = cover(white, pixel) * std.saturate((0.93 - lids) * 12);
  const turned = look * d.vec2f(0.058, 0.07) * mood.eyes * (1 - 0.7 * mood.hearts);
  const pupil = d.vec2f(eye.x * outward, eye.y) - turned;
  let iris = laid(WHITE, INK, cover(sdDisk(pupil, 0.09), pixel) * (1 - mood.hearts));
  iris = laid(iris, WHITE, cover(sdDisk(pupil - d.vec2f(-0.03, 0.036), 0.026), pixel));
  iris = laid(
    iris,
    d.vec3f(0.92, 0.12, 0.24),
    cover(heart(pupil + d.vec2f(0, 0.012), 0.102), pixel) * mood.hearts,
  );
  skin = laid(
    skin,
    who.skin * d.vec3f(0.6, 0.42, 0.42),
    cover(white - 0.016, pixel) * std.saturate((0.93 - lids) * 12) * 0.5,
  );
  skin = laid(skin, iris, seen);
  const cheer = std.select(d.f32(-1), mood.cheer, mood.lids > 0.5);
  const closed = arc(eye - d.vec2f(0, 0.035 * cheer), 0.115, -0.085 * cheer, 0.024);
  skin = laid(skin, INK, cover(closed, pixel) * std.saturate((lids - 0.9) * 12));

  const brow = d.vec2f(eye.x, eye.y - 0.225 - mood.brows - mood.frown * (eye.x / 0.12));
  skin = laid(skin, who.hair * 0.7, cover(arc(brow, 0.105, -0.03, 0.027), pixel) * 0.9);

  if (who.glasses === 1) {
    const rim = std.abs(sdRoundedBox2d(eye, d.vec2f(0.19, 0.175), 0.13)) - 0.018;
    const bridge = std.max(std.abs(face.y - 0.08) - 0.018, std.abs(face.x) - 0.06);
    skin = laid(skin, WHITE, 0.16 * cover(rim + 0.036, pixel));
    skin = laid(skin, INK, cover(std.min(rim, bridge), pixel));
  }

  color = laid(color, skin, cover(skull, pixel));

  // Hair or a hat, its shadow on the forehead and a band of shine
  const top = frontHair(front, who.style, who.side);
  const cast = std.exp(-16 * std.max(frontHair(front + d.vec2f(0, 0.05), who.style, who.side), 0));
  color = color * (1 - 0.22 * cast * cover(skull, pixel));
  const isHat = who.style === BEANIE;
  const stuff = std.select(who.hair, who.clothes * 0.94, isHat);
  const shine =
    std.exp(-90 * (std.length(front - d.vec2f(-0.06, 0.02)) - 0.55) ** 2) *
    std.saturate(0.5 - front.x);
  const strand = stuff * (0.86 + 0.24 * std.smoothstep(0.1, 0.75, front.y)) + 0.13 * shine;
  color = laid(color, strand, cover(top, pixel));
  const band = sdRoundedBox2d(front - d.vec2f(0, 0.375), d.vec2f(0.62, 0.095), 0.09);
  color = laid(color, stuff * 0.8, std.select(d.f32(0), cover(band, pixel), isHat));
  return color;
};

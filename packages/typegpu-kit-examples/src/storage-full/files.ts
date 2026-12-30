import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std } from 'typegpu';

/** Kinds of file, in the order of the storage bar. */
export const KINDS = [
  'photos',
  'apps',
  'videos',
  'screenshots',
  'voice',
  'chats',
  'likes',
  'other',
] as const;
export const [PHOTO, APP, VIDEO, SCREENSHOT, VOICE, CHAT, LIKE, OTHER] = [0, 1, 2, 3, 4, 5, 6, 7];

/** What a file is doing: free slot, packed in the case, thrown out of it, or in someone's hand. */
export const [GONE, PACKED, THROWN, HELD] = [0, 1, 2, 3];

/** A file. Lengths are in world units, where the case is about 3.5 wide. */
export const Item = d.struct({
  position: d.vec2f,
  velocity: d.vec2f,
  angle: d.f32,
  spin: d.f32,
  size: d.f32,
  /** The size it stops at when nothing stops it first. */
  goal: d.f32,
  kind: d.u32,
  state: d.u32,
  /** Random from 0 to 1. */
  seed: d.f32,
  /** Seconds in its state. */
  age: d.f32,
  /** Mean depth of its contacts in cells, for the squash. */
  pressure: d.f32,
});

/** The suitcase: half its size, its corner radius, and how far its sides bulge, 0 at rest. */
export const Case = d.struct({ half: d.vec2f, corner: d.f32, bulge: d.f32 });

/** Signed distance to the inside of the case, whose sides bow out by `bulge`. */
export const sdCase = (point: d.v2f, bag: d.Infer<typeof Case>) => {
  'use gpu';
  const along = std.min(std.abs(point / bag.half), d.vec2f(1));
  const bow = 1 + (1 - along.yx * along.yx) * bag.bulge * d.vec2f(0.5, 0.55);
  return sdRoundedBox2d(point / bow, bag.half, bag.corner);
};

const sdHeart = (at: d.v2f) => {
  'use gpu';
  // After Inigo Quilez's exact heart, point down
  const p = d.vec2f(std.abs(at.x), 0.55 - at.y * 0.6 + 0.02) * d.vec2f(0.6, 1);
  if (p.y + p.x > 1) {
    return (std.distance(p, d.vec2f(0.25, 0.75)) - Math.SQRT2 / 4) / 0.6;
  }
  const low = p - 0.5 * std.max(p.x + p.y, 0);
  const near = std.min(std.distance(p, d.vec2f(0, 1)), std.length(low));
  return (near * std.sign(p.x - p.y)) / 0.6;
};

/** Signed distance to a file's outline, in units of its size. */
export const sdShape = (p: d.v2f, kind: number, seed: number, time: number) => {
  'use gpu';
  if (kind === OTHER) {
    // Nobody can explain its outline
    const turn = std.atan2(p.y, p.x);
    const wobble =
      0.1 * std.sin(turn * 3 + seed * 40 + time * 0.9) + 0.05 * std.sin(turn * 5 - time * 1.3);
    return (std.length(p) - 1 - wobble) * 0.9;
  }
  if (kind === LIKE) return sdHeart(p);
  if (kind === CHAT) {
    const tail = sdRoundedBox2d(p - d.vec2f(-0.72, 0.62), d.vec2f(0.24, 0.24), 0.1);
    return std.min(sdRoundedBox2d(p, d.vec2f(1.12, 0.78), 0.42), tail);
  }
  let half = d.vec2f(0.92, 0.92);
  let corner = d.f32(0.44);
  if (kind === PHOTO) {
    half = d.vec2f(1.08, 0.86);
    corner = 0.2;
  }
  if (kind === VIDEO) {
    half = d.vec2f(1.3, 0.78);
    corner = 0.26;
  }
  if (kind === SCREENSHOT) {
    half = d.vec2f(0.6, 1.16);
    corner = 0.2;
  }
  if (kind === VOICE) {
    half = d.vec2f(1.5, 0.5);
    corner = 0.5;
  }
  return sdRoundedBox2d(p, half, corner);
};

export const turn = (v: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(c * v.x + s * v.y, c * v.y - s * v.x);
};

/** A world point in a file's own frame, in units of its size. */
export const localOf = (item: d.Infer<typeof Item>, point: d.v2f) => {
  'use gpu';
  return turn(point - item.position, item.angle) / item.size;
};

export const sdItem = (item: d.Infer<typeof Item>, point: d.v2f, time: number) => {
  'use gpu';
  return sdShape(localOf(item, point), item.kind, item.seed, time) * item.size;
};

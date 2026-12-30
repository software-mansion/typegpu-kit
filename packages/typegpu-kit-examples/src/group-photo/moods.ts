import { d, std, tgpu } from 'typegpu';

/** What a face does in a mood. Lengths are in tile inradii. */
export const Expression = d.struct({
  /** How far the lids are down, 0 to 1. */
  lids: d.f32,
  /** Which way shut lids bend: 1 up, as in laughing, and -1 down, as in sleep. */
  cheer: d.f32,
  /** Size of the eyes. */
  eyes: d.f32,
  /** Height of the brows, and how far their inner ends drop. */
  brows: d.f32,
  frown: d.f32,
  /** Half the width of the mouth, how far it opens and how far its corners rise. */
  mouth: d.f32,
  open: d.f32,
  smile: d.f32,
  blush: d.f32,
  /** 1 for hearts instead of pupils. */
  hearts: d.f32,
  /** 1 to show teeth and a tongue. */
  teeth: d.f32,
  /** How far the head tips back. */
  tip: d.f32,
  /** Backdrop, sRGB, and how much of it covers the member's own. */
  tint: d.vec3f,
  tinted: d.f32,
});

export const MOODS = ['calm', 'yawn', 'laugh', 'love', 'gasp', 'sulk'] as const;
export type Mood = (typeof MOODS)[number];
export const YAWN = MOODS.indexOf('yawn');

const FACES: Record<Mood, d.Infer<typeof Expression>> = {
  calm: {
    lids: 0,
    cheer: 0,
    eyes: 1,
    brows: 0,
    frown: 0,
    mouth: 0.15,
    open: 0,
    smile: 0.055,
    blush: 0.35,
    hearts: 0,
    teeth: 0,
    tip: 0,
    tint: d.vec3f(1),
    tinted: 0,
  },
  yawn: {
    lids: 1,
    cheer: -1,
    eyes: 1,
    brows: 0.07,
    frown: -0.05,
    mouth: 0.15,
    open: 0.36,
    smile: -0.02,
    blush: 0.2,
    hearts: 0,
    teeth: 0,
    tip: 1,
    tint: d.vec3f(0.35, 0.34, 0.66),
    tinted: 0.76,
  },
  laugh: {
    lids: 1,
    cheer: 1,
    eyes: 1,
    brows: 0.05,
    frown: 0,
    mouth: 0.26,
    open: 0.27,
    smile: 0.07,
    blush: 0.9,
    hearts: 0,
    teeth: 1,
    tip: 0.3,
    tint: d.vec3f(1, 0.76, 0.16),
    tinted: 0.76,
  },
  love: {
    lids: 0,
    cheer: 0,
    eyes: 1.12,
    brows: 0.05,
    frown: -0.02,
    mouth: 0.2,
    open: 0.12,
    smile: 0.08,
    blush: 1,
    hearts: 1,
    teeth: 1,
    tip: 0,
    tint: d.vec3f(1, 0.48, 0.56),
    tinted: 0.76,
  },
  gasp: {
    lids: 0,
    cheer: 0,
    eyes: 1.28,
    brows: 0.12,
    frown: -0.01,
    mouth: 0.09,
    open: 0.2,
    smile: -0.01,
    blush: 0,
    hearts: 0,
    teeth: 0,
    tip: -0.1,
    tint: d.vec3f(0.24, 0.72, 0.86),
    tinted: 0.76,
  },
  sulk: {
    lids: 0.3,
    cheer: -1,
    eyes: 0.95,
    brows: 0,
    frown: -0.055,
    mouth: 0.13,
    open: 0,
    smile: -0.07,
    blush: 0,
    hearts: 0,
    teeth: 0,
    tip: -0.35,
    tint: d.vec3f(0.38, 0.5, 0.68),
    tinted: 0.76,
  },
};

/** The face of someone who doesn't get what's so funny, after the moods in `EXPRESSIONS`. */
export const DEADPAN = MOODS.length;
const EXPRESSIONS = tgpu.const(d.arrayOf(Expression, MOODS.length + 1), [
  ...MOODS.map((mood) => Expression(FACES[mood])),
  Expression({ ...FACES.calm, lids: 0.36, brows: -0.045, mouth: 0.13, smile: -0.012, blush: 0 }),
]);

/** The face of someone calm. */
export const calm = () => {
  'use gpu';
  return Expression(EXPRESSIONS.$[0]);
};

const mixed = (a: number, b: number, t: number) => {
  'use gpu';
  return a + (b - a) * t;
};

/** The face `part` of the way from `p` to the mood `to`. */
export const toward = (p: d.InferGPU<typeof Expression>, to: number, part: number) => {
  'use gpu';
  const q = EXPRESSIONS.$[to];
  const t = d.f32(part);
  return Expression({
    // Eyes shut at once, or half of them would be all white
    lids: mixed(p.lids, q.lids, std.saturate(t * 2.5)),
    cheer: mixed(p.cheer, q.cheer, t),
    eyes: mixed(p.eyes, q.eyes, t),
    brows: mixed(p.brows, q.brows, t),
    frown: mixed(p.frown, q.frown, t),
    mouth: mixed(p.mouth, q.mouth, t),
    open: mixed(p.open, q.open, t),
    smile: mixed(p.smile, q.smile, t),
    blush: mixed(p.blush, q.blush, t),
    hearts: mixed(p.hearts, q.hearts, t),
    teeth: mixed(p.teeth, q.teeth, t),
    tip: mixed(p.tip, q.tip, t),
    tint: p.tint + (q.tint - p.tint) * t,
    tinted: mixed(p.tinted, q.tinted, t),
  });
};

// Where everything sits on the note, which stands up on a tall screen and lies down on a wide one

import { d } from 'typegpu';

/** Places on the note, in units of half its short side, from its middle with y up. */
export const Layout = d.struct({
  /** Half the note's width and height. */
  half: d.vec2f,
  /** The oval behind the portrait: its middle and radii. */
  oval: d.vec4f,
  /** The middle of the sitter's head, and the size of one of its units. */
  sitter: d.vec3f,
  sitterSize: d.f32,
  /** The dial: its middle and radius. */
  dial: d.vec2f,
  dialRadius: d.f32,
  /** Height of the balance's numerals. */
  numerals: d.f32,
  /** The two keys: the middle of each. */
  spend: d.vec2f,
  deposit: d.vec2f,
  /** Half the size of a key. */
  key: d.vec2f,
});

export type Placed = d.InferInput<typeof Layout> & {
  readonly half: d.v2f;
  readonly oval: d.v4f;
  readonly sitter: d.v3f;
  readonly dial: d.v2f;
  readonly spend: d.v2f;
  readonly deposit: d.v2f;
  readonly key: d.v2f;
  /** The middle of the stamp. */
  readonly stamp: d.v2f;
  readonly upright: boolean;
};

/** Lays the note out for a view `aspect` times as wide as it is tall. */
export function layoutFor(aspect: number): Placed {
  if (aspect >= 1) {
    const wide = Math.min(Math.max(aspect * 1.06, 1.5), 1.82);
    const oval = d.vec4f(wide - 0.84, -0.03, 0.66, 0.79);
    const dial = d.vec2f(-wide + 0.88, 0.0);
    return {
      upright: false,
      stamp: d.vec2f(oval.x - 0.46, -0.34),
      half: d.vec2f(wide, 1),
      oval,
      sitter: d.vec3f(oval.x, 0.25, -0.12),
      sitterSize: 0.48,
      dial,
      dialRadius: 0.62,
      numerals: 0.24,
      spend: d.vec2f(dial.x - 0.3, -0.76),
      deposit: d.vec2f(dial.x + 0.3, -0.76),
      key: d.vec2f(0.27, 0.075),
    };
  }
  const tall = Math.min(Math.max(1.02 / aspect, 1.97), 2.08);
  const oval = d.vec4f(0, tall - 1.16, 0.76, 0.86);
  const dial = d.vec2f(0, -tall + 0.98);
  return {
    upright: true,
    stamp: d.vec2f(-0.3, oval.y - 0.42),
    half: d.vec2f(1, tall),
    oval,
    sitter: d.vec3f(0, oval.y + 0.3, -0.12),
    sitterSize: 0.53,
    dial,
    dialRadius: 0.62,
    numerals: 0.235,
    spend: d.vec2f(-0.33, -tall + 0.23),
    deposit: d.vec2f(0.33, -tall + 0.23),
    key: d.vec2f(0.29, 0.075),
  };
}

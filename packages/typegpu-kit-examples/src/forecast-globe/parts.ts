/** What moves on its own, each a matrix in the model's `parts`. */
export const PART = {
  table: 0,
  plinth: 1,
  /** The town and everything else fixed in the globe. */
  town: 2,
  sky: 3,
  snowBase: 4,
  snowMiddle: 5,
  snowHead: 6,
  hat: 7,
  dogBody: 8,
  dogHead: 9,
  dogTail: 10,
  dogLegs: [11, 12, 13, 14],
  /** What lightning shows of the dog. */
  bones: 15,
  boneHead: 16,
  sun: 17,
  cloud: 18,
  bolt: 19,
  dogEars: 20,
  stick: 21,
} as const;
export const PARTS = 22;

/** The glass has a radius of 1, and what it holds ends here. */
export const INNER = 0.955;
/** The plinth: its middle and size in the globe's frame, and its corners' radius. */
export const PLINTH = {
  y: -1.38,
  width: 2.36,
  height: 0.86,
  depth: 1.4,
  corner: 0.25,
  bevel: 0.065,
};
/** Height of the table under the globe's middle. */
export const TABLE = PLINTH.y - PLINTH.height / 2;

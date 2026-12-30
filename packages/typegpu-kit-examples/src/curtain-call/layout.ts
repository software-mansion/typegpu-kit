// Where everything hangs, in world units: the player's window is centred on the origin with its
// face at z 0, the house in front of it and the stage behind

/** Particles across each half of the curtain, and down it, its fringe included. */
export const COLS = 192;
export const ROWS = 112;
/** Rows at the bottom that hang free of their neighbours: the strands of the fringe. */
export const FRINGE = 10;
/** The row the fringe is sewn to. */
export const HEM = ROWS - 1 - FRINGE;
/** Halves of the curtain: the left, then the right. */
export const HALVES = 2;
export const COUNT = COLS * ROWS * HALVES;

/** Velvet across a half, as a multiple of the width it hangs in. */
export const FULLNESS = 2.1;
/** Pleats a half is sewn into. */
export const PLEATS = 7;
/** Depth the two halves hang at. The right one hangs in front, so their edges overlap. */
export const HANG = [-0.225, -0.2] as const;

export interface Layout {
  /** Half the window's width and height. */
  readonly window: readonly [number, number];
  /** Half the card's width, and its top and bottom. */
  readonly card: { readonly x: number; readonly top: number; readonly bottom: number };
  /** Height of the scrubber's line and of the row of buttons. */
  readonly scrubber: number;
  readonly buttons: number;
  /** World width and height the view has to hold, centred on `middle`. */
  readonly fit: readonly [number, number];
  readonly middle: number;
  /** Height of the curtain's top and of its fringe's tips. */
  readonly top: number;
  readonly tips: number;
  /** Height of the stage above its place in the wide window. */
  readonly lift: number;
  /** How much nearer the stage stands than in the wide window. */
  readonly near: number;
  /** Width each half hangs in when shut. */
  readonly half: number;
}

/** World units of card round the window. */
export const RIM = 0.075;

const layout = (
  x: number,
  y: number,
  fit: readonly [number, number],
  middle: number,
  near: number,
): Layout => ({
  window: [x, y],
  card: { x: x + RIM, top: y + RIM, bottom: -y - 0.36 },
  scrubber: -y - 0.105,
  buttons: -y - 0.23,
  fit,
  middle,
  top: y + 0.07,
  tips: -y + 0.012,
  lift: 0.9 - y,
  near,
  half: x + 0.13,
});

/** A wide video, and a tall one that fills a phone held upright. */
export const WIDE = layout(1.6, 0.9, [3.6, 2.76], -0.285, 1);
export const TALL = layout(0.96, 1.46, [2.12, 3.98], -0.27, 1.14);

/** Aspect ratios below this take the tall window. */
const UPRIGHT = 0.95;
export const layoutFor = (aspect: number) => (aspect < UPRIGHT ? TALL : WIDE);

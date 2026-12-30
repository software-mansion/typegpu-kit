// Where everything on the form stands, in units: x to the right and y down from the page's top
// left corner. A wide page is 1.6 by 1, and a tall one 0.68 by 1.36

export type Point = readonly [number, number];

export interface Rect {
  readonly at: Point;
  readonly half: Point;
}

/** A part of the page's relief: a rounded box, raised or sunken, with a lip around it. */
export interface Part extends Rect {
  readonly radius: number;
  /** Height over the page. Negative sinks it. */
  readonly rise: number;
  /** How far in from its edge it reaches its full height. */
  readonly bevel: number;
  /** Height of the rim outside its edge. Default 0. */
  readonly lip?: number;
  readonly ink?: 'black' | 'accent';
  /** Whether its rim is the field's, which dips and rises as a lock. */
  readonly dips?: boolean;
}

export type Ink = 'black' | 'engraved' | 'knockout' | 'accent';

export interface Words {
  readonly text: string;
  readonly at: Point;
  readonly em: number;
  readonly ink?: Ink;
  readonly align?: 'left' | 'center' | 'right';
  readonly tracking?: number;
}

/** The values CSS gives `overflow` that the form offers. */
export const MODES = ['visible', 'hidden', 'scroll'] as const;
export type Mode = (typeof MODES)[number];

/** How wide the field's rim is, in units. */
export const RIM = 0.018;
/** Height of the field's rim over the page and depth of its floor under it. */
export const LIP = 0.013;
export const DEEP = 0.056;
/** Depth of the engraving. */
export const CUT = 0.03;
/** The longest answer the form asks for. */
export const LIMIT = 8;

export interface Layout {
  readonly size: Point;
  readonly field: Rect & { readonly em: number };
  /** Where the field's rim dips, by x, and how much of the way, from 0 to 1. */
  readonly dips: readonly { readonly x: number; readonly depth: number }[];
  /** The plug in the field, which is its clear button. */
  readonly plug: Point;
  readonly segments: Readonly<Record<Mode, Rect>>;
  readonly check: Rect;
  /** The engraving's full stop, a round pit, and the x a letter comes down by to miss the controls. */
  readonly stop: { readonly at: Point; readonly radius: number; readonly by: number };
  readonly send: Rect;
  /** Grooves the engraved letters stand in. */
  readonly lines: readonly Rect[];
  readonly parts: readonly Part[];
  readonly words: readonly Words[];
  readonly counter: Words;
}

const box = (x: number, y: number, w: number, h: number): Rect => ({ at: [x, y], half: [w, h] });

/** Adds the relief of the places a page's layout gives. */
function furnish(at: Omit<Layout, 'parts'>): Layout {
  const { field, segments, check, send, lines, stop } = at;
  const parts: Part[] = [
    { ...field, radius: 0.04, rise: -DEEP, bevel: 0.022, lip: LIP, dips: true },
    // The field's modes lie in a shallow tray
    {
      at: segments.hidden.at,
      half: [segments.hidden.half[0] * 3 + 0.006, segments.hidden.half[1] + 0.006],
      radius: 0.026,
      rise: -0.007,
      bevel: 0.004,
    },
    { ...check, radius: 0.012, rise: -0.03, bevel: 0.005, lip: 0.004 },
    { ...send, radius: send.half[1], rise: 0.026, bevel: 0.01, ink: 'black' },
    {
      at: stop.at,
      half: [stop.radius, stop.radius],
      radius: stop.radius,
      rise: -CUT,
      bevel: 0.004,
    },
    ...lines.map((line): Part => ({ ...line, radius: 0.012, rise: -CUT, bevel: 0.006 })),
  ];
  return { ...at, parts };
}

const wide = furnish({
  size: [1.6, 1],
  field: { ...box(0.8, 0.29, 0.722, 0.126), em: 0.29 },
  dips: [
    { x: 1.04, depth: 1 },
    { x: 0.42, depth: 0.8 },
  ],
  plug: [1.43, 0.29],
  segments: {
    visible: box(0.324, 0.485, 0.07, 0.02),
    hidden: box(0.464, 0.485, 0.07, 0.02),
    scroll: box(0.604, 0.485, 0.07, 0.02),
  },
  check: box(0.872, 0.52, 0.03, 0.03),
  stop: { at: [1.45, 0.882], radius: 0.034, by: 1.05 },
  send: box(1.375, 0.52, 0.135, 0.044),
  words: [
    { text: 'How are you?', at: [0.075, 0.124], em: 0.1, tracking: -0.035 },
    { text: 'overflow:', at: [0.08, 0.4965], em: 0.034 },
    { text: 'visible', at: [0.324, 0.4955], em: 0.031, align: 'center' },
    { text: 'hidden', at: [0.464, 0.4955], em: 0.031, align: 'center' },
    { text: 'scroll', at: [0.604, 0.4955], em: 0.031, align: 'center' },
    { text: 'Long answers may affect other elements.', at: [0.08, 0.563], em: 0.029 },
    { text: 'Let it all out', at: [0.925, 0.532], em: 0.036 },
    { text: 'Send', at: [1.375, 0.5355], em: 0.045, align: 'center', ink: 'knockout' },
    { text: 'not fine', at: [0.762, 0.918], em: 0.4, align: 'center', ink: 'engraved' },
  ],
  lines: [{ ...box(0.8, 0.934, 0.7, 0.018) }],
  counter: { text: '', at: [1.522, 0.124], em: 0.07, align: 'right', tracking: -0.02 },
});

const tall = furnish({
  size: [0.68, 1.36],
  field: { ...box(0.34, 0.32, 0.296, 0.125), em: 0.134 },
  dips: [
    { x: 0.52, depth: 1 },
    { x: 0.2, depth: 0.88 },
  ],
  plug: [0.585, 0.26],
  segments: {
    visible: box(0.285, 0.52, 0.066, 0.02),
    hidden: box(0.417, 0.52, 0.066, 0.02),
    scroll: box(0.549, 0.52, 0.066, 0.02),
  },
  check: box(0.08, 0.612, 0.028, 0.028),
  stop: { at: [0.6, 1.242], radius: 0.026, by: 0.372 },
  send: box(0.525, 0.615, 0.105, 0.036),
  words: [
    { text: 'How are you?', at: [0.042, 0.142], em: 0.078, tracking: -0.035 },
    { text: 'overflow:', at: [0.047, 0.531], em: 0.032 },
    { text: 'visible', at: [0.285, 0.5305], em: 0.029, align: 'center' },
    { text: 'hidden', at: [0.417, 0.5305], em: 0.029, align: 'center' },
    { text: 'scroll', at: [0.549, 0.5305], em: 0.029, align: 'center' },
    { text: 'Let it all out', at: [0.13, 0.623], em: 0.034 },
    { text: 'Send', at: [0.525, 0.628], em: 0.04, align: 'center', ink: 'knockout' },
    { text: 'not', at: [0.31, 0.95], em: 0.31, align: 'center', ink: 'engraved' },
    { text: 'fine', at: [0.31, 1.268], em: 0.31, align: 'center', ink: 'engraved' },
  ],
  lines: [{ ...box(0.34, 0.964, 0.25, 0.015) }, { ...box(0.34, 1.282, 0.295, 0.016) }],
  counter: { text: '', at: [0.635, 0.142], em: 0.058, align: 'right', tracking: -0.02 },
});

/** The page for a picture's proportions. */
export const layoutOf = (size: { readonly width: number; readonly height: number }): Layout =>
  size.width > size.height * 0.95 ? wide : tall;

export const within = ({ at, half }: Rect, [x, y]: Point, slack = 0) =>
  Math.abs(x - at[0]) < half[0] + slack && Math.abs(y - at[1]) < half[1] + slack;

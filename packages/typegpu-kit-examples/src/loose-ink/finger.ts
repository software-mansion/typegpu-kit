import { passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Vec } from './form.ts';

/** A hand that points: `#` is ink, `o` paper, and its fingertip is at the top. */
const HAND = [
  '.....##..........',
  '....#oo#.........',
  '....#oo#.........',
  '....#oo#.........',
  '....#oo#.........',
  '....#oo###.......',
  '....#oo#oo###....',
  '....#oo#oo#oo##..',
  '.##.#oo#oo#oo#o#.',
  '#oo##oooooooo#oo#',
  '#ooo#ooooooooooo#',
  '.#oo#ooooooooooo#',
  '..#ooooooooooooo#',
  '...#oooooooooooo#',
  '...#ooooooooooo#.',
  '....#oooooooooo#.',
  '....#ooooooooo#..',
  '.....#oooooooo#..',
  '.....##########..',
] as const;
const WIDTH = HAND[0].length;
const TIP = 6;

const bits = (mark: string) =>
  HAND.map((row) => [...row].reduce((sum, one, i) => sum | (one === mark ? 1 << i : 0), 0) >>> 0);
const inked = tgpu.const(d.arrayOf(d.u32, HAND.length), bits('#'));
const blank = tgpu.const(d.arrayOf(d.u32, HAND.length), bits('o'));

const Place = d.struct({
  /** The fingertip, from 0 to 1 from the top left. */
  tip: d.vec2f,
  /** A pixel of the hand, as a part of the picture. */
  pixel: d.vec2f,
  shown: d.f32,
});
const HandVertex = d.struct({ position: d.vec4f, at: d.vec2f });

export interface Colours {
  readonly $: { readonly ink: d.v3f; readonly paper: d.v3f };
}

/** The hand that shows what a touch does while nobody touches. */
export function createFinger(root: TgpuRoot, colours: Colours) {
  const place = root.createUniform(Place);
  const drawing = passes.drawing({
    label: 'finger',
    Vertex: HandVertex,
    at: (vertex) => {
      'use gpu';
      const corner = d.vec2f(d.f32(vertex & 1), d.f32(vertex >>> 1));
      const at = corner * d.vec2f(WIDTH, HAND.length);
      const on = place.$.tip + (at - d.vec2f(TIP, 0)) * place.$.pixel;
      const position = d.vec4f(on.x * 2 - 1, 1 - on.y * 2, 0, 1) * place.$.shown;
      return HandVertex({ position, at });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const cell = d.vec2u(std.max(vertex.at, d.vec2f()));
      const row = std.min(cell.y, HAND.length - 1);
      const ink = (inked.$[row] >>> cell.x) & 1;
      const paper = (blank.$[row] >>> cell.x) & 1;
      if (ink + paper === 0) {
        std.discard();
      }
      return d.vec4f(std.mix(colours.$.paper, colours.$.ink, d.f32(ink)), 1);
    },
    depthStencil: { depthCompare: 'always', depthWriteEnabled: false },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4),
  });

  return {
    drawing,
    /** Puts the fingertip at `x` and `y` on a picture of `width` by `height`, or hides the hand. */
    place(at: { x: number; y: number } | undefined, size: { width: number; height: number }) {
      const pixel = Math.max(1, Math.round(Math.min(size.height, size.width * 1.3) / 200));
      place.write({
        tip: at
          ? d.vec2f(
              Math.round(at.x * size.width) / size.width,
              Math.round(at.y * size.height) / size.height,
            )
          : d.vec2f(),
        pixel: d.vec2f(pixel / size.width, pixel / size.height),
        shown: at ? 1 : 0,
      });
    },
  };
}

/** What the hand does at a moment of the show, at a point given in world units. */
export interface Act {
  readonly at: Vec;
  readonly tap?: boolean;
  readonly rub?: 'start' | 'on' | 'end' | undefined;
}

const TAP = 0.3;
/** The hand's sweep through the heap, along the paper from right to left. */
const SWEEP = { from: 2.6, for: 0.75, right: 1.5, left: -1.4, y: 0.16, z: 0.98 };
/** The rub: when it starts, how long it takes, and its zigzag's middle, height and width. */
const RUBBING = { from: 8.4, for: 1.35, x: 0.4, top: 1.0, bottom: 0.3, wide: 0.34, turns: 2.5 };
/** Seconds the show takes, and where it picks up again after a visitor leaves. */
export const SHOW = 12.4;
export const RESUME = 5.8;

const ease = (t: number) => {
  const x = Math.min(1, Math.max(0, t));
  return x * x * (3 - 2 * x);
};
const zigzag = (t: number) => {
  const phase = t * RUBBING.turns;
  const swing = 1 - 4 * Math.abs(phase - Math.floor(phase + 0.5));
  return {
    x: RUBBING.x + Math.sin((swing * Math.PI) / 2) * -RUBBING.wide,
    y: RUBBING.top + (RUBBING.bottom - RUBBING.top) * t,
  };
};

/** The nose, in the form's space. */
const NOSE: Vec = [0, 1.17, 0.92];

/**
 * The form's turn past its first, and the camera: its part of its distance, the point beside the
 * form's axis that it looks at, and its angle above the paper, by second.
 */
const KEYS = [
  { at: 0, turn: 0, near: 1, x: 0.08, y: 1.06, pitch: 0.21 },
  { at: 1.1, turn: 0.02, near: 1.05, x: 0.06, y: 1.04, pitch: 0.2 },
  { at: 2.5, turn: 0.1, near: 0.88, x: 0, y: 0.84, pitch: 0.2 },
  { at: 3.5, turn: 0.12, near: 0.88, x: 0, y: 0.84, pitch: 0.24 },
  { at: 5.6, turn: 0.35, near: 0.98, x: 0.04, y: 1.05, pitch: 0.19 },
  { at: 7.2, turn: 0.86, near: 0.46, x: 0.2, y: 1.3, pitch: 0.16 },
  { at: 8.4, turn: -0.38, near: 0.92, x: 0.14, y: 1.06, pitch: 0.21 },
  { at: 9.95, turn: -0.4, near: 0.92, x: 0.14, y: 1.06, pitch: 0.21 },
  { at: 11.7, turn: 0, near: 1, x: 0.08, y: 1.06, pitch: 0.21 },
  { at: SHOW, turn: 0, near: 1, x: 0.08, y: 1.06, pitch: 0.21 },
];
type Pose = Omit<(typeof KEYS)[number], 'at'>;
const BLINKS = [6.2, 7.9, 11.95];
/** Seconds the eyes take to shut and open. */
const BLINK = 0.32;

/** The pose of the form and the camera `now` seconds into the show. */
export function pose(now: number): Pose {
  const next = Math.max(
    1,
    KEYS.findIndex(({ at }) => at >= now),
  );
  const [a, b] = [KEYS[next - 1]!, KEYS[next]!];
  const t = ease((now - a.at) / (b.at - a.at));
  const between = (key: keyof Pose) => a[key] + (b[key] - a[key]) * t;
  return {
    turn: between('turn'),
    near: between('near'),
    x: between('x'),
    y: between('y'),
    pitch: between('pitch'),
  };
}

/** How far the eyes are shut `since` seconds after they began to, 0 to 1. */
export const blink = (since: number) =>
  Math.min(1, Math.max(0, 1.7 - Math.abs(since / BLINK - 0.5) * 3.4));
/** How far they are shut `now` seconds into the show. */
export const shut = (now: number) => Math.max(...BLINKS.map((at) => blink(now - at)));

/**
 * The show without a visitor: a tap on the nose that spills everything, a pause for the ink to
 * climb back, then a rub that scrapes a zigzag off. `before` and `now` are seconds into it, and
 * `turn` is the form's.
 */
export function act(before: number, now: number, turn: number): Act | undefined {
  const nose: Vec = [Math.sin(turn) * NOSE[2], NOSE[1], Math.cos(turn) * NOSE[2]];
  const passed = (at: number) => (before < at || before > now) && now >= at;
  /** The hand on its way off the picture, 0 to 1, from beside the nose. */
  const leaving = (away: number, up: number): Vec => [
    nose[0] + away * 1.3,
    nose[1] + up - away * 2.4,
    nose[2],
  ];
  if (now < 1.2) {
    const up = -0.13 * (1 - ease(now / TAP));
    return { at: leaving(ease((now - 0.4) / 0.7), up), tap: passed(TAP) };
  }
  const touching = ({ from, for: long }: { from: number; for: number }): Act['rub'] => {
    if (passed(from)) return 'start';
    if (passed(from + long)) return 'end';
    return now > from && now < from + long ? 'on' : undefined;
  };
  const swept = (now - SWEEP.from) / SWEEP.for;
  if (swept > -0.6 && swept < 1.6) {
    const x = SWEEP.right + (SWEEP.left - SWEEP.right) * swept;
    return { at: [x, SWEEP.y, SWEEP.z], rub: touching(SWEEP) };
  }
  const { from: start, for: long } = RUBBING;
  if (now > start - 0.9 && now < start + long + 0.8) {
    const on = zigzag(Math.min(1, Math.max(0, (now - start) / long)));
    const away = ease((start - now) / 0.9) + ease((now - start - long) / 0.8);
    return { at: [on.x + away * 1.2, on.y - away * 1.6, 0.4], rub: touching(RUBBING) };
  }
  if (now > SHOW - 1.1) return { at: leaving(1 - ease((now - SHOW + 1.1) / 1.05), -0.13) };
  return undefined;
}

// The clipboard app as a real desk: its cards and buttons are raised blocks that the silk lies
// on, placed for a wide or a tall screen

import { d, std, type TgpuRoot } from 'typegpu';
import { BOXERS, CARDS } from './designs.ts';

export const CARD = 0;
export const PASTE = 1;
export const UNDO = 2;
const BLOCKS = CARDS.length + 2;

export const Block = d.struct({
  middle: d.vec2f,
  half: d.vec2f,
  radius: d.f32,
  height: d.f32,
  kind: d.u32,
  design: d.u32,
  /** The middle of a paste button's slot, from the button's own. */
  slot: d.f32,
  /** 1 while its thing is out on the rope, and for a button how far it is pressed. */
  gone: d.size(12, d.f32),
});
export type Block = d.Infer<typeof Block>;

const PASTE_HEIGHT = 0.5;
const UNDO_HEIGHT = 0.26;
const CARD_HEIGHT = 0.12;
/** Share of its height that a pressed button sinks. */
const SINK = { paste: 0.22, undo: 0.65 };

interface Place {
  readonly x: number;
  readonly z: number;
}

/** A line of type lying on the desk. */
export interface Line extends Place {
  readonly text: string;
  readonly em: number;
  readonly tone: 'ink' | 'faint' | 'pale' | 'label' | 'wine';
  readonly y?: number;
  /** The block it is printed on, which it moves with. */
  readonly on?: number;
  /** Whether it only shows for what should not have been copied, or only until then. */
  readonly remark?: boolean;
  readonly align?: 'left' | 'center';
}

export interface Layout {
  readonly paste: Place;
  /** The middle of the slot and of the word, from the paste button's own. */
  readonly slot: number;
  readonly word: number;
  readonly undo: Place;
  readonly cards: readonly Place[];
  readonly lines: readonly Line[];
  /** Half the width of the desk the camera shows, and where it looks. */
  readonly half: number;
  readonly aim: Place;
  /** Where the idle hand pulls to, in turn. */
  readonly pulls: readonly Place[];
}

const SUBTITLE = 'Clipboard';
const SLOGAN = 'Nothing up\nmy sleeve.';
const REMARK = 'Copied\n11 years ago.';
const NAMES = ['Colour', 'Message', 'Sticker', 'Photo', 'Table', 'Password'];
const captions = (cards: readonly Place[]): Line[] =>
  cards.map(({ x, z }, i) => ({
    x,
    z: z + 0.93,
    y: CARD_HEIGHT,
    text: NAMES[i]!,
    em: 0.25,
    tone: 'faint',
  }));
const buttons = (paste: Place, word: number, undo: Place): Line[] => [
  {
    x: paste.x,
    z: paste.z + word,
    y: PASTE_HEIGHT,
    text: 'Paste',
    em: 0.72,
    tone: 'pale',
    on: CARDS.length,
  },
  {
    x: undo.x + 0.18,
    z: undo.z,
    y: UNDO_HEIGHT,
    text: 'Undo',
    em: 0.42,
    tone: 'ink',
    on: CARDS.length + 1,
  },
];

const wide: Layout = (() => {
  const paste = { x: -5.35, z: -1.3 };
  const undo = { x: -6.05, z: 0.75 };
  const cards = CARDS.map((_, i) => ({ x: -5.85 + i * 2.34, z: 3.5 }));
  return {
    paste,
    slot: -0.3,
    word: 0.47,
    undo,
    cards,
    half: 8,
    aim: { x: 0, z: -0.15 },
    lines: [
      { x: -7.1, z: -4.3, text: 'Tuck', em: 0.78, tone: 'ink', align: 'left' },
      { x: -5.05, z: -4.24, text: SUBTITLE, em: 0.36, tone: 'faint', align: 'left', remark: false },
      {
        x: -4.7,
        y: 2.6,
        z: -2.1,
        text: REMARK,
        em: 0.76,
        tone: 'wine',
        align: 'left',
        remark: true,
      },
      { x: -6.85, z: 1.92, text: 'Copied today', em: 0.3, tone: 'faint', align: 'left' },
      { x: -2.5, z: -1.6, text: SLOGAN, em: 1.75, tone: 'label', align: 'left' },
      ...captions(cards),
      ...buttons(paste, 0.47, undo),
    ],
    pulls: [
      { x: 6.2, z: -2 },
      { x: 5.6, z: 1 },
      { x: 6.4, z: -1 },
      { x: 5, z: 0.4 },
      { x: 6.2, z: -2.8 },
      { x: 5.2, z: 1.2 },
    ],
  };
})();

const tall: Layout = (() => {
  const paste = { x: -1.85, z: -5.6 };
  const undo = { x: 2.1, z: -5.1 };
  const cards = CARDS.map((_, i) => ({
    x: (i % 3) * 2.45 - 2.45,
    z: 4 + Math.floor(i / 3) * 2.75,
  }));
  // Its rope runs down the screen, so the word stands over the slot
  return {
    paste,
    slot: 0.5,
    word: -0.3,
    undo,
    cards,
    half: 4,
    aim: { x: 0, z: -0.3 },
    lines: [
      { x: -3.45, z: -8.1, text: 'Tuck', em: 0.78, tone: 'ink', align: 'left' },
      { x: -1.4, z: -8.04, text: SUBTITLE, em: 0.36, tone: 'faint', align: 'left' },
      {
        x: -3.3,
        y: 2.6,
        z: -1.1,
        text: REMARK,
        em: 0.86,
        tone: 'wine',
        align: 'left',
        remark: true,
      },
      { x: -3.45, z: 2.35, text: 'Copied today', em: 0.3, tone: 'faint', align: 'left' },
      { x: -3.4, z: -1.1, text: SLOGAN, em: 1.3, tone: 'label', align: 'left', remark: false },
      ...captions(cards),
      ...buttons(paste, -0.3, undo),
    ],
    pulls: [
      { x: 1.8, z: 4.8 },
      { x: 0.7, z: 5.4 },
      { x: 2.3, z: 3.9 },
      { x: 1.2, z: 5.8 },
      { x: 2.4, z: 4.8 },
      { x: 0.4, z: 4.4 },
    ],
  };
})();

/** Half a card's sides, and how much it swells as its silk leaves or returns. */
const HALF: readonly [number, number] = [1.06, 1.22];
const SWELL = 0.08;

export const layoutOf = (aspect: number): Layout => (aspect >= 0.9 ? wide : tall);

const blocksOf = (layout: Layout): d.InferInput<typeof Block>[] => [
  ...CARDS.map((design, i) => ({
    middle: [layout.cards[i]!.x, layout.cards[i]!.z] as const,
    half: HALF,
    radius: 0.24,
    height: CARD_HEIGHT,
    kind: CARD,
    design,
    slot: 0,
    gone: 0,
  })),
  {
    middle: [layout.paste.x, layout.paste.z],
    half: [1.7, 1.02],
    radius: 0.62,
    height: PASTE_HEIGHT,
    kind: PASTE,
    design: 0,
    slot: layout.slot,
    gone: 0,
  },
  {
    middle: [layout.undo.x, layout.undo.z],
    half: [1.05, 0.42],
    radius: 0.42,
    height: UNDO_HEIGHT,
    kind: UNDO,
    design: 0,
    slot: 0,
    gone: 0,
  },
];

const STILL: readonly [number, number] = [0, 0];

export function createDesk(root: TgpuRoot, aspect: number) {
  let layout = layoutOf(aspect);
  let rows = blocksOf(layout);
  let changed = false;
  /** How far the paste button gives way to a rope that will not come. */
  let leant: [number, number] = [0, 0];
  const blocks = root.createUniform(d.arrayOf(Block, BLOCKS), rows);

  /** Share of its slide that silk loses on the desk per unit it presses in. */
  const GRIP = 9;

  /**
   * Keeps a point `skin` off the desk and its blocks, and rubs what it slid since `before`
   * against them.
   */
  const contact = (point: d.v3f, before: d.v3f, skin: number) => {
    'use gpu';
    let p = d.vec3f(point);
    let deep = skin - p.y;
    let normal = d.vec3f(0, 1, 0);
    if (deep > 0) p.y = skin;
    if (p.y < PASTE_HEIGHT + skin) {
      for (const k of std.range(BLOCKS)) {
        const block = blocks.$[k];
        const top = block.height + skin - p.y;
        const off = p.xz - block.middle;
        const q = std.abs(off) - block.half + block.radius;
        const outer = std.max(q, d.vec2f());
        const reach = std.length(outer);
        const side = block.radius + skin - reach - std.min(std.max(q.x, q.y), 0);
        if (top <= 0 || side <= 0) continue;
        if (top < side * 1.5) {
          p.y += top;
          deep = std.max(deep, top);
          normal = d.vec3f(0, 1, 0);
        } else {
          let out = d.vec2f(0, 1);
          if (reach > 1e-4) out = outer / reach;
          else if (q.x > q.y) out = d.vec2f(1, 0);
          out *= std.select(d.vec2f(-1), d.vec2f(1), std.ge(off, d.vec2f()));
          p += d.vec3f(out.x, 0, out.y) * side;
          deep = std.max(deep, side);
          normal = d.vec3f(out.x, 0, out.y);
        }
      }
    }
    if (deep > 0) {
      const moved = p - before;
      const slide = moved - normal * std.dot(moved, normal);
      p -= slide * std.min(1, deep * GRIP + 0.012);
    }
    return p;
  };

  return {
    blocks,
    count: BLOCKS,
    /** Which blocks the buttons are, after the cards. */
    paste: CARDS.length,
    undo: CARDS.length + 1,
    boxers: BOXERS,
    contact,
    get layout() {
      return layout;
    },
    /** The slot's middle in the world. */
    get mouth(): [number, number, number] {
      return [
        layout.paste.x + leant[0],
        rows[CARDS.length]!.height - 0.02,
        layout.paste.z + layout.slot + leant[1],
      ];
    },
    /** Lays the desk out for a new aspect ratio, and returns whether that moved anything. */
    fit(next: number) {
      const wanted = layoutOf(next);
      if (wanted === layout) return false;
      layout = wanted;
      rows = blocksOf(layout);
      leant = [0, 0];
      changed = true;
      return true;
    },
    /** Shows how far card or button `at` is emptied or pressed. */
    show(at: number, gone: number) {
      const row = rows[at]!;
      if (Math.abs(row.gone! - gone) < 0.002) return;
      changed = true;
      row.gone = gone;
      if (row.kind === CARD) {
        const swell = 1 + SWELL * Math.sin(Math.PI * gone);
        row.half = [HALF[0] * swell, HALF[1] * swell];
      }
      if (row.kind === PASTE) row.height = PASTE_HEIGHT * (1 - SINK.paste * gone);
      if (row.kind === UNDO) row.height = UNDO_HEIGHT * (1 - SINK.undo * gone);
    },
    /** Drags the paste button along by a pull. */
    lean(x: number, z: number) {
      if (Math.hypot(x - leant[0], z - leant[1]) < 0.002) return;
      leant = [x, z];
      rows[CARDS.length]!.middle = [layout.paste.x + x, layout.paste.z + z];
      changed = true;
    },
    /** Where block `at` has moved to from its place in the layout. */
    shift: (at: number) => (at === CARDS.length ? leant : STILL),
    /** The height of block `at`'s top. */
    top: (at: number) => rows[at]!.height,
    /** Uploads what changed since the last frame, and returns whether anything did. */
    flush() {
      const had = changed;
      if (had) blocks.write(rows);
      changed = false;
      return had;
    },
    /** The block under a point on the desk, or -1. */
    at(x: number, z: number) {
      return rows.findIndex(({ middle, half }) => {
        const [mx, mz] = middle as readonly [number, number];
        const [hx, hz] = half as readonly [number, number];
        return Math.abs(x - mx) < hx + 0.1 && Math.abs(z - mz) < hz + 0.1;
      });
    },
  };
}
export type Desk = ReturnType<typeof createDesk>;

// What is printed, stitched and knitted on the washing, one layer of a texture for each piece

import { passes, targets, text, type Font } from '@typegpu/kit';
import { hexToLinearRgb } from './colours.ts';
import { d, std, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import {
  CORAL,
  CREAM,
  GREEN,
  LEAF,
  LIME,
  PINK,
  ROSE,
  STITCH,
  WHITE,
  box,
  boxersDye,
  cover,
  grain,
  jerseyDye,
  knit,
  linenDye,
  pillowDye,
  towelDye,
} from './dyes.ts';
import { PIECE, PIECES } from './pieces.ts';
import { SCARF, SCARF_AT, SHEET, SHEET_AT, SOCK, SOCK_AT, type Chart } from './stitches.ts';

const SIZE = { width: 1024, height: 1024 };
const LONGEST = 16;

interface Print {
  readonly piece: number;
  readonly words: string;
  readonly at: readonly [u: number, v: number];
  readonly em: number;
  readonly color: string;
  readonly align?: 'left' | 'center' | 'right';
  readonly tracking?: number;
}

const NAVY = '#17306b';
const jersey = (piece: number): readonly Print[] => [
  { piece, words: 'MAMMA', at: [0, -0.25], em: 0.158, color: NAVY, tracking: 0.05 },
  { piece, words: 'MISSED CALLS', at: [0, -0.985], em: 0.082, color: NAVY, tracking: 0.08 },
];

/** Sewn-on labels, the head of each notification: the app, and when it came. */
const LABELS = [
  { piece: PIECE.sheet, at: [-0.1, -1.19], size: 1.8, words: 'NONNA 2 min', hue: '#d64a3a' },
  { piece: PIECE.boxers, at: [-0.055, -0.068], size: 1.45, words: 'DIARY now', hue: '#2f7de1' },
  { piece: PIECE.towel, at: [-0.08, -0.86], size: 1.95, words: 'LIDO now', hue: '#f2784b' },
  { piece: PIECE.pillowcase, at: [-0.07, -0.6], size: 1.75, words: 'SNOOZY 7:10', hue: '#6a5acd' },
] as const;

const PRINTS: readonly Print[] = [
  {
    piece: PIECE.boxers,
    words: 'DAILY BRIEF',
    at: [0, -0.2],
    em: 0.098,
    color: '#c22a2f',
    tracking: 0.01,
  },
  {
    piece: PIECE.boxers,
    words: 'IN 5 MIN',
    at: [0, -0.305],
    em: 0.08,
    color: '#c22a2f',
    tracking: 0.03,
  },
  {
    piece: PIECE.towel,
    words: 'RESERVED',
    at: [0, -0.36],
    em: 0.142,
    color: '#ffffff',
    tracking: 0.02,
  },
  { piece: PIECE.towel, words: '06:02', at: [0, -0.56], em: 0.25, color: '#ffffff' },
  {
    piece: PIECE.pillowcase,
    words: '4h 12m',
    at: [0, -0.27],
    em: 0.215,
    color: '#4b3f9e',
    tracking: -0.01,
  },
  {
    piece: PIECE.pillowcase,
    words: 'NEW LOW',
    at: [0, -0.45],
    em: 0.09,
    color: '#4b3f9e',
    tracking: 0.18,
  },
  ...LABELS.map(({ piece, at: [u, v], size, words }): Print => {
    return {
      piece,
      words,
      at: [u - 0.05 * size, v],
      em: 0.04 * size,
      color: '#26262b',
      align: 'left',
    };
  }),
];

const Placement = d.struct({ width: d.f32, height: d.f32 });

const ink = (fragment: text.Fragment) => {
  'use gpu';
  const fill = std.saturate(fragment.distance + 0.5);
  return d.vec4f(fragment.color.xyz * fill, fill);
};
const edged = (fragment: text.Fragment) => {
  'use gpu';
  const fill = std.saturate(fragment.distance + 0.5);
  const gap = std.saturate(fragment.round + std.min(13, fragment.reach * 0.9));
  const rgb = std.mix(CREAM, fragment.color.xyz, fill);
  return d.vec4f(rgb * gap, gap);
};

/** Metres a digit of a jersey's number is drawn in, and where the number's middle is. */
export const DIGIT = { width: 0.46, height: 0.56, v: -0.63 };
/** Half the width of each digit and the gap after it, in metres. */
const HALVES = [0.2, 0.135, 0.185, 0.19, 0.2, 0.185, 0.195, 0.175, 0.19, 0.195];

/** The digits of a number of two, and how far each stands from the number's middle. */
export function digitsOf(
  calls: number,
): readonly [tens: number, ones: number, tensAt: number, onesAt: number] {
  const [tens, ones] = [Math.floor(calls / 10) % 10, calls % 10];
  return [tens, ones, -HALVES[ones]!, HALVES[tens]!];
}

/** Puts each digit on a layer of its own. */
const onDigit = (position: d.v3f, offset: d.v2f) => {
  'use gpu';
  const at = (position.xy + offset) / d.vec2f(DIGIT.width * 0.5, DIGIT.height * 0.5);
  const shown = std.abs(position.z - d.f32(passes.layer.$)) < 0.5;
  return d.vec4f(at, 0.5, 1) * std.select(d.f32(0), d.f32(1), shown);
};

export function createPrints(root: TgpuRoot, font: Font) {
  const page = targets.create(root, SIZE, {
    dye: { format: 'rgba8unorm-srgb', layers: PIECES.length, mips: 8, sampled: true },
  });
  const numbers = targets.create(
    root,
    { width: 232, height: 280 },
    {
      digits: { format: 'rgba8unorm-srgb', layers: 10, mips: 6, sampled: true },
    },
  );
  const sizes = root.createReadonly(
    d.arrayOf(Placement, PIECES.length),
    PIECES.map(({ width, height }) => ({ width, height })),
  );
  const charts: readonly Chart[] = [SHEET, SOCK, SCARF];
  const stitches = root.createReadonly(
    d.arrayOf(
      d.u32,
      charts.reduce((sum, { cells }) => sum + cells.length, 0),
    ),
    charts.flatMap(({ cells }) => [...cells]),
  );
  const firsts = [0, SHEET.cells.length, SHEET.cells.length + SOCK.cells.length] as const;

  /** The colour number of the stitch at a cell of a chart, 0 off it. */
  const stitchAt = (cell: d.v2f, first: number, columns: number, rows: number) => {
    'use gpu';
    const x = d.i32(cell.x);
    const y = d.i32(cell.y);
    if (x < 0 || y < 0 || x >= columns || y >= rows) {
      return d.u32(0);
    }
    return stitches.$[first + y * columns + x];
  };

  const sheetDye = (uv: d.v2f) => {
    'use gpu';
    const cell = d.vec2f(
      (uv.x - SHEET_AT.u) / SHEET_AT.stitch + SHEET.columns / 2,
      (SHEET_AT.v - uv.y) / SHEET_AT.stitch,
    );
    const mark = stitchAt(std.floor(cell), firsts[0], SHEET.columns, SHEET.rows);
    const q = std.fract(cell) - 0.5;
    const cross = std.min(std.abs(q.x - q.y), std.abs(q.x + q.y)) * Math.SQRT1_2;
    const thread =
      std.saturate((0.2 - cross) * 9) * std.step(std.max(std.abs(q.x), std.abs(q.y)), 0.47);
    const over = 0.72 + 0.28 * std.step(std.abs(q.x - q.y), std.abs(q.x + q.y));
    let dye = WHITE * (0.97 + grain(uv * 9) * 0.05);
    let thick = d.f32(0);
    if (mark > 0) {
      const silk = std.select(LEAF, STITCH, mark === 1);
      dye = std.mix(dye, silk * over, thread * 0.94 + 0.05);
      thick = thread;
    }
    // Pulled-thread hem
    const hem = std.abs(std.max(std.abs(uv.x) - 0.96, std.abs(uv.y + 0.67) - 0.67) + 0.045);
    dye = std.mix(dye, LEAF, cover(hem - 0.004) * 0.7);
    return d.vec4f(dye, thick);
  };

  const sockDye = (uv: d.v2f) => {
    'use gpu';
    const cell = d.vec2f(
      (uv.x - SOCK_AT.u) / SOCK_AT.stitch + SOCK.columns / 2,
      (SOCK_AT.v - uv.y) / SOCK_AT.stitch,
    );
    const mark = stitchAt(std.floor(cell), firsts[1], SOCK.columns, SOCK.rows);
    const purl = knit(cell);
    let yarn = d.vec3f(PINK);
    // Cuff, heel and toes in the other colour
    const heel = std.length(uv - d.vec2f(-0.27, -0.86)) - 0.15;
    const toes = 0.2 - uv.x;
    const contrast = std.min(std.min(heel, toes), -uv.y - 0.1);
    yarn = std.select(yarn, LIME, contrast < 0);
    yarn = std.select(yarn, ROSE, mark > 0);
    const rib = std.select(d.f32(1), 0.72 + 0.28 * std.sin(cell.x * Math.PI), uv.y > -0.1);
    return d.vec4f(yarn * purl.x * rib, purl.y * 0.7);
  };

  const scarfDye = (uv: d.v2f) => {
    'use gpu';
    const cell = d.vec2f(
      (uv.x - SCARF_AT.u) / SCARF_AT.stitch + SCARF.columns / 2,
      (SCARF_AT.v - uv.y) / SCARF_AT.stitch,
    );
    const mark = stitchAt(std.floor(cell), firsts[2], SCARF.columns, SCARF.rows);
    const purl = knit(cell);
    let yarn = d.vec3f(GREEN);
    yarn = std.select(yarn, CREAM, mark === 1);
    yarn = std.select(yarn, CORAL, mark === 2);
    const fringe = std.step(1.17, std.abs(uv.x));
    yarn = std.mix(yarn, CREAM, fringe);
    return d.vec4f(yarn * std.mix(purl.x, 0.9, fringe), purl.y * 0.8);
  };

  const labels = root.createReadonly(
    d.arrayOf(d.vec4f, LABELS.length * 2),
    LABELS.flatMap(({ piece, at, size, hue }) => [
      d.vec4f(at[0], at[1], piece, size),
      d.vec4f(hexToLinearRgb(hue), 0),
    ]),
  );

  const cloths = passes.drawing({
    ...passes.fullScreen,
    pixelOf: (corner) => {
      'use gpu';
      const piece = passes.layer.$;
      const size = sizes.$[piece];
      const uv = d.vec2f((corner.uv.x - 0.5) * size.width, -corner.uv.y * size.height);
      let dye = d.vec4f();
      if (piece <= PIECE.nextJersey) {
        dye = jerseyDye(uv.x, uv.y);
      } else if (piece === PIECE.sheet) {
        dye = sheetDye(uv);
      } else if (piece === PIECE.boxers) {
        dye = boxersDye(uv);
      } else if (piece === PIECE.sock) {
        dye = sockDye(uv);
      } else if (piece === PIECE.scarf) {
        dye = scarfDye(uv);
      } else if (piece === PIECE.towel) {
        dye = towelDye(uv);
      } else if (piece === PIECE.pillowcase) {
        dye = pillowDye(uv);
      } else {
        dye = linenDye(uv, piece);
      }
      for (let i = d.u32(0); i < LABELS.length; i++) {
        const label = d.vec4f(labels.$[i * 2]);
        if (label.z === d.f32(piece)) {
          const p = (uv - label.xy) / label.w;
          const tag = cover(box(p - d.vec2f(0.055, 0), d.vec2f(0.166, 0.036), 0.012));
          dye = std.mix(dye, d.vec4f(WHITE, 0.6), tag);
          const icon = cover(box(p + d.vec2f(0.078, 0), d.vec2f(0.017), 0.006));
          dye = std.mix(dye, d.vec4f(labels.$[i * 2 + 1].xyz, 0.7), icon);
        }
      }
      return dye;
    },
  });

  /** Puts a glyph on the page of its piece, and off every other. */
  const onPiece = (position: d.v3f, offset: d.v2f) => {
    'use gpu';
    const piece = passes.layer.$;
    const size = sizes.$[piece];
    const at = position.xy + offset;
    const shown = std.select(d.f32(0), d.f32(1), std.abs(position.z - d.f32(piece)) < 0.5);
    return d.vec4f((at.x / size.width) * 2, 1 + (at.y / size.height) * 2, 0.5, 1) * shown;
  };

  const lettered = (prints: readonly Print[], place: typeof onDigit, shade: typeof ink) => {
    const set = text.create(root, font, { capacity: prints.length, length: LONGEST, place, shade });
    const labelled: Record<number, { position: d.v3f; color: d.v4f }> = {};
    for (const [i, print] of prints.entries()) {
      labelled[i] = {
        position: d.vec3f(...print.at, print.piece),
        color: d.vec4f(hexToLinearRgb(print.color), 1),
      };
      set.write(i, print.words, print);
    }
    set.labels.patch(labelled);
    return set.drawing;
  };

  const paint = passes.create(root, { color: page.dye });
  paint.add(
    cloths,
    lettered([...PRINTS, ...jersey(PIECE.jersey), ...jersey(PIECE.nextJersey)], onPiece, ink),
  );
  const count = passes.create(root, { color: numbers.digits });
  count.add(
    lettered(
      Array.from({ length: 10 }, (_, digit): Print => {
        return { piece: digit, words: String(digit), at: [0, 0], em: 0.64, color: '#d3261d' };
      }),
      onDigit,
      edged,
    ),
  );

  return {
    dye: page.dye,
    /** A jersey's digits, a layer each, in premultiplied colour. */
    digits: numbers.digits,
    /** Dyes every piece, once, while the scene is made. */
    record(encoder: TgpuCommandEncoder) {
      paint.record(encoder);
      count.record(encoder);
    },
    /** Shrinks the dyed pages into their mips, after the submit. */
    shrink() {
      page.dye.output.generateMipmaps();
      numbers.digits.output.generateMipmaps();
    },
  };
}

export type Prints = ReturnType<typeof createPrints>;

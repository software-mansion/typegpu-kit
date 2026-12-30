// What is printed, stitched and knitted on the washing, one layer of a texture for each piece

import { passes, targets, text, type Font } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { hexToLinearRgb } from './colours.ts';
import { d, std, type TgpuRoot } from 'typegpu';
import { PIECES } from './pieces.ts';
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
  /** An outline, on the number of a jersey. */
  readonly edge?: boolean;
}

const NAVY = '#17306b';
const jersey = (piece: number, calls: string): readonly Print[] => [
  { piece, words: 'MAMMA', at: [0, -0.25], em: 0.158, color: NAVY, tracking: 0.05 },
  { piece, words: calls, at: [0, -0.63], em: 0.64, color: '#d3261d', edge: true, tracking: -0.02 },
  { piece, words: 'MISSED CALLS', at: [0, -0.985], em: 0.082, color: NAVY, tracking: 0.08 },
];

/** Little sewn labels, as the head of a notification: the app, and when it came. */
const LABELS = [
  { piece: 2, at: [-0.76, -1.255], app: 'NONNA', when: '2 min', hue: '#d64a3a' },
  { piece: 6, at: [-0.27, -1.2], app: 'LIDO', when: '06:02', hue: '#f2784b' },
  { piece: 7, at: [-0.33, -0.63], app: 'SNOOZY', when: '07:10', hue: '#6a5acd' },
  { piece: 3, at: [0.2, -0.56], app: 'DIARY', when: 'now', hue: '#2f7de1' },
] as const;

const PRINTS: readonly Print[] = [
  { piece: 3, words: 'DAILY BRIEF', at: [0, -0.2], em: 0.098, color: '#c22a2f', tracking: 0.01 },
  { piece: 3, words: 'IN 5 MIN', at: [0, -0.305], em: 0.08, color: '#c22a2f', tracking: 0.03 },
  { piece: 6, words: 'RESERVED', at: [0, -0.52], em: 0.142, color: '#ffffff', tracking: 0.02 },
  { piece: 6, words: '06:02', at: [0, -0.72], em: 0.25, color: '#ffffff' },
  { piece: 7, words: '4h 12m', at: [0, -0.27], em: 0.215, color: '#4b3f9e', tracking: -0.01 },
  { piece: 7, words: 'NEW LOW', at: [0, -0.45], em: 0.09, color: '#4b3f9e', tracking: 0.18 },
  ...LABELS.flatMap(({ piece, at: [u, v], app, when }): Print[] => [
    { piece, words: app, at: [u - 0.05, v], em: 0.036, color: '#26262b', align: 'left' },
    { piece, words: when, at: [u + 0.135, v], em: 0.032, color: '#85858f', align: 'right' },
  ]),
];

const Placement = d.struct({ width: d.f32, height: d.f32 });

export function createPrints(root: TgpuRoot, font: Font) {
  const page = targets.create(root, SIZE, {
    dye: { format: 'rgba8unorm-srgb', layers: PIECES.length, mips: 8, sampled: true },
  });
  const sizes = root.createReadonly(
    d.arrayOf(Placement, PIECES.length),
    PIECES.map(({ width, height }) => ({ width, height })),
  );
  const charts: readonly Chart[] = [SHEET, SOCK, SCARF];
  const stitches = root.createReadonly(
    d.arrayOf(d.u32, charts.reduce((sum, { cells }) => sum + cells.length, 0)),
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

  const grain = (p: d.v2f) => {
    'use gpu';
    return perlin2d.sample(p) * 0.5 + perlin2d.sample(p * 2.3 + 7) * 0.3;
  };

  const box = (p: d.v2f, half: d.v2f, round: number) => {
    'use gpu';
    const q = std.abs(p) - half + round;
    return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - round;
  };

  const cover = (distance: number) => {
    'use gpu';
    return std.saturate(0.5 - distance / 0.0022);
  };

  /** A knitted stitch, a V: its shade in x and its height in y. */
  const knit = (q: d.v2f) => {
    'use gpu';
    const x = std.abs(q.x - 0.5);
    const y = std.fract(q.y + x * 1.1);
    const leg = std.abs(x - 0.25) / 0.25;
    const round = std.saturate(1 - leg * leg);
    const lap = std.sin(y * Math.PI);
    return d.vec2f(0.62 + 0.38 * round * (0.55 + 0.45 * lap), round * (0.6 + 0.4 * lap));
  };

  const heart = (p: d.v2f) => {
    'use gpu';
    const q = d.vec2f(std.abs(p.x), p.y + 0.15);
    const body = std.length(q - d.vec2f(0.28, 0.42)) - 0.36;
    const tip = std.max(q.x * 0.72 + (-q.y - 0.42) * 0.69 + 0.04, q.y - 0.42);
    return std.min(body, tip);
  };

  const color = (hex: string) => hexToLinearRgb(hex);
  const YELLOW = color('#ffc22e');
  const CREAM = color('#fdf3df');
  const BLUE = color(NAVY);
  const RED = color('#d3261d');
  const WHITE = color('#fbf7ee');
  const STITCH = color('#cf2436');
  const LEAF = color('#2c62b8');
  const SKY = color('#a9d3f0');
  const PINK = color('#f0386b');
  const ROSE = color('#ffd9cf');
  const GREEN = color('#0f6b5c');
  const LIME = color('#ffd45e');
  const SEA = color('#1f7fc4');
  const CORAL = color('#ff6a4d');
  const LILAC = color('#d6cdf7');
  const PLUM = color('#8f7fe0');

  const jerseyDye = (u: number, v: number) => {
    'use gpu';
    let dye = d.vec3f(YELLOW);
    const x = std.abs(u);
    const along = (x - 0.46) * 0.814 - (v + 0.26) * 0.581;
    const cuffs = cover(std.abs(along - 0.135) - 0.018);
    dye = std.mix(dye, BLUE, cuffs * std.step(0.34, x));
    dye = std.mix(dye, RED, cover(std.abs(along - 0.09) - 0.011) * std.step(0.34, x));
    dye = std.mix(dye, BLUE, cover(std.abs(v + 1.07) - 0.014));
    const collar = std.sqrt(u * u + v * v * 0.75) - 0.158;
    dye = std.mix(dye, BLUE, cover(collar));
    return d.vec4f(dye, 0.2);
  };

  const sheetDye = (uv: d.v2f) => {
    'use gpu';
    const cell = d.vec2f(
      (uv.x - SHEET_AT.u) / SHEET_AT.stitch + SHEET.columns / 2,
      (SHEET_AT.v - uv.y) / SHEET_AT.stitch,
    );
    const mark = stitchAt(std.floor(cell), firsts[0], SHEET.columns, SHEET.rows);
    const q = std.fract(cell) - 0.5;
    const cross = std.min(std.abs(q.x - q.y), std.abs(q.x + q.y)) * 0.707;
    const thread = std.saturate((0.2 - cross) * 9) * std.step(std.max(std.abs(q.x), std.abs(q.y)), 0.47);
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

  const boxersDye = (uv: d.v2f) => {
    'use gpu';
    const grid = uv / 0.105 + d.vec2f(0.5, 0.2);
    const row = std.floor(grid.y);
    const cell = d.vec2f(std.fract(grid.x + std.fract(row * 0.5)) - 0.5, std.fract(grid.y) - 0.5);
    let dye = d.vec3f(SKY);
    const clear = std.smoothstep(0.02, 0.05, box(uv + d.vec2f(0, 0.245), d.vec2f(0.29, 0.09), 0.03));
    dye = std.mix(dye, RED, std.saturate(0.5 - heart(cell * 2.7) * 14) * clear);
    dye = std.mix(dye, WHITE, cover(box(uv + d.vec2f(0, 0.245), d.vec2f(0.31, 0.1), 0.03)));
    const band = cover(-uv.y - 0.075);
    const ribs = 0.86 + 0.14 * std.sin(uv.x * 420);
    dye = std.mix(dye, RED * ribs, band);
    return d.vec4f(dye, band * 0.6);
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

  const towelDye = (uv: d.v2f) => {
    'use gpu';
    const loops = 0.88 + grain(uv * 130) * 0.2;
    const v = -uv.y;
    let dye = std.select(WHITE, SEA, std.fract(uv.x / 0.172 + 0.25) < 0.5);
    const block = box(uv + d.vec2f(0, 0.63), d.vec2f(0.4, 0.23), 0.02);
    dye = std.mix(dye, CORAL, cover(block));
    const bands = std.min(std.abs(v - 0.12), std.abs(v - 1.18)) - 0.02;
    dye = std.mix(dye, CORAL, cover(bands));
    return d.vec4f(dye * loops, 0.45 + grain(uv * 130) * 0.4);
  };

  const pillowDye = (uv: d.v2f) => {
    'use gpu';
    let dye = std.mix(LILAC, PLUM, 0.12 + 0.1 * std.sin(uv.y * 160));
    const edge = -std.max(std.abs(uv.x) - 0.52, std.abs(uv.y + 0.36) - 0.36);
    dye = std.mix(dye, PLUM, cover(std.abs(edge - 0.05) - 0.006));
    // Stars, scattered on a grid
    const grid = uv / 0.13;
    const cell = std.floor(grid);
    const pick = perlin2d.sample(cell * 0.77 + 0.31);
    const q = std.abs(std.fract(grid) - 0.5);
    const star = std.sqrt(q.x) + std.sqrt(q.y) - 0.42;
    const clear = std.step(0.05, box(uv + d.vec2f(0, 0.34), d.vec2f(0.4, 0.17), 0.02));
    dye = std.mix(dye, WHITE, std.saturate(0.5 - star * 14) * std.step(0.05, pick) * clear);
    return d.vec4f(dye, 0.1);
  };

  const linenDye = (uv: d.v2f, piece: number) => {
    'use gpu';
    const stripe = std.step(0.5, std.fract(uv.x / 0.24));
    const check = std.step(0.5, std.fract(uv.x / 0.2)) + std.step(0.5, std.fract(uv.y / 0.2));
    if (piece === 8) {
      return d.vec4f(std.mix(WHITE, RED, check * 0.42), 0.1);
    }
    if (piece === 9) {
      return d.vec4f(YELLOW * 1, 0.1);
    }
    if (piece === 10) {
      return d.vec4f(std.mix(WHITE, SEA, stripe), 0.1);
    }
    return d.vec4f(ROSE * 1, 0.1);
  };

  const labels = root.createReadonly(
    d.arrayOf(d.vec4f, LABELS.length * 2),
    LABELS.flatMap(({ piece, at, hue }) => [
      d.vec4f(at[0], at[1], piece, 0),
      d.vec4f(color(hue), 0),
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
      if (piece < 2) {
        dye = jerseyDye(uv.x, uv.y);
      } else if (piece === 2) {
        dye = sheetDye(uv);
      } else if (piece === 3) {
        dye = boxersDye(uv);
      } else if (piece === 4) {
        dye = sockDye(uv);
      } else if (piece === 5) {
        dye = scarfDye(uv);
      } else if (piece === 6) {
        dye = towelDye(uv);
      } else if (piece === 7) {
        dye = pillowDye(uv);
      } else {
        dye = linenDye(uv, piece);
      }
      for (let i = d.u32(0); i < LABELS.length; i++) {
        const label = d.vec4f(labels.$[i * 2]);
        if (label.z === d.f32(piece)) {
          const p = uv - label.xy;
          const tag = cover(box(p - d.vec2f(0.024, 0), d.vec2f(0.135, 0.034), 0.012));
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

  const shown = [...PRINTS, ...jersey(0, '14'), ...jersey(1, '15')];
  const plain = shown.filter(({ edge }) => !edge);
  const numbers = shown.filter(({ edge }) => edge);
  const lettered = (prints: readonly Print[], shade: typeof ink) => {
    const set = text.create(root, font, {
      capacity: prints.length,
      length: LONGEST,
      place: onPiece,
      shade,
    });
    const labelled: Record<number, { position: d.v3f; color: d.v4f }> = {};
    for (const [i, print] of prints.entries()) {
      labelled[i] = {
        position: d.vec3f(...print.at, print.piece),
        color: d.vec4f(color(print.color), 1),
      };
      set.write(i, print.words, print);
    }
    set.labels.patch(labelled);
    return set;
  };
  const inks = lettered(plain, ink);
  const figures = lettered(numbers, edged);

  const paint = passes.create(root, { color: page.dye });
  paint.add(cloths, inks.drawing, figures.drawing);

  return {
    dye: page.dye,
    /** Prints another number of calls on the first or the second jersey. */
    count(which: number, calls: number) {
      const print = numbers[which]!;
      figures.write(which, calls > 99 ? '99' : String(calls), print);
    },
    /** Dyes every piece. */
    record() {
      const encoder = root.createCommandEncoder();
      paint.record(encoder);
      encoder.submit();
      page.dye.output.generateMipmaps();
    },
  };
}

export type Prints = ReturnType<typeof createPrints>;

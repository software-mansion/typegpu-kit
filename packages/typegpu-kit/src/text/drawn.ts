import type { Baked, GlyphData } from './data.ts';

/** This type holds a character a `Drawer` drew, in the pixels it drew. */
export interface DrawnGlyph {
  /** Gives the pen advance in pixels. */
  readonly advance: number;
  /** Gives the size of `coverage` in pixels, 0 for a character without ink. */
  readonly width: number;
  readonly height: number;
  /** Gives the pixels from the pen to the left of `coverage`, negative to its left. */
  readonly left: number;
  /** Gives the pixels from the baseline up to the top of `coverage`. */
  readonly top: number;
  /** Holds how much of each pixel the character covers, 0 to 255, in rows from the top. */
  readonly coverage: ArrayLike<number>;
}

/** This type draws a font's characters for `bake`, such as `canvas` gives in a browser. */
export interface Drawer {
  /** Gives the pixels per em it draws at. */
  readonly emSize: number;
  /**
   * Gives the pixels it draws for each texel of the atlas, odd so that texels fall on them. More
   * place edges more exactly. Default 1.
   */
  readonly detail?: number;
  /** Gives the top of a line, its bottom and the top of flat capitals above the baseline, in pixels. */
  readonly ascender: number;
  readonly descender: number;
  readonly capHeight: number;
  /** Draws one character. */
  draw(character: string): DrawnGlyph;
  /** Returns the pixels to add between two characters. Default none. */
  kerning?(first: string, second: string): number;
}

/** Pixels `canvas` draws for each texel of the atlas, so a browser's hinting moves edges less. */
const DETAIL = 3;

/**
 * Draws characters with a browser's 2D canvas, on a page or a worker: any font the page has
 * loaded or the system has, in any script the canvas draws.
 *
 * @param font a canvas `font` with its size in pixels, which become texels of the atlas, such as
 * `'600 48px Georgia'`. A larger size keeps corners sharper on large text. Await
 * `document.fonts.load(font)` first for a web font, or the canvas draws with another
 * @returns what `bake` reads
 */
export function canvas(font: string): Drawer {
  const page = new OffscreenCanvas(1, 1);
  const context = page.getContext('2d', { willReadFrequently: true })!;
  const enlarged = font.replace(/([\d.]+)px/, (_, size) => `${size * DETAIL}px`);
  context.font = enlarged;
  const { fontBoundingBoxAscent, fontBoundingBoxDescent, actualBoundingBoxAscent } =
    context.measureText('H');
  // Sizing the page to draw a character resets this one's font
  const ruler = new OffscreenCanvas(1, 1).getContext('2d')!;
  ruler.font = enlarged;
  const advance = (value: string) => ruler.measureText(value).width;

  return {
    emSize: Number.parseFloat(/([\d.]+)px/.exec(enlarged)![1]),
    detail: DETAIL,
    ascender: fontBoundingBoxAscent,
    descender: -fontBoundingBoxDescent,
    capHeight: actualBoundingBoxAscent,
    draw(character) {
      const box = ruler.measureText(character);
      const left = Math.floor(-box.actualBoundingBoxLeft);
      const top = Math.ceil(box.actualBoundingBoxAscent);
      const width = Math.max(Math.ceil(box.actualBoundingBoxRight) - left, 0);
      const height = Math.max(top + Math.ceil(box.actualBoundingBoxDescent), 0);
      const drawn = { advance: box.width, left, top, width, height };
      if (width * height === 0) return { ...drawn, coverage: [] };
      page.width = width;
      page.height = height;
      context.font = enlarged;
      context.fillText(character, -left, top);
      const { data } = context.getImageData(0, 0, width, height);
      const coverage = Uint8Array.from({ length: width * height }, (_, i) => data[i * 4 + 3]);
      return { ...drawn, coverage };
    },
    kerning: (first, second) => advance(first + second) - advance(first) - advance(second),
  };
}

/** Kerning is measured between characters below this: Latin, Greek and Cyrillic. */
const KERNED = 0x530;

export interface BakeOptions {
  /** Sets the distance range in texels, which limits how far outlines and glows reach. Default 8. */
  readonly pixelRange?: number;
}

type Point = readonly [x: number, y: number];

/**
 * Returns the distance from each texel of a cell to the character's edge, in texels, positive
 * inside and `reach` at most. The edge is where coverage crosses a half between pixel centres: a
 * straight piece or two in each square of four, which writes the texels it is nearest to.
 */
function distances(
  glyph: DrawnGlyph,
  cell: { width: number; height: number; pad: number; reach: number; detail: number },
) {
  const { width, height, pad, reach, detail } = cell;
  const covered = (x: number, y: number) =>
    x < 0 || y < 0 || x >= glyph.width || y >= glyph.height
      ? -0.5
      : glyph.coverage[y * glyph.width + x] / 255 - 0.5;
  const texelOf = (pixel: number) => (pixel + 0.5) / detail + pad - 0.5;
  const squared = new Float64Array(width * height).fill(reach * reach);

  const piece = ([ax, ay]: Point, [bx, by]: Point) => {
    const [dx, dy] = [bx - ax, by - ay];
    const length = Math.max(dx * dx + dy * dy, 1e-12);
    const [right, bottom] = [Math.max(ax, bx) + reach, Math.max(ay, by) + reach];
    for (let y = Math.ceil(Math.min(ay, by) - reach); y <= bottom; y++) {
      for (let x = Math.ceil(Math.min(ax, bx) - reach); x <= right; x++) {
        const t = Math.min(Math.max(((x - ax) * dx + (y - ay) * dy) / length, 0), 1);
        const away = (x - ax - dx * t) ** 2 + (y - ay - dy * t) ** 2;
        const at = y * width + x;
        if (away < squared[at]) squared[at] = away;
      }
    }
  };

  for (let y = -1; y < glyph.height; y++) {
    for (let x = -1; x < glyph.width; x++) {
      const values = [
        covered(x, y),
        covered(x + 1, y),
        covered(x + 1, y + 1),
        covered(x, y + 1),
      ] as const;
      const inside = values.filter((value) => value > 0).length;
      if (inside === 0 || inside === 4) continue;
      const corners = [
        [x, y],
        [x + 1, y],
        [x + 1, y + 1],
        [x, y + 1],
      ] as const;
      const crossings: Point[] = [];
      for (let i = 0; i < 4; i++) {
        const [from, to] = [values[i], values[(i + 1) % 4]];
        if (from > 0 === to > 0) continue;
        const [[fx, fy], [tx, ty]] = [corners[i], corners[(i + 1) % 4]];
        const t = from / (from - to);
        crossings.push([texelOf(fx + (tx - fx) * t), texelOf(fy + (ty - fy) * t)]);
      }
      for (let i = 0; i < crossings.length; i += 2) piece(crossings[i], crossings[i + 1]);
    }
  }

  const middle = detail >> 1;
  return squared.map((away, i) => {
    const x = ((i % width) - pad) * detail + middle;
    const y = (Math.floor(i / width) - pad) * detail + middle;
    return Math.sqrt(away) * Math.sign(covered(x, y) || 1);
  });
}

/**
 * Bakes a font while the program runs, from characters `canvas` or your own `Drawer` draws. All
 * four channels of the atlas hold one rounded distance, so corners are softer on large text than
 * in a font from `typegpu-kit-bake-font`.
 *
 * @param drawer what draws the characters
 * @param characters the characters text can show. Others are blank
 * @returns the font's data and atlas, as `text.font` takes them
 */
export function bake(drawer: Drawer, characters: string, options: BakeOptions = {}): Baked {
  const { pixelRange = 8 } = options;
  const { detail = 1 } = drawer;
  const kept = [...new Set(characters)].filter((character) => character !== '\n');
  // A texel past the range on each side keeps filtering inside the cell
  const pad = Math.ceil(pixelRange / 2) + 1;
  const cells = kept.map((character) => {
    const glyph = drawer.draw(character);
    const inked = glyph.coverage.length > 0;
    return {
      character,
      glyph,
      width: inked ? Math.ceil(glyph.width / detail) + pad * 2 : 0,
      height: inked ? Math.ceil(glyph.height / detail) + pad * 2 : 0,
      x: 0,
      y: 0,
    };
  });

  // Fill rows with cells of falling height, in a page about as wide as it is high
  const area = cells.reduce((sum, { width, height }) => sum + width * height, 1);
  const widest = Math.max(...cells.map(({ width }) => width));
  const width = 2 ** Math.ceil(Math.log2(Math.max(Math.sqrt(area), widest)));
  const tallest = [...cells];
  tallest.sort((a, b) => b.height - a.height);
  let [x, y, row] = [0, 0, 0];
  for (const cell of tallest) {
    if (x + cell.width > width) [x, y, row] = [0, y + row, 0];
    [cell.x, cell.y] = [x, y];
    x += cell.width;
    row = Math.max(row, cell.height);
  }
  const height = Math.max(y + row, 1);

  const atlas = new Uint8Array(width * height * 4);
  const glyphs: Record<string, GlyphData> = {};
  for (const { character, glyph, ...cell } of cells) {
    const advance = glyph.advance / drawer.emSize;
    if (cell.width === 0) {
      glyphs[character] = { advance };
      continue;
    }

    const drawn = distances(glyph, { ...cell, pad, reach: pixelRange / 2, detail });
    drawn.forEach((distance, i) => {
      const at = ((cell.y + Math.floor(i / cell.width)) * width + cell.x + (i % cell.width)) * 4;
      atlas.fill(Math.round((0.5 + distance / pixelRange) * 255), at, at + 4);
    });

    const left = glyph.left / detail - pad;
    const top = glyph.top / detail + pad;
    const edges = [left, top - cell.height, left + cell.width, top];
    glyphs[character] = {
      advance,
      plane: edges.map((edge) => (edge * detail) / drawer.emSize) as [
        number,
        number,
        number,
        number,
      ],
      atlas: [cell.x, cell.y, cell.x + cell.width, cell.y + cell.height],
    };
  }

  const kerning: Record<string, number> = {};
  const paired = drawer.kerning
    ? kept.filter((character) => character.codePointAt(0)! < KERNED)
    : [];
  for (const first of paired) {
    for (const second of paired) {
      const kern = drawer.kerning!(first, second) / drawer.emSize;
      if (Math.abs(kern) > 1e-3) kerning[first + second] = kern;
    }
  }

  return {
    data: {
      version: 1,
      source: { file: '', glyph: '', emSize: drawer.emSize / detail, pixelRange },
      unitsPerEm: drawer.emSize,
      ascender: drawer.ascender / drawer.emSize,
      descender: drawer.descender / drawer.emSize,
      capHeight: drawer.capHeight / drawer.emSize,
      lineGap: 0,
      atlas: { width, height, distanceRange: pixelRange },
      missing: { advance: 0.5 },
      glyphs,
      kerning,
    },
    atlas,
  };
}

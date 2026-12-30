// The page: a word search that can be solved, its headline, the words to find and a column of
// small print, as letters with a home each

import { text } from '@typegpu/kit';
import { ALPHABET } from './letterforms.ts';

export const WORDS = ['WHALE', 'CAT', 'SPIDER', 'UMBRELLA', 'VOLCANO'] as const;
export type Word = (typeof WORDS)[number];

/** Most letters a page has, headline and all. */
export const LETTERS = 2240;

/** What a letter is: part of a headline that stays, or free to leave the page. */
export const FIXED = 0;
export const LOOSE = 1;

export interface Letter {
  /** The middle of the letter on the page, and how high its capitals are. */
  x: number;
  y: number;
  readonly em: number;
  /** Its place in the font. */
  readonly glyph: number;
  readonly kind: typeof FIXED | typeof LOOSE;
  /** The word of the puzzle it belongs to, or -1. */
  word: number;
  /** Its place in that word, from 1. */
  turn: number;
}

export interface Rule {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** Where a word lies in the grid, from its first letter to its last. */
export interface Placed {
  readonly column: number;
  readonly row: number;
  readonly dx: number;
  readonly dy: number;
  readonly length: number;
}

export interface Page {
  readonly upright: boolean;
  /** Half the width and height of what the view shows. */
  readonly half: readonly [number, number];
  readonly letters: readonly Letter[];
  readonly rules: readonly Rule[];
  readonly grid: {
    readonly columns: number;
    readonly rows: number;
    readonly pitch: number;
    readonly left: number;
    readonly top: number;
  };
  readonly words: readonly Placed[];
  /** The middle, half width and capital height of each word of the list. */
  readonly list: readonly { x: number; y: number; half: number; em: number }[];
  /** The word a stroke runs along, whichever way it was drawn, or -1. */
  found(from: readonly [number, number], to: readonly [number, number]): number;
  /** The word whose letters all lie inside a loop, with little else, or -1. */
  inside(loop: readonly (readonly [number, number])[]): number;
  cellAt(x: number, y: number): [column: number, row: number];
  middleOf(column: number, row: number): [x: number, y: number];
}

const PRINT =
  "LAST TUESDAY'S ANSWERS HAVE STILL NOT BEEN RECAPTURED. READERS WHO CIRCLED OTTER ARE ASKED TO KEEP THEIR BATHROOM DOORS SHUT. THE EDITOR REMINDS SOLVERS THAT EVERY LETTER IS ON LOAN FROM THIS PAGE AND MUST GO BACK WHERE IT CAME FROM. INK STAINS, PAW PRINTS AND MILD FLOODING ARE NORMAL. DO NOT FEED THE CAT. DO NOT TAP THE PAPER. IF THE WHALE LOOKS AT YOU, LOOK BUSY. PUZZLES ARE SET BY HAND, IN A HURRY, BY SOMEONE WHO HAS NOT BEEN SEEN SINCE. ANSWERS WILL COME OUT ON THEIR OWN. NO REFUNDS. KEEP THIS PAGE FLAT AND AWAY FROM CHILDREN, PONDS AND OPEN WINDOWS. THE WEATHER TODAY IS MOSTLY VOWELS, WITH A CHANCE OF UMBRELLA TOWARD EVENING. LOST, ONE RED PEN. IT ANSWERS TO NOBODY. IF FOUND, STAND WELL BACK AND LET IT FINISH. CORRECTIONS: THE SPIDER IN MONDAY'S PUZZLE HAD EIGHT LEGS, NOT SEVEN. THE EIGHTH HAS BEEN RETURNED. THE VOLCANO IS NOT TO SCALE. PLEASE COUNT YOUR VOWELS BEFORE FOLDING. A READER WRITES THAT THE CAT HAS LEARNED TO SPELL. WE HAVE STOPPED LEAVING IT NOTES. TOMORROW: OCTOPUS. BRING A TOWEL.";

/** Where the words go, as shares of the room they have, and the way each reads. */
const PLACES = [
  {
    WHALE: [0.36, 0.64, 1, 0],
    CAT: [0.86, 0.2, -1, 1],
    SPIDER: [0.14, 0.16, 0, 1],
    UMBRELLA: [0.2, 0.02, 1, 1],
    VOLCANO: [0.82, 0.93, -1, 0],
  },
  {
    WHALE: [0.5, 0.42, 1, 0],
    CAT: [0.12, 0.82, 1, -1],
    SPIDER: [0.9, 0.5, 0, 1],
    UMBRELLA: [0.06, 0.1, 1, 1],
    VOLCANO: [0.3, 0.93, 1, 0],
  },
] as const satisfies readonly Record<Word, readonly [number, number, number, number]>[];

/** A repeatable stream of numbers from 0 to 1, so a page is the same each time. */
const stream = (seed: number) => {
  let state = seed;
  return () => {
    state = (state * 48271) % 2147483647;
    return state / 2147483647;
  };
};

const shuffle = <T>(items: T[], random: () => number) => {
  for (let i = items.length - 1; i > 0; i--) {
    const k = Math.floor(random() * (i + 1));
    [items[i], items[k]] = [items[k]!, items[i]!];
  }
  return items;
};

const WAYS = [1, 0, 0, 1, 1, 1, 1, -1, -1, 0, 0, -1, -1, -1, -1, 1];

/** How many times a grid spells any of the words, in all eight directions. */
export function spelled(cells: readonly (string | undefined)[], columns: number) {
  const rows = cells.length / columns;
  let count = 0;
  for (const word of WORDS) {
    for (let at = 0; at < cells.length; at++) {
      if (cells[at] !== word[0]) continue;
      const [x, y] = [at % columns, Math.floor(at / columns)];
      for (let way = 0; way < WAYS.length; way += 2) {
        const [dx, dy] = [WAYS[way]!, WAYS[way + 1]!];
        let i = 1;
        while (i < word.length) {
          const [column, row] = [x + dx * i, y + dy * i];
          if (column < 0 || row < 0 || column >= columns || row >= rows) break;
          if (cells[row * columns + column] !== word[i]) break;
          i++;
        }
        if (i === word.length) count++;
      }
    }
  }
  return count;
}

/** Lays the page out for a view `aspect` times as wide as it is high. */
export function layPage(font: text.Metrics, aspect: number, edition = 0): Page {
  const upright = aspect < 1;
  const letters: Letter[] = [];
  const rules: Rule[] = [];
  const list: Page['list'][number][] = [];
  const setter = text.typesetter(1024);

  const set = (
    words: string,
    x: number,
    y: number,
    em: number,
    kind: Letter['kind'],
    options: Partial<text.TypesetOptions> = {},
  ) => {
    setter.set(font, words, { em, align: 'left', baseline: 'cap', ...options });
    for (let i = 0; i < setter.count && letters.length < LETTERS; i++) {
      const glyph = setter.glyphs[i]!;
      letters.push({
        x: x + setter.pens[i * 2]! + (font.advance(glyph) * em) / 2,
        y: y + setter.pens[i * 2 + 1]! + em / 2,
        em,
        glyph,
        kind,
        word: -1,
        turn: 0,
      });
    }
    return { width: setter.width, height: setter.height };
  };
  /** Sets a line as wide as the column. Returns how high its capitals are. */
  const fill = (words: string, x: number, y: number, width: number) => {
    const em = width / setter.set(font, words, { em: 1, tracking: -0.02 }).width;
    set(words, x, y, em, FIXED, { tracking: -0.02 });
    return em;
  };
  const rule = (x: number, y: number, width: number, height = 0.022) =>
    rules.push({ x: x + width / 2, y, width, height });

  const tall = 10 / aspect;
  const pitch = upright ? 0.36 : 0.32;
  const columns = upright ? 25 : 32;
  const rows = upright ? Math.min(Math.max(Math.floor((tall - 7.2) / pitch), 16), 40) : 31;
  const half: [number, number] = upright ? [5, tall / 2] : [8, 5.3];
  const left = upright ? (-columns * pitch) / 2 : -2.6;
  let top = (rows * pitch) / 2 + 0.02;

  if (upright) {
    const [x, width] = [-4.55, 9.1];
    let y = tall / 2 - 0.75;
    rule(x, y + 0.24, width, 0.05);
    y -= fill('WORD SEARCH', x, y, width) + 0.24;
    rule(x, y, width);
    y -= 0.24;
    const em = 0.34;
    WORDS.forEach((word, i) => {
      const across = [x, x + 3.1, x + 5.1, x, x + 5.1][i]!;
      const line = y - (i < 3 ? 0 : 0.62);
      const { width: wide } = set(word, across, line, em, FIXED, { tracking: 0.03 });
      list.push({ x: across + wide / 2, y: line - em / 2, half: wide / 2, em });
    });
    y -= 1.24;
    rule(x, y, width);
    top = y - 0.24;
    const print = top - rows * pitch - 0.2;
    rule(x, print, width);
    set(PRINT, x, print - 0.2, 0.135, LOOSE, { wrap: width, leading: 1.6 });
  } else {
    const [x, width] = [-7.66, 4.6];
    let y = 4.97;
    rule(x, y, width, 0.06);
    rule(x, y - 0.075, width);
    y -= 0.27;
    y -= fill('WORD', x, y, width) + 0.13;
    y -= fill('SEARCH', x, y, width) + 0.2;
    rule(x, y, width);
    y -= 0.2;
    const em = 0.36;
    WORDS.forEach((word, i) => {
      const line = y - i * 0.6;
      const { width: wide } = set(word, x + 0.02, line, em, FIXED, { tracking: 0.04 });
      list.push({ x: x + wide / 2, y: line - em / 2, half: wide / 2, em });
    });
    y -= WORDS.length * 0.6;
    rule(x, y, width);
    set(PRINT, x, y - 0.17, 0.106, LOOSE, { wrap: width, leading: 1.62 });
    rule(left - 0.17, 0, 0.018, 9.95);
  }

  // The puzzle: the words first, the same letters as ever in the other cells
  const cells = Array.from<string | undefined>({ length: columns * rows });
  const owner = new Int8Array(columns * rows).fill(-1);
  const turns = new Uint8Array(columns * rows);
  const places = PLACES[edition % PLACES.length]!;
  const words = WORDS.map((word, index): Placed => {
    const [u, v, dx, dy] = places[word];
    const reach = word.length - 1;
    const fit = (share: number, count: number, step: number) =>
      Math.min(
        Math.max(Math.round(share * (count - 1)), step < 0 ? reach : 0),
        count - 1 - (step > 0 ? reach : 0),
      );
    const [column, row] = [fit(u, columns, dx), fit(v, rows, dy)];
    for (let i = 0; i < word.length; i++) {
      const at = (row + dy * i) * columns + column + dx * i;
      if (cells[at] !== undefined && cells[at] !== word[i]) {
        throw new Error(`${word} crosses another word at ${column}, ${row}.`);
      }
      cells[at] = word[i];
      owner[at] = index;
      turns[at] = i + 1;
    }
    return { column, row, dx, dy, length: word.length };
  });
  const spare = columns * rows - WORDS.reduce((sum, word) => sum + word.length, 0);
  const filled = [...cells.keys()].filter((at) => cells[at] === undefined);
  const others = Array.from({ length: spare }, (_, i) => ALPHABET[i % ALPHABET.length]!);
  const chance = stream(977 + edition * 131);
  // Again if chance spells a word a second time
  for (let tries = 0; tries < 40; tries++) {
    shuffle(others, chance);
    filled.forEach((at, i) => (cells[at] = others[i]));
    if (spelled(cells, columns) === WORDS.length) break;
  }

  const middleOf = (column: number, row: number): [number, number] => [
    left + (column + 0.5) * pitch,
    top - (row + 0.5) * pitch,
  ];
  // Every edition lists its letters in one order, so each keeps its letter and only moves
  const order = [...cells.keys()];
  order.sort((a, b) => (cells[a]! < cells[b]! ? -1 : cells[a]! > cells[b]! ? 1 : a - b));
  for (const at of order) {
    const [x, y] = middleOf(at % columns, Math.floor(at / columns));
    letters.push({
      x,
      y,
      em: pitch * 0.63,
      glyph: font.glyphOf(cells[at]!.codePointAt(0)!),
      kind: LOOSE,
      word: owner[at]!,
      turn: turns[at]!,
    });
  }

  const cellAt = (x: number, y: number): [number, number] => [
    Math.floor((x - left) / pitch),
    Math.floor((top - y) / pitch),
  ];
  return {
    upright,
    half,
    letters,
    rules,
    grid: { columns, rows, pitch, left, top },
    words,
    list,
    cellAt,
    middleOf,
    found(from, to) {
      // Near enough is enough, for a finger
      const slack = pitch * (upright ? 1.25 : 1);
      const near = (a: readonly [number, number], b: readonly [number, number]) =>
        Math.hypot(a[0] - b[0], a[1] - b[1]) < slack;
      return words.findIndex(({ column, row, dx, dy, length }) => {
        const start = middleOf(column, row);
        const end = middleOf(column + dx * (length - 1), row + dy * (length - 1));
        return (near(from, start) && near(to, end)) || (near(from, end) && near(to, start));
      });
    },
    inside(loop) {
      const holds = (x: number, y: number) => {
        let odd = false;
        for (let i = 0, k = loop.length - 1; i < loop.length; k = i++) {
          const [[ax, ay], [bx, by]] = [loop[i]!, loop[k]!];
          if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) odd = !odd;
        }
        return odd;
      };
      let caught = 0;
      for (let row = 0; row < rows; row++) {
        for (let column = 0; column < columns; column++) {
          if (holds(...middleOf(column, row))) caught++;
        }
      }
      return words.findIndex(
        ({ column, row, dx, dy, length }) =>
          caught <= Math.max(length * 4, 18) &&
          Array.from({ length }, (_, i) => middleOf(column + dx * i, row + dy * i)).every(
            ([x, y]) => holds(x, y),
          ),
      );
    },
  };
}

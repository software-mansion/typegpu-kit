import type { Font } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { type Budget, LENGTHS, letters, nameOf, type Place, type Shown } from './budget.ts';
import { FIGURE, FLAT, Mark, type Marks, WORD } from './glyphs.ts';
import {
  FORMULA,
  GUTTER,
  LEFT,
  LETTERS,
  MENU,
  type PageSize,
  PITCH,
  ROW,
  TABS,
  TOP,
} from './layout.ts';

type Rgb = readonly [number, number, number];
const TEXT: Rgb = [0.15, 0.17, 0.2];
const SOFT: Rgb = [0.42, 0.45, 0.49];
const RED: Rgb = [0.8, 0.12, 0.12];
const GREEN: Rgb = [0.04, 0.4, 0.24];
const WHITE: Rgb = [1, 1, 1];
/** Points to an em of the sheet's text. */
const EM = 12.5;
/** Em taken off or added to the font's semibold letters. */
const [REGULAR, BOLD] = [-0.024, 0.006];
/** Every digit's advance in em, so that figures line up. */
const TABULAR = 0.62;
/** Points between a cell's text and its edge. */
const PAD = 5;
/** Slots across the first column, a month, the totals and the empty columns after them. */
const WIDTHS = { items: 18, month: 10, total: 13, rest: 10 };

const STYLES: Record<Shown['style'], { color: Rgb; weight: number; em: number }> = {
  title: { color: TEXT, weight: BOLD, em: 16 },
  note: { color: SOFT, weight: REGULAR, em: 11.5 },
  head: { color: TEXT, weight: BOLD, em: EM },
  label: { color: TEXT, weight: REGULAR, em: EM },
  strong: { color: TEXT, weight: BOLD, em: EM },
  figure: { color: TEXT, weight: REGULAR, em: EM },
  total: { color: TEXT, weight: BOLD, em: EM },
  error: { color: RED, weight: BOLD, em: EM },
};

/** The months a page has room for beside the items and totals. */
export const monthsFor = ({ across }: PageSize) =>
  Math.max(1, Math.min(12, Math.floor((across - WIDTHS.items - WIDTHS.total) / WIDTHS.month)));

/** The lines a page has room for, with rows to spare for paws. */
export const linesFor = ({ down }: PageSize) =>
  Math.max(LENGTHS.min, Math.min(LENGTHS.max, down - 10));

/** Where each column begins, in slots, to past the page's right. */
export function columnsOf({ across }: PageSize, months: number) {
  const starts = [0];
  while (starts.at(-1)! < across || starts.length < months + 3) {
    const column = starts.length - 1;
    const wide =
      column === 0
        ? WIDTHS.items
        : column <= months
          ? WIDTHS.month
          : column === months + 1
            ? WIDTHS.total
            : WIDTHS.rest;
    starts.push(starts.at(-1)! + wide);
  }
  return starts;
}

interface Style {
  readonly color: Rgb;
  readonly weight: number;
  readonly em: number;
  readonly kind: number;
  readonly align?: 'left' | 'middle' | 'right';
}

/** Marks for text on the page, set again as a whole when something on it changes. */
export function createSheetOfMarks(root: TgpuRoot, font: Font, capacity: number) {
  const marks: Marks = root.createBuffer(d.arrayOf(Mark, capacity)).$usage('storage');
  const bytes = new ArrayBuffer(d.sizeOf(Mark) * capacity);
  const floats = new Float32Array(bytes);
  const whole = new Uint32Array(bytes);
  const size = d.sizeOf(Mark) / 4;
  let count = 0;

  const advanceOf = (code: number) =>
    code >= 48 && code <= 57 ? TABULAR : font.advance(font.glyphOf(code));

  const widthOf = (text: string) => {
    let wide = 0;
    for (const character of text) wide += advanceOf(character.codePointAt(0)!);
    return wide;
  };

  return {
    marks,
    get count() {
      return count;
    },
    clear() {
      count = 0;
    },
    /** Sets a line with its baseline at `y`, and returns where it ends. */
    set(text: string, x: number, y: number, style: Style) {
      const { color, weight, em, kind, align = 'left' } = style;
      let pen = x - widthOf(text) * em * (align === 'right' ? 1 : align === 'middle' ? 0.5 : 0);
      let place = kind;
      if (kind === FIGURE) place = WORD;
      for (const character of text) {
        const code = character.codePointAt(0)!;
        const glyph = font.glyphOf(code);
        const advance = advanceOf(code);
        if (font.inked(glyph) && count < capacity) {
          const at = count * size;
          floats.set([...color, 1], at);
          floats[at + 4] = pen + ((advance - font.advance(glyph)) / 2) * em;
          floats[at + 5] = y;
          floats[at + 6] = em;
          floats[at + 7] = em;
          floats[at + 8] = weight;
          whole[at + 9] = glyph;
          whole[at + 10] = place;
          floats[at + 11] = 0;
          count++;
        }
        // Only what follows a figure's first digit may turn into another: none starts with 0
        place = kind;
        pen += advance * em;
      }
      return pen;
    },
    /** Uploads what was set since it was cleared. */
    flush() {
      const used = count * d.sizeOf(Mark);
      if (used > 0) marks.write(bytes.slice(0, used), { endOffset: used });
    },
  };
}

export type Writing = ReturnType<typeof createSheetOfMarks>;

/** Points from a row's top to the baseline of its text. */
const baseline = (em: number, height = ROW) => height / 2 + em * 0.36;

/** Sets the sheet's cells, its column letters and row numbers. */
export function writeSheet(
  writing: Writing,
  budget: Budget,
  page: PageSize,
  columns: readonly number[],
  selected: { readonly from: Place; readonly to: Place },
) {
  writing.clear();
  const small = { em: 11, kind: FLAT, align: 'middle' } as const;
  for (let column = 0; column + 1 < columns.length; column++) {
    const left = LEFT + columns[column]! * PITCH;
    const right = LEFT + columns[column + 1]! * PITCH;
    const on = column >= selected.from.column && column <= selected.to.column;
    writing.set(letters(column), (left + right) / 2, TOP - LETTERS + baseline(11, LETTERS), {
      ...small,
      color: on ? GREEN : SOFT,
      weight: on ? BOLD : REGULAR,
    });
    for (let row = 0; row < budget.rows; row++) {
      const cell = budget.shown(column, row);
      if (!cell) continue;
      const { color, weight, em } = STYLES[cell.style];
      writing.set(cell.text, cell.left ? left + PAD : right - PAD, TOP + row * ROW + baseline(em), {
        color,
        weight,
        em,
        kind: cell.left ? WORD : FIGURE,
        align: cell.left ? 'left' : 'right',
      });
    }
  }
  for (let row = 0; row < page.down; row++) {
    const on = row >= selected.from.row && row <= selected.to.row;
    writing.set(String(row + 1), GUTTER / 2, TOP + row * ROW + baseline(11), {
      ...small,
      color: on ? GREEN : SOFT,
      weight: on ? BOLD : REGULAR,
    });
  }
  writing.flush();
}

export interface Flag {
  readonly box: d.v4f;
  readonly name: string;
}

/** What the bars around the sheet say. */
export interface Status {
  readonly cell: Place;
  readonly formula: string;
  readonly says: string;
  readonly undo: number;
  /** The box and name on the flag of whoever else has the sheet open. */
  readonly flag: Flag | undefined;
}

/** Sets the menu, the formula bar and the tabs. */
export function writeBars(writing: Writing, page: PageSize, status: Status) {
  writing.clear();
  const flat = { kind: FLAT, em: 12, weight: REGULAR } as const;
  const menu = MENU / 2 + 4.3;
  let x = writing.set('Budget_FINAL_v7', 12, menu, { ...flat, color: WHITE, weight: BOLD }) + 22;
  for (const item of ['File', 'Edit', 'View', 'Insert', 'Format', 'Data', 'Help']) {
    if (x > page.width - 130) break;
    x = writing.set(item, x, menu, { ...flat, color: WHITE }) + 16;
  }
  const button = { ...flat, weight: BOLD, align: 'middle' } as const;
  writing.set('Undo', page.width - 43, menu, {
    ...button,
    color: status.undo > 0.5 ? GREEN : WHITE,
  });

  const field = MENU + FORMULA / 2 + 4.3;
  writing.set(nameOf(status.cell), 42, field, { ...flat, color: TEXT, align: 'middle' });
  writing.set('fx', 88, field, { ...flat, color: SOFT, weight: BOLD, align: 'middle' });
  writing.set(status.formula, 110, field, { ...flat, color: TEXT });

  const foot = page.height - TABS / 2 + 3.4;
  writing.set('Budget', 90, foot, { ...flat, color: GREEN, weight: BOLD, align: 'middle' });
  const next = writing.set('Sheet2', 156, foot, { ...flat, color: SOFT });
  if (page.width > 620) writing.set('do not open', next + 24, foot, { ...flat, color: SOFT });
  const { flag } = status;
  if (flag) {
    const { box, name } = flag;
    const style = { ...flat, em: 10.5, color: WHITE, weight: BOLD, align: 'middle' } as const;
    writing.set(name, (box.x + box.z) / 2, box.w - 4, style);
  }
  writing.set(status.says, page.width - 12, foot, { ...flat, color: SOFT, align: 'right' });
  writing.flush();
}

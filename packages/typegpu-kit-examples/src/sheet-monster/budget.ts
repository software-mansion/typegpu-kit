// The workbook: its cells, the sums over them and what is missing. Knows nothing of the GPU.

export interface Place {
  readonly column: number;
  readonly row: number;
}

/** How a cell reads on the page. */
export interface Shown {
  readonly text: string;
  readonly style: 'title' | 'note' | 'head' | 'label' | 'strong' | 'figure' | 'total' | 'error';
  /** Set to the left of its cell, as words are, rather than to the right. */
  readonly left: boolean;
}

/** What fills a cell: a heading's tint, a total's, or a rule's for errors. */
export type Fill = 'head' | 'total' | 'bad';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/**
 * What is spent on each line in a month, and how far that goes up and down over the year. A page
 * takes as many as it has rows for.
 */
const LINES: readonly (readonly [name: string, amount: number, swing: number])[] = [
  ['Salaries', 48_200, 0.04],
  ['Contractors', 9_450, 0.4],
  ['Rent', 2_400, 0],
  ['Electricity', 1_180, 0.35],
  ['Internet', 320, 0],
  ['Hosting', 3_640, 0.2],
  ['Licences', 2_175, 0.1],
  ['Laptops', 4_990, 0.9],
  ['Travel', 3_310, 0.7],
  ['Insurance', 1_730, 0],
  ['Accounting', 1_400, 0.15],
  ['Marketing', 6_875, 0.45],
  ['Stationery', 238, 0.6],
  ['Coffee', 612, 0.2],
  ['Mice', 64, 0.4],
  ['Heating', 860, 0.8],
  ['Hotels', 1_925, 0.7],
  ['Training', 1_250, 0.6],
  ['Legal', 2_260, 0.5],
  ['Printing', 415, 0.5],
  ['Catering', 945, 0.5],
  ['Plants', 120, 0.3],
  ['Cleaning', 780, 0.1],
  ['Repairs', 540, 0.9],
  ['Parking', 360, 0.1],
  ['Phones', 495, 0.2],
  ['Postage', 87, 0.6],
  ['Cables', 142, 0.8],
  ['Lamps', 96, 0.7],
  ['Birthday cake', 75, 0.3],
];
const HEAD = 3;
const FIRST = 4;
/** The fewest and most lines that a budget has. */
export const LENGTHS = { min: 6, max: LINES.length };
/** What a click types into an empty cell, always the same in each. */
const TREATS = [9_999, 404, 1_250, 88, 5_318, 777, 42_000];
export const treatFor = ({ column, row }: Place) => TREATS[(row * 5 + column) % TREATS.length]!;
/** Seconds a figure that changed stays red, and that an error takes to reach the next cell. */
const ALARM = 1.6;
const SPREAD = 0.05;
/** Seconds before it starts to spread: long enough for a guilty look. */
const GUILT = 0.5;

/** A column's letters. */
export function letters(column: number): string {
  const rest = Math.floor(column / 26);
  return (rest > 0 ? letters(rest - 1) : '') + String.fromCharCode(65 + (column % 26));
}

export const nameOf = ({ column, row }: Place) => `${letters(column)}${row + 1}`;

const grouped = (value: number) => String(Math.round(value)).replace(/\B(?=(\d{3})+$)/g, ',');

const key = (column: number, row: number) => row * 64 + column;

/** A year of an office's spending, over the months and lines that a page has room for. */
export function createBudget(months: number, length: number) {
  const total = months + 1;
  const lines = LINES.slice(0, length);
  const last = FIRST + length - 1;
  /** The row of the totals. */
  const totals = last + 1;
  /** Figures by cell, and the cells a creature has eaten sums from. */
  const values = new Map<number, number>();
  const torn = new Set<number>();
  const alarms = new Map<number, number>();
  /** What is left of a sum that is being eaten. */
  let bitten: { readonly column: number; readonly row: number; readonly text: string } | undefined;
  /** The rows that have something in them. */
  let rows = totals + 1;
  /** Where the sum of everything was, and when it was eaten: the error spreads from there. */
  let ruin: { readonly from: Place; readonly at: number } | undefined;
  let now = 0;

  const refill = () => {
    values.clear();
    torn.clear();
    lines.forEach(([, amount, swing], line) => {
      for (let month = 0; month < months; month++) {
        const wave = Math.sin(month * 1.9 + line * 2.3) * 0.6 + Math.sin(month * 4.1 + line) * 0.4;
        const step = amount > 1000 ? 5 : 1;
        const value = Math.round((amount * (1 + wave * swing)) / step) * step;
        values.set(key(month + 1, line + FIRST), value);
      }
    });
  };
  refill();

  const isSum = (column: number, row: number) =>
    (row === totals && column >= 1 && column <= total) ||
    (column === total && row >= FIRST && row <= last);

  /** A cell's figure, or undefined where a sum it needs is torn out. */
  const valueOf = (column: number, row: number): number | undefined => {
    if (!isSum(column, row)) return values.get(key(column, row)) ?? 0;
    if (torn.has(key(column, row))) return undefined;
    let sum = 0;
    if (row === totals) {
      for (let r = FIRST; r <= last; r++) {
        const value = valueOf(column, r);
        if (value === undefined) return undefined;
        sum += value;
      }
      return sum;
    }
    for (let c = 1; c <= months; c++) sum += valueOf(c, row)!;
    return sum;
  };

  /** The sums that a cell goes into. */
  const above = (column: number, row: number): Place[] => {
    if (row < FIRST || row > totals || column < 1 || column > total) return [];
    const places = [
      { column: total, row },
      { column, row: totals },
      { column: total, row: totals },
    ];
    return places.filter((place) => place.column !== column || place.row !== row);
  };
  const tear = ({ column, row }: Place) => {
    torn.add(key(column, row));
    if (row === totals && column === total) ruin = { from: { column, row }, at: now };
  };
  const alarm = (place: Place) => {
    for (const { column, row } of above(place.column, place.row)) alarms.set(key(column, row), now);
  };

  /** Whether the error has reached a cell. */
  const ruined = (column: number, row: number) =>
    ruin !== undefined &&
    now - ruin.at >
      GUILT + Math.hypot((column - ruin.from.column) * 1.7, row - ruin.from.row) * SPREAD;
  const alarmed = (column: number, row: number) =>
    now - (alarms.get(key(column, row)) ?? -Infinity) < ALARM;

  const shown = (column: number, row: number): Shown | undefined => {
    if (column === 0) {
      if (row === 0) return { text: 'Operating budget', style: 'title', left: true };
      if (row === 1) return { text: 'All amounts in USD', style: 'note', left: true };
      if (row === HEAD) return { text: 'Item', style: 'head', left: true };
      if (row === totals) return { text: 'TOTAL', style: 'strong', left: true };
      const line = lines[row - FIRST];
      return line && { text: line[0], style: 'label', left: true };
    }
    if (row === HEAD && column <= total) {
      return { text: column === total ? 'Total' : MONTHS[column - 1]!, style: 'head', left: false };
    }
    const sum = isSum(column, row);
    const own = values.get(key(column, row));
    if (!sum && own === undefined) return undefined;
    if (bitten?.column === column && bitten.row === row) {
      return { text: bitten.text, style: 'error', left: false };
    }
    const value = valueOf(column, row);
    if (value === undefined || ruined(column, row))
      return { text: '#REF!', style: 'error', left: false };
    const style = alarmed(column, row) ? 'error' : sum ? 'total' : 'figure';
    return { text: grouped(value), style, left: false };
  };

  /** The figure that the show has typed and eaten: a line of an office's budget that all know. */
  const favourite: Place = { column: months, row: Math.min(last - 1, FIRST + 11) };

  const fillOf = (column: number, row: number): Fill | undefined => {
    if (column > total) return undefined;
    if (row >= FIRST && row <= totals && column > 0) {
      if (ruined(column, row) || alarmed(column, row) || torn.has(key(column, row))) return 'bad';
    }
    return row === HEAD ? 'head' : row === totals ? 'total' : undefined;
  };

  return {
    months,
    total,
    totals,
    favourite,
    get rows() {
      return rows;
    },
    shown,
    fillOf,
    valueOf,
    /** Whether a figure may be typed into a cell. */
    open: ({ column, row }: Place) => column > 0 && (row !== HEAD || column > total),
    /** Whether there is a figure to eat. */
    edible: ({ column, row }: Place) =>
      isSum(column, row) ? !torn.has(key(column, row)) : (values.get(key(column, row)) ?? 0) !== 0,
    /** Text of the formula bar for a cell. */
    formula({ column, row }: Place) {
      if (isSum(column, row)) {
        if (torn.has(key(column, row))) return '=SUM(#REF!)';
        const [from, to] =
          row === totals
            ? [
                { column, row: FIRST },
                { column, row: last },
              ]
            : [
                { column: 1, row },
                { column: months, row },
              ];
        return `=SUM(${nameOf(from)}:${nameOf(to)})`;
      }
      const value = values.get(key(column, row));
      return value === undefined ? (shown(column, row)?.text ?? '') : String(value);
    },
    /** Leaves `text` of the figure in a cell, and nothing at last, with every sum over it red. */
    nibble(place: Place, text: string) {
      const { column, row } = place;
      const cell = key(column, row);
      if (isSum(column, row)) {
        bitten = text === '' ? undefined : { column, row, text };
        if (text === '') tear(place);
      } else {
        const value = Number(text.replace(/,/g, ''));
        if (value > 0) values.set(cell, value);
        else values.delete(cell);
      }
      alarm(place);
    },
    /** Types a figure into a cell, or empties it with 0. */
    type(place: Place, value: number) {
      const cell = key(place.column, place.row);
      if (isSum(place.column, place.row)) torn.delete(cell);
      else if (value > 0) {
        values.set(cell, value);
        rows = Math.max(rows, place.row + 1);
      } else values.delete(cell);
    },
    /** Takes back everything since the file was opened. */
    undo() {
      refill();
      alarms.clear();
      ruin = undefined;
      bitten = undefined;
    },
    /** Moves time on, and returns whether that changes how a cell looks. */
    update(seconds: number) {
      now = seconds;
      if (ruin && now - ruin.at < GUILT + (total * 1.7 + totals + 1) * SPREAD) return true;
      for (const [cell, since] of alarms) {
        if (now - since < ALARM) continue;
        alarms.delete(cell);
        return true;
      }
      return false;
    },
    grouped,
  };
}

export type Budget = ReturnType<typeof createBudget>;

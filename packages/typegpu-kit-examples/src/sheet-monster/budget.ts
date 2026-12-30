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

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** What is spent on each line in a month, and how far that goes up and down over the year. */
const LINES: readonly (readonly [name: string, amount: number, swing: number])[] = [
  ['Salaries', 48_200, 0.04],
  ['Contractors', 9_450, 0.4],
  ['Rent', 2_400, 0],
  ['Electricity', 1_180, 0.35],
  ['Heating', 860, 0.8],
  ['Internet', 320, 0],
  ['Hosting', 3_640, 0.2],
  ['Licences', 2_175, 0.1],
  ['Laptops', 4_990, 0.9],
  ['Travel', 3_310, 0.7],
  ['Hotels', 1_925, 0.7],
  ['Training', 1_250, 0.6],
  ['Insurance', 1_730, 0],
  ['Accounting', 1_400, 0.15],
  ['Legal', 2_260, 0.5],
  ['Marketing', 6_875, 0.45],
  ['Printing', 415, 0.5],
  ['Stationery', 238, 0.6],
  ['Coffee', 612, 0.2],
  ['Catering', 945, 0.5],
  ['Plants', 120, 0.3],
  ['Mice', 64, 0.4],
];
const HEAD = 3;
export const FIRST = 4;
const LAST = FIRST + LINES.length - 1;
/** The row of the totals. */
export const TOTALS = LAST + 1;
/** Seconds a figure that changed stays red. */
const ALARM = 1.6;

/** A column's letters. */
export function letters(column: number): string {
  const rest = Math.floor(column / 26);
  return (rest > 0 ? letters(rest - 1) : '') + String.fromCharCode(65 + (column % 26));
}

export const nameOf = ({ column, row }: Place) => `${letters(column)}${row + 1}`;

const grouped = (value: number) =>
  String(Math.round(value)).replace(/\B(?=(\d{3})+$)/g, ',');

const key = (column: number, row: number) => row * 64 + column;

/** A year of an office's spending over the months a page has room for. */
export function createBudget(months: number) {
  const total = months + 1;
  /** Figures by cell, and the cells a creature has eaten sums from. */
  const values = new Map<number, number>();
  const torn = new Set<number>();
  const alarms = new Map<number, number>();
  let now = 0;

  const refill = () => {
    values.clear();
    torn.clear();
    LINES.forEach(([, amount, swing], line) => {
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
    (row === TOTALS && column >= 1 && column <= total) ||
    (column === total && row >= FIRST && row <= LAST);

  /** A cell's figure, or undefined where a sum it needs is torn out. */
  const valueOf = (column: number, row: number): number | undefined => {
    if (!isSum(column, row)) return values.get(key(column, row)) ?? 0;
    if (torn.has(key(column, row))) return undefined;
    let sum = 0;
    if (row === TOTALS) {
      for (let r = FIRST; r <= LAST; r++) {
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
    if (row < FIRST || row > TOTALS || column < 1 || column > total) return [];
    const places = [
      { column: total, row },
      { column, row: TOTALS },
      { column: total, row: TOTALS },
    ];
    return places.filter((place) => place.column !== column || place.row !== row);
  };
  const alarm = (place: Place) => {
    for (const { column, row } of above(place.column, place.row)) alarms.set(key(column, row), now);
  };

  const shown = (column: number, row: number): Shown | undefined => {
    if (column === 0) {
      if (row === 0) return { text: 'Operating budget', style: 'title', left: true };
      if (row === 1) return { text: 'All amounts in USD', style: 'note', left: true };
      if (row === HEAD) return { text: 'Item', style: 'head', left: true };
      if (row === TOTALS) return { text: 'TOTAL', style: 'strong', left: true };
      const line = LINES[row - FIRST];
      return line && { text: line[0], style: 'label', left: true };
    }
    if (row === HEAD && column <= total) {
      return { text: column === total ? 'Total' : MONTHS[column - 1]!, style: 'head', left: false };
    }
    const sum = isSum(column, row);
    const own = values.get(key(column, row));
    if (!sum && own === undefined) return undefined;
    const value = valueOf(column, row);
    if (value === undefined) return { text: '#REF!', style: 'error', left: false };
    const lately = now - (alarms.get(key(column, row)) ?? -Infinity) < ALARM;
    const style = lately ? 'error' : sum ? 'total' : 'figure';
    return { text: grouped(value), style, left: false };
  };

  return {
    months,
    total,
    rows: TOTALS + 1,
    shown,
    valueOf,
    /** Whether there is a figure to eat. */
    edible: ({ column, row }: Place) =>
      isSum(column, row)
        ? !torn.has(key(column, row))
        : (values.get(key(column, row)) ?? 0) !== 0,
    /** Text of the formula bar for a cell. */
    formula({ column, row }: Place) {
      if (isSum(column, row)) {
        if (torn.has(key(column, row))) return '=SUM(#REF!)';
        const [from, to] =
          row === TOTALS
            ? [
                { column, row: FIRST },
                { column, row: LAST },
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
    /** Takes the figure out of a cell and returns its text. */
    eat(place: Place) {
      const { column, row } = place;
      const text = shown(column, row)?.text;
      if (isSum(column, row)) torn.add(key(column, row));
      else values.delete(key(column, row));
      alarm(place);
      return text;
    },
    /** Types a figure into a cell. */
    type(place: Place, value: number) {
      if (isSum(place.column, place.row)) torn.delete(key(place.column, place.row));
      else values.set(key(place.column, place.row), value);
      alarm(place);
    },
    /** Takes back everything since the file was opened. */
    undo() {
      refill();
      alarms.clear();
    },
    /** Moves time on, and returns whether an alarm went off or ended. */
    update(seconds: number) {
      now = seconds;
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

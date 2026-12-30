import { AMBER, CREAM, flapOf } from './reel.ts';

/** What the board shows: its flights, or a scene. */
export const FLIGHTS = 0;
export const PLANE = 1;
export const WHALE = 2;
export const FACE = 3;

export interface Flight {
  readonly time: string;
  readonly number: string;
  readonly to: string;
  readonly gate: string;
  readonly status: string;
  /** The scene its departure shows, for which its status is called in amber. */
  readonly show?: number;
}

/** The flight the face finds on the board. */
const EX: Flight = {
  time: '06:40',
  number: 'EX 001',
  to: 'YOUR EX',
  gate: 'E9',
  status: 'DO NOT BOARD',
};
/** What the board says of it once it is found. */
const FOUND: Flight = { ...EX, to: 'YOUR EX, DO NOT BOARD', status: 'WE MEAN IT' };

const DEPARTURES: readonly Flight[] = [
  {
    time: '05:55',
    number: 'BL 052',
    to: 'INSIDE A WHALE',
    gate: '20',
    status: 'GATE OPEN',
    show: WHALE,
  },
  {
    time: '06:10',
    number: 'UP 012',
    to: 'ANYWHERE BUT HERE',
    gate: 'B7',
    status: 'BOARDING NOW',
    show: PLANE,
  },
  {
    time: '06:15',
    number: 'WH 010',
    to: 'WHO IS LOOKING',
    gate: '??',
    status: 'LAST CALL',
    show: FACE,
  },
  EX,
  { time: '06:55', number: 'ZZ 001', to: 'BACK TO BED', gate: 'A1', status: 'DELAYED 5 MIN' },
  { time: '07:05', number: 'LT 007', to: 'LAST TUESDAY', gate: 'C3', status: 'ALREADY LEFT' },
  { time: '07:20', number: 'MD 075', to: 'MILDLY PARIS', gate: 'D4', status: 'CLOSE ENOUGH' },
  { time: '08:00', number: 'NO 404', to: 'NOWHERE', gate: '--', status: 'NOT FOUND' },
  { time: '08:25', number: 'MO 039', to: 'THE MOON, ONE WAY', gate: 'M1', status: 'BRING A COAT' },
  { time: '08:40', number: 'AT 009', to: 'ATLANTIS', gate: 'H2', status: 'LANDED, SANK' },
  {
    time: '09:15',
    number: 'SO 050',
    to: 'SOUTH OF NORTH',
    gate: 'F6',
    status: 'ON ITS WAY, SORT OF',
  },
  {
    time: '09:30',
    number: 'GR 018',
    to: 'YOUR CHILDHOOD',
    gate: 'K1',
    status: 'NO RETURN FLIGHTS',
  },
  {
    time: '10:05',
    number: 'CL 003',
    to: 'A SMALL CLOUD',
    gate: 'G8',
    status: 'STANDING ROOM ONLY',
  },
  { time: '10:20', number: 'MN 100', to: 'MONDAY', gate: 'A1', status: 'CANCELLED, HOORAY' },
  { time: '11:45', number: 'XX 999', to: 'THE OTHER GATE', gate: 'Z9', status: 'RUN' },
  { time: '12:00', number: 'LU 012', to: 'LUNCH', gate: 'B2', status: 'ON TIME' },
  {
    time: '12:30',
    number: 'QU 001',
    to: 'THE FRONT OF THE QUEUE',
    gate: 'J5',
    status: 'BEHIND YOU',
  },
  { time: '13:13', number: 'BM 013', to: 'BERMUDA, PROBABLY', gate: '??', status: 'WHERE IS IT' },
  {
    time: '14:00',
    number: 'EA 360',
    to: 'HERE, THE LONG WAY',
    gate: 'A2',
    status: 'BACK BY SUPPER',
  },
  { time: '15:10', number: 'VO 451', to: 'A NICE VOLCANO', gate: 'L7', status: 'SMOKING AREA' },
];

/** How many scenes have a flight. */
export const SCENES = DEPARTURES.filter(({ show }) => show !== undefined).length;

/** Columns of the wide board: where each field starts. */
const COLUMNS = { time: 6, number: 16, to: 28, status: 53, gate: 76 };
/** The narrow board gives a flight two lines, with the status under its destination. */
const NARROW = { time: 2, to: 9, gate: 34 };
/** Columns the wide layout needs. */
const ENOUGH = 88;
/** The row of the column names, and of the first flight. */
const NAMES = 1;
const FIRST = 4;

export interface Grid {
  readonly columns: number;
  readonly rows: number;
}

/** The row and column a flight's destination starts at, and the rows it takes. */
export interface Place {
  readonly flight: Flight;
  readonly column: number;
  readonly row: number;
  readonly lines: number;
}

/** A module's cell of the timetable: its flap in the low byte, then the number of its field. */
export const FIELD = 8;
/** The most fields a board has, with 0 for the modules where nothing is written. */
export const FIELDS = 256;
/** Set where the flight now leaving is printed, which no scene covers. */
export const PINNED = 1 << 24;

/** What the timetable calls out. */
export interface Calls {
  /** The scenes whose flights have left. */
  readonly departed: ReadonlySet<number>;
  /** The scene on show, whose flight stays on the board in amber, or `FLIGHTS`. */
  readonly leaving: number;
  /** Whether the face has found its flight. */
  readonly found: boolean;
}

/** Sets the flights on a board: what each module shows of the timetable, and where they are. */
export function typeset(
  { columns, rows }: Grid,
  { departed, leaving, found }: Calls,
): {
  readonly cells: Uint32Array;
  readonly places: readonly Place[];
} {
  const cells = new Uint32Array(columns * rows).fill(flapOf(' '));
  let fields = 0;
  const print = (row: number, column: number, words: string, ink = CREAM, pinned = false) => {
    if (row >= rows) return;
    fields++;
    for (const [k, character] of [...words].slice(0, columns - column).entries()) {
      cells[row * columns + column + k] =
        flapOf(character, ink) | (fields << FIELD) | (pinned ? PINNED : 0);
    }
  };
  const places: Place[] = [];
  const wide = columns >= ENOUGH;
  const each = wide ? 2 : 3;
  const last = rows - 2;
  if (wide) {
    print(NAMES, COLUMNS.time, 'TIME', AMBER);
    print(NAMES, COLUMNS.number, 'NO.', AMBER);
    print(NAMES, COLUMNS.to, 'DESTINATION', AMBER);
    print(NAMES, COLUMNS.status, 'STATE', AMBER);
    print(NAMES, COLUMNS.gate, 'GATE', AMBER);
  }
  for (const [i, listed] of DEPARTURES.entries()) {
    const flight = found && listed === EX ? FOUND : listed;
    const row = (wide ? FIRST : 2) + i * each;
    if (row + each - 2 > last) break;
    const { show } = flight;
    const gone = show !== undefined && departed.has(show);
    const calling = show !== undefined && show === leaving;
    const status = gone ? 'DEPARTED' : flight.status;
    const ink = calling || flight === FOUND ? AMBER : CREAM;
    const state = calling || (show !== undefined && !gone) ? AMBER : CREAM;
    const at = wide ? COLUMNS : NARROW;
    print(row, at.time, flight.time, CREAM, calling);
    print(row, at.to, flight.to, ink, calling);
    print(row, at.gate, flight.gate, CREAM, calling && show !== FACE);
    if (wide) {
      print(row, COLUMNS.number, flight.number, CREAM, calling);
      // The face stands where its own state is printed
      print(row, COLUMNS.status, status, state, calling && show !== FACE);
    } else print(row + 1, NARROW.to, status, state, calling);
    places.push({ flight, column: at.to, row, lines: wide ? 1 : 2 });
  }
  return { cells, places };
}

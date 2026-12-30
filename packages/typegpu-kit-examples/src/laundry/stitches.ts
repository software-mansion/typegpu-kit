// Letters and signs counted out in stitches, as on a pattern for cross-stitch or knitting

/** Capitals five stitches wide and seven high, a row a number with the leftmost stitch highest. */
const LETTERS: Readonly<Record<string, readonly number[]>> = {
  A: [14, 17, 17, 31, 17, 17, 17],
  C: [14, 17, 16, 16, 16, 17, 14],
  G: [14, 17, 16, 23, 17, 17, 14],
  H: [17, 17, 17, 31, 17, 17, 17],
  I: [14, 4, 4, 4, 4, 4, 14],
  K: [17, 18, 20, 24, 20, 18, 17],
  L: [16, 16, 16, 16, 16, 16, 31],
  N: [17, 25, 25, 21, 19, 19, 17],
  O: [14, 17, 17, 17, 17, 17, 14],
  P: [30, 17, 17, 30, 16, 16, 16],
  R: [30, 17, 17, 30, 20, 18, 17],
  S: [15, 16, 16, 14, 1, 1, 30],
  T: [31, 4, 4, 4, 4, 4, 4],
  U: [17, 17, 17, 17, 17, 17, 14],
  Y: [17, 17, 10, 4, 4, 4, 4],
  '.': [0, 0, 0, 0, 0, 12, 12],
  ' ': [0, 0, 0, 0, 0, 0, 0],
};

export interface Chart {
  readonly columns: number;
  readonly rows: number;
  /** One colour a stitch, 0 for none, row by row from the top. */
  readonly cells: Uint8Array;
}

export function chart(columns: number, rows: number) {
  const cells = new Uint8Array(columns * rows);
  const set = (x: number, y: number, colour: number) => {
    if (x >= 0 && y >= 0 && x < columns && y < rows) cells[y * columns + x] = colour;
  };
  const self = {
    columns,
    rows,
    cells,
    write(text: string, left: number, top: number, colour: number) {
      let x = left;
      for (const letter of text) {
        const drawn = LETTERS[letter];
        if (!drawn) throw new Error(`stitches: no pattern for ${letter}`);
        for (const [row, bits] of drawn.entries()) {
          for (let k = 0; k < 5; k++) if (bits & (16 >> k)) set(x + k, top + row, colour);
        }
        x += letter === '.' ? 4 : 6;
      }
      return self;
    },
    /** Draws rows of characters, a digit for a colour and anything else for none. */
    draw(picture: readonly string[], left: number, top: number) {
      for (const [y, line] of picture.entries()) {
        for (const [x, mark] of [...line].entries()) {
          if (mark > '0' && mark <= '9') set(left + x, top + y, Number(mark));
        }
      }
      return self;
    },
    /** Repeats a picture along a row from `left` to `right`. */
    border(picture: readonly string[], left: number, right: number, top: number) {
      const step = picture[0]!.length;
      const times = Math.floor((right - left) / step);
      const from = left + Math.floor((right - left - times * step) / 2);
      for (let i = 0; i < times; i++) self.draw(picture, from + i * step, top);
      return self;
    },
  };
  return self;
}

const HEART = ['.11.11..', '1111111.', '1111111.', '.11111..', '..111...', '...1....'];
const FORK = ['1.1.1', '1.1.1', '11111', '.111.', '..1..', '..1..', '..1..'];
const ZIGZAG = ['2...2.', '.2.2..', '..2...'];

/** Nonna's cross-stitch: 60 by 42 stitches. */
export const SHEET = chart(60, 42)
  .border(ZIGZAG, 0, 60, 0)
  .draw(HEART, 3, 6)
  .draw(HEART, 50, 6)
  .draw(FORK, 13, 5)
  .draw(FORK, 42, 5)
  .draw(HEART, 26, 6)
  .write('YOU LOOK', 7, 16, 1)
  .write('THIN.', 17, 27, 1)
  .border(ZIGZAG, 0, 60, 39);

/** The sock's leg: 24 by 30 stitches, with room for a spinner the fabric draws. */
export const SOCK = chart(24, 34).write('PAIR', 0, 15, 1).write('ING.', 1, 25, 1);

/** The scarf: 130 by 18 stitches, with room for the dots the fabric draws. */
export const SCARF = chart(130, 18)
  .border(['2.'], 0, 130, 0)
  .border(['.2'], 0, 130, 1)
  .write('LUCA IS TYPING', 3, 6, 1)
  .border(['2.'], 0, 130, 16)
  .border(['.2'], 0, 130, 17);

/** The scarf's column where its first typing dot begins. */
export const DOTS = 89;

/** Where a chart lies on its piece: the middle of its top edge, and metres a stitch. */
export const SHEET_AT = { u: 0, v: -0.1, stitch: 0.0275 };
export const SOCK_AT = { u: -0.1, v: -0.17, stitch: 0.0152 };
export const SCARF_AT = { u: 0, v: -0.045, stitch: 0.0176 };

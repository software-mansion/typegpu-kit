import { text, type Font } from '@typegpu/kit';
import { d } from 'typegpu';
import { BLANK, HELD } from './grid.ts';
import { ANY, Letter, LETTERS, NEVER, NONE, type Flock } from './flock.ts';

const WORDS = d.sizeOf(Letter) / 4;
const wordOf = (field: Exclude<keyof typeof Letter.propTypes, 'home'>) =>
  d.memoryLayoutOf(Letter, (letter) => letter[field]).offset / 4;
/** Where the fields of a letter are in its row after `home`, in words. */
const [EM, BODY, GLYPH, BORN, LEAVE] = [
  wordOf('em'),
  wordOf('body'),
  wordOf('glyph'),
  wordOf('born'),
  wordOf('leave'),
];
const [BACK, TONE, PART, PENS, ENDS] = [
  wordOf('back'),
  wordOf('tone'),
  wordOf('part'),
  wordOf('pens'),
  wordOf('ends'),
];

/** How a text is set on a body, in pixels. */
export interface Line {
  readonly body: number;
  readonly em: number;
  readonly tone: number;
  /** The block's corner from the body's middle. */
  readonly left: number;
  readonly top: number;
  readonly wrap?: number;
  readonly leading?: number;
  /** When a character is written, in seconds, or before the page opened. */
  readonly born?: (k: number) => number;
}

/** The rows of the page's letters, which texts are set into and which are uploaded when they change. */
export function createLines(flock: Flock, font: Font, longest: number) {
  const setter = text.typesetter(longest);
  const bytes = new ArrayBuffer(LETTERS * WORDS * 4);
  const floats = new Float32Array(bytes);
  const words = new Uint32Array(bytes);
  for (let i = 0; i < LETTERS; i++) words[i * WORDS + GLYPH] = NONE;
  /** The answer in reading order: a letter's row, or `BLANK` for a space. */
  const sequence = new Uint32Array(LETTERS).fill(BLANK);
  let dirty = true;

  return {
    setter,
    sequence,

    /** Sets `string` into the rows from `first`, clears up to `room`, and returns its layout. */
    set(first: number, room: number, string: string, line: Line) {
      const { em, wrap, leading } = line;
      const laid = setter.set(font, string, {
        em,
        align: 'left',
        baseline: 'top',
        ...(wrap !== undefined && { wrap }),
        ...(leading !== undefined && { leading: leading / em }),
      });
      let k = 0;
      for (let i = 0; i < string.length && k < room; i++) {
        if (string[i] === ' ') continue;
        const at = (first + k) * WORDS;
        const glyph = laid.glyphs[k]!;
        floats[at] = line.left + laid.pens[k * 2]! + (font.advance(glyph) * em) / 2;
        floats[at + 1] = line.top - laid.pens[k * 2 + 1]! - HELD * em;
        floats[at + EM] = em;
        words[at + BODY] = line.body;
        words[at + GLYPH] = glyph;
        floats[at + BORN] = line.born?.(i) ?? -1;
        floats[at + LEAVE] = NEVER;
        floats[at + BACK] = 0;
        words[at + TONE] = line.tone;
        words[at + PART] = ANY;
        floats[at + PENS] = floats[at + PENS + 1] = 0;
        words[at + ENDS] = string[i + 1] === ' ' ? 1 : 0;
        k++;
      }
      const count = k;
      for (; k < room; k++) words[(first + k) * WORDS + GLYPH] = NONE;
      dirty = true;
      return { count, width: laid.width, height: laid.height };
    },

    /** Where letter `row` is held on its body, across and down in pixels. */
    homeOf: (row: number) => [floats[row * WORDS]!, floats[row * WORDS + 1]!] as const,

    /** Where the ink of letter `row` ends to the right, in pixels from the middle of its body. */
    endOf(row: number) {
      const at = row * WORDS;
      return floats[at]! + (font.advance(words[at + GLYPH]!) * floats[at + EM]!) / 2;
    },

    /** Says how long after the answer's first letter `row` leaves its line, and how long back. */
    time(row: number, leave: number, back: number) {
      floats[row * WORDS + LEAVE] = leave;
      floats[row * WORDS + BACK] = back;
    },

    /** What `time` said of letter `row`. */
    timesOf: (row: number) => [floats[row * WORDS + LEAVE]!, floats[row * WORDS + BACK]!] as const,

    /** Says what letter `row` is in the creature, and its `pens`. */
    mark(row: number, part: number, pen = 0, cell = 0) {
      words[row * WORDS + PART] = part;
      floats[row * WORDS + PENS] = pen;
      floats[row * WORDS + PENS + 1] = cell;
    },

    /** Uploads the rows set since the last time. */
    flush() {
      if (dirty) flock.letters.write(bytes);
      dirty = false;
    },
  };
}

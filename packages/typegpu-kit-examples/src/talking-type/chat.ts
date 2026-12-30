import { text, type Font, type Surface } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { BODIES, Body, CARET, MARK, PLAIN, SEND } from './bodies.ts';
import { BLANK, HELD } from './grid.ts';
import { INK, Letter, LETTERS, MUTED, NEVER, NONE, NOTE, PAPER, type Rows } from './letters.ts';
import { ASIDE, NAME, TOPICS } from './words.ts';

// The bodies on the page
export const [HEAD, ANSWER, FIRST, SECOND, BOX, GO, CHIPS, CURSOR] = [0, 1, 2, 3, 4, 5, 6, 10];

// The rows of the letters: the answer's, two questions' in turn, and what stays on the page
export const LONGEST = 1000;
const QUESTION = 48;
const ASKED = [LONGEST, LONGEST + QUESTION] as const;
const LABELS = LONGEST + 2 * QUESTION;
const NOTED = LABELS + 38;
const WORDS = d.sizeOf(Letter) / 4;

/** The layout, in units: 800 of them fit a wide picture's height. */
const WIDE = { page: 800, column: 740, body: 16.6, leading: 25.6, ask: 25, label: 14.6 };
const NARROW = { page: 430, column: 394, body: 13.6, leading: 19, ask: 20, label: 13 };
const COLORS = {
  card: d.vec4f(1, 0.99, 0.973, 1),
  line: d.vec4f(0.87, 0.815, 0.75, 0.75),
  chip: d.vec4f(0.985, 0.962, 0.928, 1),
  mark: d.vec4f(0.185, 0.14, 0.13, 1),
  none: d.vec4f(),
};
/** Seconds from a line's letting go to that of the one over it, and along a line, per unit. */
const NEXT = 0.15;
const PEEL = 0.42 / 680;
/** How a bumped body springs back. */
const STIFF = 95;
const DAMP = 7;

interface Thing {
  /** Where it rests and where it is resting now, in pixels, and how far a bump has it off. */
  goal: [number, number];
  rest: [number, number];
  off: [number, number];
  pace: [number, number];
  angle: number;
  spin: number;
  half: [number, number];
  radius: number;
  alpha: number;
  shown: number;
  fill: d.v4f;
  edge: d.v4f;
  lift: number;
  mark: number;
  /** From 0 to 1, how far it has shrunk to the note it holds, and to what. */
  tucked: number;
  tuck: number;
  /** The share of a push it takes. */
  give: number;
  /** How fast it moves to a new place, per second. */
  haste: number;
}

const thing = (): Thing => ({
  goal: [0, 0],
  rest: [0, 0],
  off: [0, 0],
  pace: [0, 0],
  angle: 0,
  spin: 0,
  half: [1, 1],
  radius: 0,
  alpha: 0,
  shown: 0,
  fill: COLORS.none,
  edge: COLORS.none,
  lift: 0,
  mark: PLAIN,
  tucked: 0,
  tuck: 0,
  give: 1,
  haste: 9,
});

interface Line {
  readonly body: number;
  readonly em: number;
  readonly tone: number;
  /** The block's corner from the body's middle, in pixels. */
  readonly left: number;
  readonly top: number;
  readonly wrap?: number;
  readonly leading?: number;
  /** When letter `k` of the text, spaces counted, is written. */
  readonly born?: (k: number) => number;
}

/** The page of the chat: where its bubbles are, and the rows of all its letters. */
export function createChat(root: TgpuRoot, surface: Surface, rows: Rows, font: Font) {
  const bodies = root.createUniform(d.arrayOf(Body, BODIES));
  const things = Array.from({ length: BODIES }, thing);
  const setter = text.typesetter(LONGEST);
  const bytes = new ArrayBuffer(LETTERS * WORDS * 4);
  const floats = new Float32Array(bytes);
  const words = new Uint32Array(bytes);
  for (let i = 0; i < LETTERS; i++) words[i * WORDS + 4] = NONE;
  const sequence = new Uint32Array(LETTERS).fill(BLANK);

  let unit = 1;
  let shape = WIDE;
  let size = [0, 0];
  /** The question whose bubble is up, 0 or 1. */
  let asked = 0;
  /** Half the size of the answer's bubble round its note alone, in pixels. */
  let note = [0, 0];
  let dirty = true;

  /** Sets `words` into the rows from `first`, clears up to `room`, and returns the text's layout. */
  const set = (first: number, room: number, string: string, line: Line) => {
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
      floats[at + 2] = em;
      words[at + 3] = line.body;
      words[at + 4] = glyph;
      floats[at + 5] = line.born?.(i) ?? -1;
      floats[at + 6] = NEVER;
      floats[at + 7] = 0;
      words[at + 8] = line.tone;
      k++;
    }
    const count = k;
    for (; k < room; k++) words[(first + k) * WORDS + 4] = NONE;
    dirty = true;
    return { count, width: laid.width, height: laid.height };
  };

  const middle = () => size[0]! / 2;
  const place = (index: number, x: number, y: number, w: number, h: number) => {
    const body = things[index]!;
    body.goal = [x + w / 2, y + h / 2];
    body.half = [w / 2, h / 2];
    return body;
  };
  const jump = (index: number) => {
    const body = things[index]!;
    body.rest = [...body.goal];
    body.off = [0, 0];
    body.pace = [0, 0];
    body.angle = body.spin = 0;
  };

  /** Where the parts of the page go, in units from its top. */
  let marks = { ask: 0, answer: 0, chips: 0, box: 0 };

  /** The bubble of question `bank`, as wide as its words, and its letters. */
  const setQuestion = (bank: number, string: string) => {
    const em = shape.ask * unit;
    const pad = [em * 0.95, em * 0.62] as const;
    const { width, height } = text.typesetter(QUESTION).set(font, string, { em });
    const w = width + pad[0] * 2;
    const h = height + pad[1] * 2;
    const right = middle() + (shape.column * unit) / 2;
    const body = place(FIRST + bank, right - w, marks.ask * unit, w, h);
    body.radius = Math.min(h / 2, 30 * unit);
    body.lift = 0.45;
    body.give = 1.7;
    set(ASKED[bank]!, QUESTION, string, {
      body: FIRST + bank,
      em,
      tone: PAPER,
      left: -w / 2 + pad[0],
      top: -h / 2 + pad[1],
    });
  };

  /** The answer's letters, written from `born`, and the order they let go and come back in. */
  const setAnswer = (topic: number, born: (k: number) => number) => {
    const { answer: string, note: said } = TOPICS[topic]!;
    const pad = (shape === WIDE ? 32 : 20) * unit;
    const wideness = shape.column * unit;
    const em = shape.body * unit;
    const wrap = wideness - pad * 2;
    const leading = shape.leading * unit;
    // The bubble is as tall as its text
    const laid = setter.set(font, string, { em, align: 'left', wrap, leading: leading / em });
    const tall = laid.height + pad * 1.7;
    place(ANSWER, middle() - wideness / 2, marks.answer * unit, wideness, tall);
    const { count } = set(0, LONGEST, string, {
      body: ANSWER,
      em,
      tone: INK,
      left: -wideness / 2 + pad,
      top: -tall / 2 + pad * 0.82,
      wrap,
      leading,
      born,
    });
    const small = shape.label * unit;
    const noted = set(NOTED, 48, said, {
      body: ANSWER,
      em: small,
      tone: NOTE,
      left: -wideness / 2 + 24 * unit,
      top: -tall / 2 + 15 * unit,
    });
    note = [noted.width / 2 + 24 * unit, noted.height / 2 + 15 * unit];
    // The full stop lands last. From there the lines let go one after another, each from its end
    let end = 0;
    let line = 0;
    for (let k = count - 1; k >= 0; k--) {
      const at = k * WORDS;
      if (k === count - 1 || floats[at + 1]! < floats[at + WORDS + 1]! - unit) {
        end = floats[at]!;
        if (k < count - 1) line++;
      }
      floats[at + 6] = line * NEXT + ((end - floats[at]!) / unit) * PEEL;
      floats[at + 7] = (k / count) * 1.15;
    }
    let k = 0;
    for (let i = 0; i < string.length; i++) sequence[i] = string[i] === ' ' ? BLANK : k++;
    return { characters: string.length, letters: count };
  };

  /** Lays the page out for its size, with `topic` asked and answered. */
  const fit = (topic: number) => {
    const { width, height } = surface;
    if (width === size[0] && height === size[1]) return false;
    size = [width, height];
    const wide = width / height > 0.9;
    shape = wide ? WIDE : NARROW;
    unit = wide ? Math.min(height / shape.page, width / 860) : Math.min(width / 430, height / 800);
    const tall = height / unit;
    const wideness = shape.column * unit;
    const left = middle() - wideness / 2;

    const box = wide ? 60 : 50;
    const chip = wide ? 38 : 33;
    const top = wide ? 100 : 74;
    const lines = wide ? 1 : 2;
    marks = {
      ask: top,
      answer: top + (wide ? 78 : 62),
      chips: tall - box - (wide ? 34 : 24) - lines * (chip + 8) - 10,
      box: tall - box - (wide ? 30 : 22),
    };

    const mark = place(HEAD, left, (wide ? 30 : 20) * unit, 34 * unit, 34 * unit);
    Object.assign(mark, { radius: 11 * unit, alpha: 1, fill: COLORS.mark, mark: MARK });
    let row = LABELS;
    const label = (room: number, string: string, line: Line) => {
      const laid = set(row, room, string, line);
      row += room;
      return laid;
    };
    const em = shape.label * unit;
    const named = label(8, NAME, {
      body: HEAD,
      em: em * 1.22,
      tone: INK,
      left: 28 * unit,
      top: -em * 0.74,
    });
    label(30, ASIDE, {
      body: HEAD,
      em: em * 0.94,
      tone: MUTED,
      left: 40 * unit + named.width,
      top: -em * 0.5,
    });

    const answer = place(ANSWER, left, marks.answer * unit, wideness, 300 * unit);
    Object.assign(answer, {
      radius: 26 * unit,
      fill: COLORS.card,
      edge: COLORS.line,
      lift: 0.6,
      alpha: 1,
    });
    row += 48;

    const write = place(BOX, left, marks.box * unit, wideness, box * unit);
    Object.assign(write, {
      radius: (box / 2) * unit,
      alpha: 1,
      fill: COLORS.card,
      edge: COLORS.line,
      lift: 0.35,
      give: 0.22,
    });
    const round = (box - 16) * unit;
    const go = place(GO, left + wideness - round - 8 * unit, (marks.box + 8) * unit, round, round);
    Object.assign(go, { radius: round / 2, alpha: 1, mark: SEND, give: 0 });
    const caret = place(
      CURSOR,
      left + 25 * unit,
      (marks.box + box / 2 - 11) * unit,
      2 * unit,
      22 * unit,
    );
    Object.assign(caret, { radius: unit, alpha: 1, mark: CARET, give: 0 });

    let x = left;
    let y = marks.chips * unit;
    TOPICS.forEach(({ question }, i) => {
      const { width: long, height: high } = text.typesetter(QUESTION).set(font, question, { em });
      const w = long + (wide ? 23 : 26) * unit;
      if (x + w > left + wideness + 1) {
        x = left;
        y += (chip + 8) * unit;
      }
      const body = place(CHIPS + i, x, y, w, chip * unit);
      Object.assign(body, {
        radius: (chip / 2) * unit,
        alpha: 1,
        fill: COLORS.chip,
        edge: COLORS.line,
        lift: 0.1,
      });
      label(36, question, {
        body: CHIPS + i,
        em,
        tone: INK,
        left: -long / 2,
        top: -high / 2,
      });
      x += w + 7 * unit;
    });
    setQuestion(asked, TOPICS[topic]!.question);
    things[FIRST + asked]!.alpha = 1;
    for (let i = 0; i < BODIES; i++) {
      jump(i);
      things[i]!.shown = things[i]!.alpha;
    }
    return true;
  };

  const staging = Array.from({ length: BODIES }, () => ({
    at: d.vec2f(),
    going: d.vec2f(),
    turn: d.vec2f(1, 0),
    angle: 0,
    shift: d.vec2f(),
    half: d.vec2f(1),
    radius: 0,
    alpha: 0,
    fill: d.vec4f(),
    edge: d.vec4f(),
    lift: 0,
    mark: 0,
  }));

  return {
    bodies,
    things,
    sequence,
    get unit() {
      return unit;
    },
    get wide() {
      return shape === WIDE;
    },
    /** How far down the page the parts go, in units. */
    get marks() {
      return marks;
    },
    get asked() {
      return asked;
    },
    fit,
    setAnswer,

    /** Writes `question` in the box, a letter at a time from `from`, for the bubble it goes to. */
    write(question: string, from: number, each: number) {
      const bank = 1 - asked;
      const box = things[BOX]!;
      const body = things[FIRST + bank]!;
      body.alpha = 0;
      const em = shape.label * unit * 1.12;
      const { width } = set(ASKED[bank]!, QUESTION, question, {
        body: BOX,
        em,
        tone: INK,
        left: -box.half[0] + 26 * unit,
        top: -em * 0.61,
        born: (k) => from + k * each,
      });
      return { width, bank };
    },

    /** Sends what the box holds: its letters go up into a bubble, and the old question goes. */
    send(question: string) {
      asked = 1 - asked;
      const body = things[FIRST + asked]!;
      setQuestion(asked, question);
      const box = things[BOX]!;
      body.rest = [box.rest[0] - box.half[0] + body.half[0], box.rest[1]];
      body.shown = 0;
      body.alpha = 1;
      body.off = [0, 0];
      body.pace = [0, 0];
      body.angle = -0.05;
      body.haste = 7;
    },

    /** Whether a point of the page, in pixels, is on body `index` as it is drawn. */
    covers(index: number, [x, y]: readonly [number, number]) {
      const { at, shift, half, alpha } = staging[index]!;
      const [right, down] = [x - at.x - shift.x, y - at.y - shift.y];
      return alpha > 0.5 && Math.abs(right) < half.x && Math.abs(down) < half.y;
    },

    /** Hides the answer's bubble until the next answer opens it. */
    hide() {
      const card = things[ANSWER]!;
      card.alpha = card.shown = 0;
    },

    /** Moves the last question and answer up and off the page. */
    scroll() {
      const by = size[1]! * 0.3;
      for (const index of [ANSWER, FIRST + asked]) {
        const body = things[index]!;
        body.goal[1] -= by;
        body.haste = 2.5;
        body.alpha = 0;
      }
    },

    /** Brings the answer's empty bubble to its place. */
    open() {
      const card = things[ANSWER]!;
      jump(ANSWER);
      card.tucked = card.tuck = 0;
      card.shown = 0;
      card.alpha = 1;
      card.haste = 9;
      card.off = [0, 26 * unit];
    },

    /** Moves the bodies, and uploads them and any letters written since the last frame. */
    update(dt: number, glow: d.v4f) {
      const steps = Math.max(1, Math.ceil(dt / 0.009));
      const h = dt / steps;
      const box = things[BOX]!;
      things.forEach((body, i) => {
        const before = [body.rest[0] + body.off[0], body.rest[1] + body.off[1]];
        const ease = 1 - Math.exp(-dt * body.haste);
        for (const n of [0, 1] as const) {
          body.rest[n] += (body.goal[n] - body.rest[n]) * ease;
          for (let k = 0; k < steps; k++) {
            body.pace[n] -= (body.off[n] * STIFF + body.pace[n] * DAMP) * h;
            body.off[n] += body.pace[n] * h;
          }
        }
        for (let k = 0; k < steps; k++) {
          body.spin -= (body.angle * STIFF * 0.8 + body.spin * DAMP * 0.75) * h;
          body.angle += body.spin * h;
        }
        // The button and the caret are parts of the box
        if (i === GO || i === CURSOR) {
          const aside = body.rest[0] - box.rest[0];
          body.off = [box.off[0], box.off[1] + aside * Math.sin(box.angle)];
          body.angle = box.angle;
        }
        body.shown += (body.alpha - body.shown) * (1 - Math.exp(-dt * 9));
        const row = staging[i]!;
        const x = body.rest[0] + body.off[0];
        const y = body.rest[1] + body.off[1];
        row.at.x = x;
        row.at.y = y;
        row.going.x = dt > 0 ? (x - before[0]!) / dt : 0;
        row.going.y = dt > 0 ? (y - before[1]!) / dt : 0;
        row.turn.x = Math.cos(body.angle);
        row.turn.y = Math.sin(body.angle);
        row.angle = body.angle;
        body.tucked += (body.tuck - body.tucked) * (1 - Math.exp(-dt * 7));
        const less = [
          (body.half[0] - note[0]) * body.tucked,
          (body.half[1] - note[1]) * body.tucked,
        ] as const;
        row.half.x = body.half[0] - less[0];
        row.half.y = body.half[1] - less[1];
        row.shift.x = -less[0];
        row.shift.y = -less[1];
        row.radius = Math.min(body.radius, row.half.y);
        row.alpha = body.shown;
        const own = i === FIRST || i === SECOND || i === GO || i === CURSOR;
        row.fill = own ? glow : body.fill;
        row.edge = body.edge;
        row.lift = body.lift;
        row.mark = body.mark;
      });
      bodies.write(staging);
      if (dirty) rows.letters.write(bytes);
      dirty = false;
    },
  };
}

export type Chat = ReturnType<typeof createChat>;

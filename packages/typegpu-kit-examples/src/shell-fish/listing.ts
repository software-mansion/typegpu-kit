// Sets the terminal's text in the tank: flat on the glass at first, then rows that sway like ropes,
// each at a depth of its own, and part where something large swims through

import { BLOCK, glyphOf } from './font.ts';
import type { Letters } from './letters.ts';
import { linear } from './species.ts';
import { EYE } from './stage.ts';
import type { Swimmer } from './swimmer.ts';
import { leads } from './tank.ts';
import { PROMPT, type FileKey, type Terminal } from './terminal.ts';

type Rgb = readonly [number, number, number];
const rgb = (hex: string): Rgb => {
  const { x, y, z } = linear(hex);
  return [x, y, z];
};
const TEXT = rgb('#f4e9d2');
const QUIET = rgb('#b0a4c4');
const PATH = rgb('#ffb48a');
const ALARM = rgb('#ff7a66');

/** Rows of text, and the height of a letter's cell as a share of a row. */
const ROWS = 13;
const LEAD = 1.93 / ROWS;
const CELL = 0.104;
/** Letters in a full row, and in one without mode and date, for a narrow window. */
const FULL = 44;
const NARROW = 17;

const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
};
const sizeOf = (megabytes: number) =>
  megabytes >= 1000 ? `${(megabytes / 1000).toFixed(1)}G` : `${megabytes}M`;

const layout = (aspect: number) => {
  const narrow = (aspect * 2 * 0.94) / FULL < 0.03;
  const length = narrow ? NARROW : FULL;
  const height = Math.min(CELL, ((aspect * 2 * 0.93) / length) * 2);
  return { narrow, height, width: height / 2, left: -aspect + (narrow ? 0.05 : 0.085) };
};

export interface Room {
  /** Half the glass's width over half its height. */
  aspect: number;
  time: number;
  wake: number;
  /** Height of the water on the glass. */
  level: number;
  eye: { x: number; y: number };
}

/** Where a row was drawn on the glass: its left and right ends and its height. */
interface Strip {
  left: number;
  right: number;
  y: number;
}

export function createListing(terminal: Terminal, letters: Letters) {
  const keys = Object.keys(terminal.files) as FileKey[];
  const strips = new Map<FileKey, Strip>(keys.map((key) => [key, { left: 0, right: 0, y: 9 }]));
  /** How far each file's row has fallen since it was removed, and its name has left for its fish. */
  const fallen = new Map<FileKey, number>(keys.map((key) => [key, 0]));
  const at = { x: 0, y: 0, z: 0, turn: 0 };
  /** How far the rows are dimmed for a hunt, 0 to 1. */
  let dimmed = 0;
  let cursor = { x: 0, y: 0, z: 0 };

  /** Rest of the letter in `row` and `column`, moved by the water. */
  const float = (room: Room, row: number, column: number, swimmers: readonly Swimmer[]) => {
    const { width, left } = layout(room.aspect);
    const { time } = room;
    const x = left + (column + 0.5) * width;
    const y = 0.965 - (row + 0.5) * LEAD;
    // A row floats once the water has reached it
    const wake = smooth(-0.04, 0.42, room.level - y);
    const deep = 0.42 + 0.27 * Math.sin(row * 0.46 + 0.6);
    const wave = time * 1.35 - column * 0.15 + row * 0.8;
    const slow = time * 0.62 + row * 1.7;
    at.x = x + wake * (Math.sin(slow) * 0.075 + Math.sin(time * 1.1 + row * 0.9) * 0.02);
    at.y = y + wake * (Math.sin(wave) * 0.03 + Math.sin(slow * 0.7) * 0.02);
    at.z = wake * (deep + Math.sin(slow * 0.8 + column * 0.05) * 0.16);
    at.turn = wake * Math.cos(wave) * -0.16;
    for (const { card, kind } of swimmers) {
      if (kind.size < 0.4 || card.shown < 0.1) continue;
      const [dx, dy] = [at.x - card.origin.x, at.y - card.origin.y];
      const near = Math.exp(
        -(dx * dx) / (card.size * card.size * 0.9) - (dy * dy) / (card.size * card.size * 0.2),
      );
      const push = near * wake * 0.13 * Math.exp(-((at.z - card.origin.z) ** 2) * 2);
      at.y += push * Math.sign(dy + 1e-4) * Math.min(1, Math.abs(dy) * 9);
      at.turn += push * Math.sin(dx * 5) * 1.4;
    }
    return at;
  };

  return {
    strips,
    /** Where the cursor would stand after the command, in the tank. */
    get cursor() {
      return cursor;
    },
    /** Height of the prompt's row, and of a file's in the flat listing. */
    prompt: 0.965 - (ROWS - 0.5) * LEAD,
    heightOf: (key: FileKey) => 0.965 - (keys.indexOf(key) + 2.5) * LEAD,
    reset() {
      for (const key of keys) fallen.set(key, 0);
    },

    /** The file whose row is under a point of the glass. */
    rowAt(x: number, y: number): FileKey | undefined {
      return keys.find((key) => {
        const { left, right, y: middle } = strips.get(key)!;
        return terminal.files[key].present && x > left && x < right && Math.abs(y - middle) < 0.05;
      });
    },

    /** Adds every letter. `hover` is lit, and a file's name goes with its swimmer. */
    place(
      room: Room,
      dt: number,
      swimmers: readonly Swimmer[],
      options: {
        hover: FileKey | undefined;
        cursor: { x: number; y: number; z: number } | null;
        /** The file being hunted, whose row stays bright beside the hunter's. */
        hunted: FileKey | undefined;
      },
    ) {
      dimmed += ((options.hunted ? 1 : 0) - dimmed) * (1 - Math.exp(-dt * 5));
      let dim = 1;
      const { narrow, height } = layout(room.aspect);
      const line = (row: number, column: number, text: string, color: Rgb, alpha = 1, fall = 0) => {
        for (let i = 0; i < text.length; i++) {
          const glyph = glyphOf(text[i]!);
          if (glyph === 0) continue;
          const { x, y, z, turn } = float(room, row, column + i, swimmers);
          const drop = fall * fall * (0.6 + 0.7 * ((i * 0.618) % 1));
          letters.add({
            glyph,
            x,
            y: y - drop,
            z,
            size: height,
            color,
            alpha: alpha * dim * (1 - fall),
            turn: turn + fall * ((i * 1.7) % 2) - fall,
            weight: 1.08,
            haze: 0.8,
          });
        }
      };

      dim = (1 - 0.2 * room.wake) * (1 - 0.6 * dimmed);
      line(0, 0, PROMPT, PATH);
      line(0, PROMPT.length, 'ls -la', TEXT);
      const all = keys.reduce((sum, key) => {
        const { present, size } = terminal.files[key];
        return sum + (present ? size : 0);
      }, 0);
      const { answer } = terminal;
      line(1, 0, answer || `total ${sizeOf(all)}`, answer ? ALARM : QUIET);

      keys.forEach((key, i) => {
        const row = i + 2;
        const each = terminal.files[key];
        const fall = Math.min(1, Math.max(0, fallen.get(key)! + (each.present ? -dt : dt) * 1.1));
        fallen.set(key, fall);
        const followed = options.hunted && (options.hunted === key || key === 'tuna');
        dim = followed ? 1 : (1 - 0.2 * room.wake) * (1 - 0.6 * dimmed);
        const lit = options.hover === key;
        const quiet = lit ? TEXT : QUIET;
        let column = 0;
        if (!narrow) {
          line(row, 0, each.mode, quiet, lit ? 1 : 0.8, fall);
          column = 11;
        }
        line(row, column, sizeOf(each.size).padStart(5), TEXT, 1, fall);
        column += 6;
        if (!narrow) {
          line(row, column, each.date, quiet, lit ? 1 : 0.8, fall);
          column += 13;
        }
        // The name's letters fly from the row to the swimmer's side
        const swimmer = swimmers.find((other) => other.file === key && leads(other));
        const flown = swimmer ? smooth(0, 1, swimmer.named) : 0;
        line(row, column, each.name, each.color, 1 - flown * 0.55, fall);
        if (swimmer && flown > 0 && flown < 1) {
          const { origin, right, up, name, grid } = swimmer.card;
          for (let c = 0; c < each.name.length; c++) {
            const from = float(room, row, column + c, swimmers);
            const large = name.y >>> 8;
            const across = name.z + (c + 0.5) * large - grid.x / 2;
            const down = name.w + 0.5 * large - grid.y / 2;
            const t = smooth(0, 1, Math.min(1, Math.max(0, flown * 1.5 - (c * 0.5) / 10)));
            const mix = (a: number, b: number) => a + (b - a) * t;
            const cell = Math.hypot(up.x, up.y) * large;
            letters.add({
              glyph: glyphOf(each.name[c]!),
              x: mix(from.x, origin.x + right.x * across - up.x * down),
              y: mix(from.y, origin.y + right.y * across - up.y * down) + Math.sin(t * 3.14) * 0.1,
              z: mix(from.z, origin.z - 0.02),
              size: mix(height, cell),
              color: each.color,
              weight: 1.15,
              haze: 0.4,
            });
          }
        }
        const strip = strips.get(key)!;
        const start = float(room, row, 0, swimmers);
        const startScale = EYE / (EYE + start.z);
        strip.left = room.eye.x + (start.x - room.eye.x) * startScale - height * 0.5;
        const end = float(room, row, column + each.name.length, swimmers);
        const scale = EYE / (EYE + end.z);
        strip.right = room.eye.x + (end.x - room.eye.x) * scale + height * 0.5;
        const middle = float(room, row, column, swimmers);
        strip.y = room.eye.y + (middle.y - room.eye.y) * (EYE / (EYE + middle.z));
      });

      // The prompt stays on the glass
      const calm = { ...room, level: -9 };
      const row = ROWS - 1;
      const say = (text: string, column: number, color: Rgb) => {
        for (let i = 0; i < text.length; i++) {
          const { x, y } = float(calm, row, column + i, []);
          const glyph = glyphOf(text[i]!);
          letters.add({ glyph, x, y, z: 0, size: height, color, weight: 1.15, haze: 0 });
        }
      };
      say(PROMPT, 0, PATH);
      say(terminal.command, PROMPT.length, TEXT);
      const place = float(calm, row, PROMPT.length + terminal.command.length, []);
      cursor = { x: place.x, y: place.y, z: 0 };
      const { x, y, z } = options.cursor ?? cursor;
      const blink = options.cursor || terminal.busy || room.time % 1.06 < 0.62;
      if (blink) letters.add({ glyph: BLOCK, x, y, z, size: height, color: PATH, haze: 0 });
    },
  };
}
export type Listing = ReturnType<typeof createListing>;

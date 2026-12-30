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
const GAIN = rgb('#ffe873');

/** How a text is set. */
interface Look {
  readonly color: Rgb;
  readonly alpha?: number;
  /** How far it has fallen off its row, 0 to 1. */
  readonly fall?: number;
  readonly scale?: number;
}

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
  return { narrow, length, height, width: height / 2, left: -aspect + (narrow ? 0.05 : 0.085) };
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

/** Points of a row as it was drawn on the glass, from its left end to its right. */
type Strip = { x: number; y: number }[];
/** Parts between the points of a strip. */
const PARTS = 6;

export function createListing(terminal: Terminal, letters: Letters) {
  const keys = Object.keys(terminal.files) as FileKey[];
  const strips = new Map<FileKey, Strip>(
    keys.map((key) => [key, Array.from({ length: PARTS + 1 }, () => ({ x: 0, y: 9 }))]),
  );
  /** How far each file's row has fallen since it was removed, and its name has left for its fish. */
  const fallen = new Map<FileKey, number>(keys.map((key) => [key, 0]));
  const at = { x: 0, y: 0, z: 0, turn: 0 };
  /** How far each row has shed its mode and date and closed up, once the window is full. */
  const shed = new Map<FileKey, number>(keys.map((key) => [key, 0]));
  /** Seconds since the window filled. */
  let awake = 0;
  /** How far the rows are dimmed for a hunt, 0 to 1. */
  let dimmed = 0;
  let grid = layout(1);
  let cursor = { x: 0, y: 0, z: 0 };

  /** Rest of the letter in `row` and `column`, moved by the water. */
  const float = (room: Room, row: number, column: number, swimmers: readonly Swimmer[]) => {
    const { width, left } = grid;
    const { time } = room;
    const x = left + (column + 0.5) * width;
    const y = 0.965 - (row + 0.5) * LEAD;
    // A row floats once the water has reached it
    const wake = smooth(-0.04, 0.42, room.level - y);
    const sway = wake * Math.min(1, room.aspect * 0.8);
    const deep = 0.42 + 0.27 * Math.sin(row * 0.46 + 0.6);
    const wave = time * 1.35 - column * 0.15 + row * 0.8;
    const slow = time * 0.62 + row * 1.7;
    at.x = x + sway * (Math.sin(slow) * 0.075 + Math.sin(time * 1.1 + row * 0.9) * 0.02);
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
    /** Where the cursor would stand after the command, in the tank. */
    get cursor() {
      return cursor;
    },
    /** Height of the prompt's row, and of a file's in the flat listing. */
    prompt: 0.965 - (ROWS - 0.5) * LEAD,
    heightOf: (key: FileKey) => 0.965 - (keys.indexOf(key) + 2.5) * LEAD,
    reset() {
      for (const key of keys) {
        fallen.set(key, 0);
        shed.set(key, 0);
      }
    },

    /** The file whose row is under a point of the glass. */
    rowAt(x: number, y: number): FileKey | undefined {
      return keys.find((key) => {
        if (!terminal.files[key].present) return false;
        const strip = strips.get(key)!;
        const next = strip.findIndex((point) => point.x > x);
        if (next <= 0) return false;
        const [a, b] = [strip[next - 1]!, strip[next]!];
        return Math.abs(y - a.y - ((b.y - a.y) * (x - a.x)) / (b.x - a.x)) < 0.055;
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
        /** Whether the rows step back for what happens in the water. */
        dim: boolean;
        /** How lately the tuna has grown, 0 to 1. */
        fresh: number;
        /** Rows printed so far, from the top. */
        rows: number;
      },
    ) {
      dimmed += ((options.dim ? 1 : 0) - dimmed) * (1 - Math.exp(-dt * 5));
      awake = room.wake === 1 ? awake + dt : 0;
      let dim = 1;
      grid = layout(room.aspect);
      const { narrow, height, length } = grid;
      /** Adds a text to a row, `scale` times as large as the rest. */
      const line = (
        row: number,
        column: number,
        text: string,
        { color, alpha = 1, fall = 0, scale = 1 }: Look,
      ) => {
        if (row >= options.rows || fall >= 1) return;
        for (let i = 0; i < text.length; i++) {
          const glyph = glyphOf(text[i]!);
          if (glyph === 0) continue;
          const { x, y, z, turn } = float(room, row, column + i * scale, swimmers);
          const drop = fall * fall * (0.6 + 0.7 * ((i * 0.618) % 1));
          letters.add({
            glyph,
            x,
            y: y - drop,
            z,
            size: height * scale,
            color,
            alpha: alpha * dim * (1 - fall),
            turn: turn + fall * ((i * 1.7) % 2) - fall,
            weight: 1.08,
            haze: 0.8,
          });
        }
      };

      dim = (1 - 0.2 * room.wake) * (1 - 0.6 * dimmed);
      line(0, 0, PROMPT, { color: PATH });
      line(0, PROMPT.length, 'ls -la', { color: TEXT });
      // Unzipped, the puffer takes a hundred times its room
      const swollen = 1 + 99 * swimmers.find(({ file }) => file === 'puffer')!.card.puff;
      const weigh = (key: FileKey) =>
        terminal.files[key].size * (key === 'puffer' && swollen > 1.5 ? swollen : 1);
      const all = keys.reduce(
        (sum, key) => sum + (terminal.files[key].present ? weigh(key) : 0),
        0,
      );
      line(1, 0, `total ${sizeOf(all)}`, { color: QUIET });

      keys.forEach((key, i) => {
        const row = i + 2;
        const each = terminal.files[key];
        const fall = Math.min(1, Math.max(0, fallen.get(key)! + (each.present ? -dt : dt) * 1.1));
        fallen.set(key, fall);
        const burst = key === 'puffer' && swollen > 1.5;
        const followed = burst || (options.hunted && (options.hunted === key || key === 'tuna'));
        const lit = options.hover === key;
        const quieter = narrow ? 0.5 : 0.3;
        dim = followed || lit ? 1 : (1 - quieter * room.wake) * (1 - 0.6 * dimmed);
        const swimmer = swimmers.find((other) => other.file === key && leads(other));
        const flown = swimmer ? smooth(0, 1, swimmer.named) : 0;

        // Mode and date have nothing to say in the water: they sink, and the rest closes up
        const loose = awake > (keys.length - i) * 0.07;
        const sunk = Math.min(1, shed.get(key)! + (loose ? dt * 0.9 : 0));
        shed.set(key, sunk);
        if (!narrow) {
          const quiet = {
            color: lit ? TEXT : QUIET,
            alpha: lit ? 1 : 0.8,
            fall: Math.max(fall, smooth(0, 0.7, sunk)),
          };
          line(row, 0, each.mode, quiet);
          line(row, 17, each.date, quiet);
        }
        const open = narrow ? 0 : 1 - smooth(0.3, 1, sunk);
        // Every bite shows in the tuna's size, and every swelling in the puffer's
        const grown = burst ? 1 : key === 'tuna' ? options.fresh : 0;
        const size = sizeOf(Math.round(weigh(key)));
        const scale = 1 + grown * 0.45;
        const color = grown > 0 || lit ? GAIN : TEXT;
        line(row, 4 + 11 * open - (size.length - 1) * scale, size, { color, fall, scale });
        const column = 6 + 24 * open;
        // The name's letters fly from the row to the swimmer's side
        const alpha = lit ? 1 : 1 - flown * 0.55;
        line(row, column, each.name, { color: lit ? TEXT : each.color, alpha, fall });
        if (swimmer && flown > 0 && flown < 1) {
          const { origin, right, up, name, grid: cells } = swimmer.card;
          for (let c = 0; c < each.name.length; c++) {
            const from = float(room, row, column + c, swimmers);
            const large = name.y >>> 8;
            const across = name.z + (c + 0.5) * large - cells.x / 2;
            const down = name.w + 0.5 * large - cells.y / 2;
            // The last letters leave first, so the name stays in order on its way right
            const behind = (each.name.length - 1 - c) * 0.05;
            const t = smooth(0, 1, Math.min(1, Math.max(0, flown * 1.5 - behind)));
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
        const end = column + each.name.length + 1;
        strips.get(key)!.forEach((point, part) => {
          const { x, y, z } = float(room, row, (part / PARTS) * end - 1, swimmers);
          const near = EYE / (EYE + z);
          point.x = room.eye.x + (x - room.eye.x) * near;
          point.y = room.eye.y + (y - room.eye.y) * near;
        });
      });

      // The prompt stays on the glass, and shrinks for a command longer than the window
      const calm = { ...room, level: -9 };
      const row = ROWS - 1;
      const { answer, command } = terminal;
      const longest = answer ? answer.length : PROMPT.length + terminal.length;
      const scale = Math.min(1, length / (longest + 1));
      const say = (text: string, column: number, color: Rgb) => {
        for (let i = 0; i < text.length; i++) {
          const { x, y } = float(calm, row, (column + i) * scale, []);
          const glyph = glyphOf(text[i]!);
          letters.add({ glyph, x, y, z: 0, size: height * scale, color, weight: 1.15, haze: 0 });
        }
      };
      if (answer) {
        say(answer, 0, answer.startsWith('HEAD') ? TEXT : ALARM);
      } else {
        say(PROMPT, 0, PATH);
        say(command, PROMPT.length, TEXT);
      }
      const typed = answer ? answer.length : PROMPT.length + command.length;
      const place = float(calm, row, typed * scale, []);
      cursor = { x: place.x, y: place.y, z: 0 };
      const { x, y, z } = options.cursor ?? cursor;
      // It blinks in a hurry while the crab has it
      const lit =
        terminal.busy || room.time % (options.cursor ? 0.44 : 1.06) < (options.cursor ? 0.3 : 0.62);
      const size = height * scale * (options.cursor ? 1.5 : 1);
      if (lit) letters.add({ glyph: BLOCK, x, y, z, size, color: PATH, haze: 0 });
    },
  };
}
export type Listing = ReturnType<typeof createListing>;

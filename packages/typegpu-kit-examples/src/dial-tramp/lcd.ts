// The display's picture: rows of on and off pixels, a small font and the callers' faces

export const LCD = { columns: 104, rows: 31 };
const WORDS = 4;

/** Columns of each character, five to one, with the top row in the lowest bit. */
const FONT: Readonly<Record<string, string>> = {
  '!': '00005F0000',
  '#': '147F147F14',
  '*': '14083E0814',
  '-': '0808080808',
  '.': '0000606000',
  '?': '0201590906',
  '0': '3E5149453E',
  '1': '00427F4000',
  '2': '7249494946',
  '3': '2141494D33',
  '4': '1814127F10',
  '5': '2745454539',
  '6': '3C4A494931',
  '7': '4121110907',
  '8': '3649494936',
  '9': '464949291E',
  A: '7C1211127C',
  B: '7F49494936',
  C: '3E41414122',
  D: '7F4141413E',
  E: '7F49494941',
  F: '7F09090901',
  G: '3E41415173',
  H: '7F0808087F',
  I: '00417F4100',
  J: '2040413F01',
  K: '7F08142241',
  L: '7F40404040',
  M: '7F021C027F',
  N: '7F0408107F',
  O: '3E4141413E',
  P: '7F09090906',
  Q: '3E4151215E',
  R: '7F09192946',
  S: '2649494932',
  T: '03017F0103',
  U: '3F4040403F',
  V: '1F2040201F',
  W: '3F4038403F',
  X: '6314081463',
  Y: '0304780403',
  Z: '6159494D43',
};

export type Caller = 'sheep' | 'ghost' | 'alien' | 'cat' | 'heart';

export interface Lcd {
  /** Four words of 32 pixels a row, the leftmost in the lowest bit. */
  readonly bits: Uint32Array;
  clear(): void;
  dot(x: number, y: number, on?: boolean): void;
  box(x: number, y: number, w: number, h: number, on?: boolean): void;
  disc(x: number, y: number, rx: number, ry: number, on?: boolean): void;
  /** Writes `text` from `x`, `y`, each pixel of a letter `sx` × `sy`, and returns its end. */
  write(text: string, x: number, y: number, sx?: number, sy?: number): number;
  /** Draws a speaker, struck through or not, with its corner at `x`, `y`. */
  muted(x: number, y: number, struck: boolean): void;
  /** Draws a caller about `x`, `y`, with the mouth open from 0 to 1. */
  face(who: Caller, x: number, y: number, mouth: number, blink: boolean): void;
}

export const widthOf = (text: string, sx = 1) => (text.length * 6 - 1) * sx;

export function createLcd(): Lcd {
  const bits = new Uint32Array(LCD.rows * WORDS);

  const dot = (x: number, y: number, on = true) => {
    if (x < 0 || y < 0 || x >= LCD.columns || y >= LCD.rows) return;
    const word = y * WORDS + (x >> 5);
    const bit = 1 << (x & 31);
    bits[word] = on ? bits[word]! | bit : bits[word]! & ~bit;
  };
  const box = (x: number, y: number, w: number, h: number, on = true) => {
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) dot(x + i, y + j, on);
  };
  const disc = (x: number, y: number, rx: number, ry: number, on = true) => {
    for (let j = Math.floor(y - ry); j <= y + ry; j++) {
      for (let i = Math.floor(x - rx); i <= x + rx; i++) {
        if (((i - x) / rx) ** 2 + ((j - y) / ry) ** 2 <= 1) dot(i, j, on);
      }
    }
  };

  const write = (text: string, x: number, y: number, sx = 1, sy = sx) => {
    for (const letter of text) {
      const columns = FONT[letter] ?? '0000000000';
      for (let i = 0; i < 5; i++) {
        const column = parseInt(columns.slice(i * 2, i * 2 + 2), 16);
        for (let j = 0; j < 7; j++) if ((column >> j) & 1) box(x + i * sx, y + j * sy, sx, sy);
      }
      x += 6 * sx;
    }
    return x - sx;
  };

  /** Two eyes of `r`, shut to a line while it blinks. */
  const eyes = (x: number, y: number, apart: number, r: number, blink: boolean, on = true) => {
    for (const side of [-apart, apart]) {
      if (blink) box(x + side - r, y, r * 2 + 1, 1, on);
      else disc(x + side, y, r, r, on);
    }
  };

  const faces: Record<Caller, (x: number, y: number, mouth: number, blink: boolean) => void> = {
    sheep(x, y, mouth, blink) {
      // Seen from the side: a cloud of wool on four legs, with a dark head that bleats
      const wool = (grow: number, on: boolean) => {
        for (let k = 0; k < 9; k++) {
          const angle = ((k + 0.5) / 9) * Math.PI * 2;
          disc(x + 4 + Math.cos(angle) * 8, y - 1 + Math.sin(angle) * 4.6, 4 + grow, 4 + grow, on);
        }
      };
      for (const leg of [-4, 0, 7, 11]) box(x + leg, y + 7, 2, 7);
      wool(1, true);
      wool(0, false);
      disc(x + 4, y - 1, 7, 4, false);
      const lift = Math.round(mouth * 2);
      const top = y - 5 - lift;
      disc(x - 9, top, 5.6, 6.6, false);
      disc(x - 9, top, 4.5, 5.6);
      // The jaw drops away from the snout
      box(x - 16, top + 1, 7, 3);
      if (mouth > 0.2) box(x - 15, top + 4 + lift, 7, 2);
      disc(x - 4, top - 3, 3.4, 1.6);
      disc(x - 10, top - 6, 3.4, 2, false);
      if (blink) box(x - 11, top - 1, 3, 1, false);
      else box(x - 11, top - 2, 2, 2, false);
    },
    ghost(x, y, mouth, blink) {
      disc(x, y - 3, 11, 12);
      box(x - 11, y - 3, 23, 14);
      for (let k = -1; k <= 1; k++) disc(x + k * 8, y + 12, 2.4, 3.4, false);
      eyes(x, y - 4, 4, 2.4, blink, false);
      disc(x, y + 4, 1.6 + mouth * 1.4, 0.8 + mouth * 3.4, false);
    },
    alien(x, y, mouth, blink) {
      disc(x, y - 3, 12, 11);
      disc(x, y + 6, 6.4, 7);
      for (const side of [-1, 1]) {
        if (blink) box(x + side * 5 - 3, y - 1, 7, 1, false);
        else disc(x + side * 5, y - 1, 3.4, 4.4, false);
        box(x + side * 7, y - 17, 1, 4);
        disc(x + side * 7, y - 17, 1.5, 1.5);
      }
      disc(x, y + 8, 1.4 + mouth * 1.6, 0.5 + mouth * 1.8, false);
    },
    heart(x, y, mouth, blink) {
      // It beats with each word
      const beat = 1 + mouth * 0.1;
      for (let v = -14; v <= 14; v++) {
        for (let u = -16; u <= 16; u++) {
          const a = u / (12.5 * beat);
          const b = -(v - 1) / (12 * beat);
          const c = a * a + b * b - 1;
          if (c * c * c - a * a * b * b * b < 0) dot(x + u, y + v);
        }
      }
      eyes(x, y - 4, 5, 1.8, blink, false);
      for (let u = -4; u <= 4; u++) {
        const lip = y + 4 - Math.round((u * u) / 7);
        box(
          x + u,
          lip - Math.round((1 - Math.abs(u) / 5) * mouth * 2),
          1,
          1 + Math.round(mouth * 3),
          false,
        );
      }
    },
    cat(x, y, mouth, blink) {
      for (const side of [-1, 1]) {
        for (let k = 0; k < 9; k++) box(x + side * 8 - (k >> 1), y - 15 + k, (k >> 1) * 2 + 1, 1);
      }
      disc(x, y, 13, 11);
      eyes(x, y - 2, 5, 2.4, blink, false);
      box(x - 1, y + 2, 3, 1, false);
      disc(x, y + 5.6, 1.4 + mouth * 1.8, 0.6 + mouth * 2.4, false);
      for (const side of [-1, 1]) {
        for (const lift of [1, 4]) box(x + (side < 0 ? -18 : 12), y + lift, 7, 1);
      }
    },
  };

  /** A speaker, struck through or not. */
  const muted = (x: number, y: number, struck: boolean) => {
    box(x, y + 2, 2, 4);
    for (let k = 0; k < 4; k++) box(x + 2 + k, y + 2 - Math.min(k, 2), 1, 4 + Math.min(k, 2) * 2);
    if (!struck) return;
    for (let k = 0; k < 5; k++) {
      dot(x + 8 + k, y + 2 + k);
      dot(x + 12 - k, y + 2 + k);
    }
  };

  return {
    bits,
    clear: () => void bits.fill(0),
    dot,
    box,
    disc,
    write,
    muted,
    face: (who, x, y, mouth, blink) => faces[who](x, y, mouth, blink),
  };
}

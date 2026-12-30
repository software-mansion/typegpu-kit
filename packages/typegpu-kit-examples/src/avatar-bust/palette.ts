// The inks the wall can be printed in, as display values

type Rgb = readonly [number, number, number];

export interface Palette {
  readonly ink: Rgb;
  readonly marble: Rgb;
  readonly wall: Rgb;
  /** Inks of the names on the wall, and of the small type. */
  readonly type: Rgb;
  readonly soft: Rgb;
  /** The cursor, a hovered ring and whoever is busy. */
  readonly accent: Rgb;
  /** Whoever is there. */
  readonly present: Rgb;
}

const hex = (code: number): Rgb => [
  ((code >> 16) & 255) / 255,
  ((code >> 8) & 255) / 255,
  (code & 255) / 255,
];

export const INKS = {
  /** Aubergine on limestone. */
  limestone: {
    ink: hex(0x241c29),
    marble: hex(0xfffaf0),
    wall: hex(0xf0e6d2),
    type: hex(0x241c29),
    soft: hex(0x857a78),
    accent: hex(0xf04430),
    present: hex(0x2f8f6b),
  },
  /** A gallery after closing. */
  midnight: {
    ink: hex(0x10131f),
    marble: hex(0xf6ead2),
    wall: hex(0x1d2338),
    type: hex(0xf6ead2),
    soft: hex(0x8a92ad),
    accent: hex(0xff5a3c),
    present: hex(0x4fc79a),
  },
  /** A painted wall under ash. */
  pompeii: {
    ink: hex(0x2a0f12),
    marble: hex(0xfbeeda),
    wall: hex(0xb8402f),
    type: hex(0xfbeeda),
    soft: hex(0xf3c9ae),
    accent: hex(0xf6c445),
    present: hex(0x8fd6ae),
  },
  /** Blue and off-white, as a cheap flyer. */
  riso: {
    ink: hex(0x1f3fbf),
    marble: hex(0xfffdf4),
    wall: hex(0xf6d9d2),
    type: hex(0x1f3fbf),
    soft: hex(0x7a77a8),
    accent: hex(0xff4d5e),
    present: hex(0x1f9e7a),
  },
} satisfies Record<string, Palette>;
export type Inks = keyof typeof INKS;

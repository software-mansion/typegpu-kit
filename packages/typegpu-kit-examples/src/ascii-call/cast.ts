// Who is on the call: their inks, their framing and what they have to say

import { d } from 'typegpu';
import { bubbles, snow, still, type Air } from './air.ts';
import { CANDIDATES, indexOf } from './alphabet.ts';
import { fern } from './fern.ts';
import { goose } from './goose.ts';
import { guest } from './guest.ts';
import { octopus } from './octopus.ts';
import { snail } from './snail.ts';
import type { Inks, Sculpt } from './stage.ts';
import { yeti } from './yeti.ts';

export type Rgb = readonly [number, number, number];
const hex = (code: number): Rgb => [
  ((code >> 16) & 255) / 255,
  ((code >> 8) & 255) / 255,
  (code & 255) / 255,
];

export const GERDA = 0;
export const BO = 1;
export const OLIVE = 2;
export const FERN = 3;
export const SOL = 4;
export const YOU = 5;

/** The page and its type. */
export const PAGE = {
  back: hex(0x0f0e14),
  type: hex(0xf6f1e6),
  soft: hex(0x8d8a99),
  alarm: hex(0xff4a36),
  live: hex(0x5ff08a),
};

export interface Member {
  readonly name: string;
  /** What the app says of it, after its name. */
  readonly status: string;
  readonly paper: Rgb;
  /** Body, accent, eye, pupil, extra, trim and the line round the eyes. */
  readonly inks: Inks;
  /** Whether glyphs are dark on light, standing for shade rather than light. */
  readonly dark: boolean;
  readonly sculpt: Sculpt;
  readonly air: Air;
  /** The character a flake of it is. */
  readonly flake: string;
  /** The middle of the picture, half its height and half the width it must show. */
  readonly frame: readonly [number, number, number, number];
  /** The same for a picture of the mouth alone. */
  readonly closeup?: readonly [number, number, number, number];
  /** Where the head turns, and the mouth from there, both as modelled. */
  readonly joint: readonly [number, number, number];
  readonly mouth: readonly [number, number, number];
  /** The head's turn at rest, in radians. */
  readonly rest: number;
  /** How far the head and eyes follow what they watch. */
  readonly turns: number;
  /** Seconds it takes the member to notice anything. */
  readonly late: number;
  /** A voice's pitch in hertz, and its speed in words a second. */
  readonly pitch: number;
  readonly pace: number;
  /** What it says when it gets the floor by a tap, in turn. */
  readonly replies: readonly string[];
}

const ink = (code: number) => d.vec3f(...hex(code));

export const CAST: readonly Member[] = [
  {
    name: 'Gerda',
    status: 'host',
    paper: hex(0x2233e6),
    inks: [
      ink(0xfffcf2),
      ink(0xff8a14),
      ink(0xffffff),
      ink(0x02031a),
      ink(0xff4d74),
      ink(0xffd22e),
      ink(0xff8a14),
    ],
    dark: false,
    sculpt: goose,
    air: still,
    flake: '.',
    frame: [0.3, 0.1, 1.56, 1.75],
    closeup: [0.8, 0.62, 1.06, 1.15],
    joint: [0.12, 0.42, 0],
    mouth: [0, -0.04, 0.9],
    rest: 0.92,
    turns: 0.75,
    late: 0,
    pitch: 240,
    pace: 2.6,
    replies: [
      'HONK!',
      'LET US TAKE THIS OFFLINE',
      'WHO INVITED THE SNAIL?',
      'I HAVE A HARD STOP AT POND',
    ],
  },
  {
    name: 'Bo',
    status: 'talking on mute',
    paper: hex(0xbfe6f7),
    inks: [
      ink(0x17296b),
      ink(0xd63a22),
      ink(0x17296b),
      ink(0x0a1240),
      ink(0x2b62d9),
      ink(0x17296b),
      ink(0x0a1240),
    ],
    dark: true,
    sculpt: yeti,
    air: snow,
    flake: '*',
    frame: [0, 0, 2, 2.3],
    joint: [0, -0.1, 0],
    mouth: [0, 0.2, 1],
    rest: 0,
    turns: 0.6,
    late: 0.1,
    pitch: 90,
    pace: 2.2,
    replies: ['ROAR!', 'CAN YOU HEAR ME NOW?', 'IT IS TOO WARM IN HERE'],
  },
  {
    name: 'Olive',
    status: '8 hands up',
    paper: hex(0xff5236),
    inks: [
      ink(0xfff0e2),
      ink(0xffc52e),
      ink(0xffffff),
      ink(0x4a0618),
      ink(0xffc52e),
      ink(0xffc52e),
      ink(0x7a0f2a),
    ],
    dark: false,
    sculpt: octopus,
    air: bubbles,
    flake: 'O',
    frame: [0, -0.12, 2.1, 2.2],
    joint: [0, -0.3, 0],
    mouth: [0, -0.12, 0.7],
    rest: 0,
    turns: 0.6,
    late: 0.05,
    pitch: 330,
    pace: 3,
    replies: ['I HAVE EIGHT QUESTIONS', 'QUICK ONE. WELL, EIGHT', 'PUTTING MY HANDS DOWN'],
  },
  {
    name: 'Fern',
    status: 'camera frozen',
    paper: hex(0x0b4536),
    inks: [
      ink(0xbdf55c),
      ink(0xff9d5e),
      ink(0xffffff),
      ink(0x05221a),
      ink(0xff7db4),
      ink(0xffffff),
      ink(0x05221a),
    ],
    dark: false,
    sculpt: fern,
    air: still,
    flake: '.',
    frame: [0, -0.1, 2, 1.7],
    joint: [0, -0.95, 0],
    mouth: [0, -0.3, 0.75],
    rest: 0.12,
    turns: 0,
    late: 0,
    pitch: 520,
    pace: 1.6,
    replies: ['I AM JUST A PLANT', 'NO UPDATES FROM ME'],
  },
  {
    name: 'Sol',
    status: '1.6 s behind',
    paper: hex(0xffc629),
    inks: [
      ink(0x5c2413),
      ink(0xc7301a),
      ink(0x5c2413),
      ink(0x32100a),
      ink(0xc7301a),
      ink(0x5c1010),
      ink(0x32100a),
    ],
    dark: true,
    sculpt: snail,
    air: still,
    flake: '.',
    frame: [-0.05, -0.42, 1.7, 1.85],
    joint: [0.72, -0.55, 0.45],
    mouth: [0, 0.02, 0.5],
    rest: 0.2,
    turns: 0.7,
    late: 1.6,
    pitch: 150,
    pace: 1.5,
    replies: ['GOOD MORNING EVERYONE', 'SORRY, GO AHEAD. NO, YOU', 'IS THIS MY SCREEN?'],
  },
  {
    name: 'You',
    status: '',
    paper: hex(0xcbb8ff),
    inks: [
      ink(0x35206e),
      ink(0xe22b62),
      ink(0x35206e),
      ink(0x190b40),
      ink(0x35206e),
      ink(0x35206e),
      ink(0x190b40),
    ],
    dark: true,
    sculpt: guest,
    air: still,
    flake: '.',
    frame: [0, -0.1, 1.6, 1.35],
    joint: [0, -0.35, 0],
    mouth: [0, 0.22, 0.75],
    rest: 0,
    turns: 0.7,
    late: 0,
    pitch: 190,
    pace: 2.6,
    replies: ['HELLO, IT IS ME', 'CAN ANYONE HEAR ME?', 'YOU ARE ALL ON MUTE!'],
  },
];

/** What the call opens with, and what it says to whoever comes back to it. */
export const OPENING = 'CAN YOU SEE ME?';
export const BACK = 'OH. YOU ARE BACK.';
/** What the host says to whoever is talking on mute: Bo, or you once your camera is on. */
export const mutedLine = (who: number) =>
  `${who === YOU ? 'HEY' : CAST[who]!.name.toUpperCase()}, YOU ARE ON MUTE`;

/** Words that blow everyone else away, and words that shake the page. */
export const ROARS = ['ROAR!', 'MUTE!'];
export const SHOUTS = [...ROARS, 'HONK!'];

/** What a muted member's words come out as. */
export const GRUMBLE = '#%&@! ?!* &%#! ~~~ @#$! *** ##! ';
export const MUTTER = '... , ... ; .. ,, ... : ';

/** What a shared screen is made of. */
export const SHARE = 'A SCREEN OF A SCREEN OF';

/** Every line said on the call, laid end to end for the matcher. */
export function createLines() {
  const places = new Map<
    string,
    { start: number; length: number; own: readonly [number, number] }
  >();
  const letters: number[] = [];
  let sealed = false;
  return {
    /** Every line's letters. No line can be added after this. */
    seal() {
      sealed = true;
      return letters;
    },
    /**
     * Where a line starts and how long it is, with a gap after it since it repeats. Its letters
     * without gaps follow, with their number in the length's upper 16 bits. `own` has a bit for
     * each candidate the line is spelled with.
     */
    place(line: string) {
      const known = places.get(line);
      if (known) return known;
      if (sealed) throw new Error(`Nobody was going to say "${line}".`);
      const spaced = `${line} `;
      const closed = line.replaceAll(' ', '');
      const length = spaced.length + (closed.length << 16);
      const own: [number, number] = [0, 0];
      for (const letter of new Set(closed)) {
        const at = CANDIDATES.indexOf(letter);
        if (at >= 0) own[at >> 5]! |= 1 << (at & 31);
      }
      const place = { start: letters.length, length, own: [own[0] >>> 0, own[1] >>> 0] as const };
      letters.push(...Array.from(spaced + closed, indexOf));
      places.set(line, place);
      return place;
    },
  };
}

import { srgbToLinear } from '@typegpu/color';
import { mulberry32 } from 'math/random';
import { d } from 'typegpu';
import { BIN } from './ground.ts';
import { COLUMNS } from './layout.ts';
import type { Dye } from './nylon.ts';

export const KINDS = ['page', 'folder', 'picture', 'zip', 'song', 'sheet', 'code'] as const;
export type Kind = (typeof KINDS)[number];

export interface Entry {
  readonly name: string;
  readonly kind: Kind;
  /** Weight, 1 for a page of text. */
  readonly mass: number;
  /** How large it is drawn once it is out of the window. */
  readonly bulk: number;
  /** Size of the canopy. */
  readonly size: number;
  /** Seconds it falls before its canopy leaves the pack. */
  readonly delay: number;
  readonly dye: d.InferInput<typeof Dye>;
  /** Where on the meadow it should land. */
  readonly target: readonly [number, number];
}

const hex = (code: number) =>
  srgbToLinear(d.vec3f((code >> 16) / 255, ((code >> 8) & 255) / 255, (code & 255) / 255));

const VERMILION = hex(0xf4401f);
const IVORY = hex(0xfff0d8);
const MARIGOLD = hex(0xffb11c);
const ROSE = hex(0xff5f7e);
const TEAL = hex(0x119d9b);
const COBALT = hex(0x2a54d8);
const PLUM = hex(0x8a2f86);
const LEAF = hex(0x6cab3a);
const SKY = hex(0x7ccbe8);

const dyes: [d.v3f, d.v3f, number][] = [
  [ROSE, IVORY, 0],
  [MARIGOLD, ROSE, 1],
  [TEAL, IVORY, 0],
  [ROSE, MARIGOLD, 2],
  [COBALT, IVORY, 1],
  [IVORY, PLUM, 2],
  [MARIGOLD, IVORY, 0],
  [PLUM, ROSE, 0],
  [SKY, COBALT, 3],
  [LEAF, IVORY, 2],
  [VERMILION, MARIGOLD, 1],
  [TEAL, MARIGOLD, 3],
];

/** Files in the window, in rows, then those that follow them out. */
const NAMES: readonly (readonly [string, Kind, number?, number?])[] = [
  ['gym.xls', 'sheet', 0.7],
  ['holiday.jpg', 'picture'],
  ['old_ideas', 'folder', 1.3],
  ['mixtape.mp3', 'song'],
  ['budget.xls', 'sheet'],
  ['demo.wav', 'song'],
  ['bug.js', 'code', 0.7],
  ['node_modules', 'folder', 9, 0.3],
  ['cat_01.jpg', 'picture'],
  ['backup.zip', 'zip', 1.4],
  ['todo.txt', 'page', 0.7],
  ['final_v7.doc', 'page', 1.3],
  ['cv_v3.doc', 'page'],
  ['cat_02.jpg', 'picture'],
  ['temp', 'folder', 1.2],
  ['styles.css', 'code', 0.8],
  ['plan_b.xls', 'sheet'],
  ['essay.doc', 'page'],
  ['secrets.txt', 'page', 0.8],
  ['copy_copy', 'folder', 1.3],
  ['cat_03.jpg', 'picture'],
  ['ringtone.mp3', 'song', 0.8],
  ['legacy.php', 'code', 1.5],
  ['taxes', 'folder', 1.5],
];
const MORE: readonly (readonly [string, Kind])[] = [
  ['final_FINAL.doc', 'page'],
  ['prod.env', 'code'],
  ['asdf.txt', 'page'],
  ['invoice.xls', 'sheet'],
  ['birthday.jpg', 'picture'],
  ['copy of copy', 'folder'],
  ['utils2.js', 'code'],
  ['karaoke.mp3', 'song'],
  ['thesis_v9.doc', 'page'],
  ['crash.log', 'page'],
  ['blurry.jpg', 'picture'],
  ['do_not_open', 'folder'],
  ['test.test.js', 'code'],
  ['diet.xls', 'sheet'],
  ['poem.txt', 'page'],
  ['meeting.mp3', 'song'],
  ['draft(1).doc', 'page'],
  ['blurry_2.jpg', 'picture'],
  ['notes_old.txt', 'page'],
  ['dump.sql', 'code'],
  ['new folder', 'folder'],
  ['cover.doc', 'page'],
  ['jingle.wav', 'song'],
  ['blurry_3.jpg', 'picture'],
];

/** The file the show opens with, the heavy one, the late one and the one that will not jump. */
export const HERO = 11;
export const HEAVY = 7;
export const LATE = 9;
export const COWARD = 23;
/** One from the middle of the window. */
export const MIDST = 16;
/** How far below the top of a page of text the shoulders of other kinds are. */
const SHOULDERS: Partial<Record<Kind, number>> = {
  folder: 0.36,
  zip: 0.36,
  picture: 0.16,
  song: 0.16,
};
/** Room round the bin that the others keep. */
const CLEAR = 10;
/** Files the window shows at once. */
export const CELLS = NAMES.length;

/** Up to twice as many files as the window shows: its own, then those from further down the list. */
export function createFiles(asked: number): readonly Entry[] {
  const count = Math.min(Math.max(Math.round(asked), CELLS), CELLS + MORE.length);
  const random = mulberry32.create(9);
  const next = () => mulberry32.sample(random);
  return Array.from({ length: count }, (_, i): Entry => {
    const [name, kind, mass = 0.7 + next() * 0.5, size] =
      NAMES[i] ?? MORE[(i - CELLS) % MORE.length]!;
    const [first, second, pattern] = dyes[(i * 5 + (i > 11 ? 3 : 0)) % dyes.length]!;
    // Fanned out as they stood, so that few cross
    const column = (i % CELLS) % COLUMNS;
    const hero = i === HERO;
    const x = -30 + 88 * ((column + next()) / COLUMNS);
    // In a crowd only one aims for the bin
    const behind = -28 + 52 * next();
    const z =
      Math.abs(x - BIN.x) < CLEAR ? Math.sign(behind) * Math.max(Math.abs(behind), CLEAR) : behind;
    const bulk = i === HEAVY ? 1.5 : 1;
    const tie = i === HEAVY ? 0.1 : (SHOULDERS[kind] ?? 0.18);
    return {
      name,
      kind,
      mass,
      bulk,
      size: size ?? 0.86 + next() * 0.3,
      delay: i === LATE ? 3.1 : i === HEAVY ? 0.55 : hero ? 0.62 : 0.5 + next() * 0.8,
      dye: hero
        ? { first: VERMILION, second: IVORY, pattern: 0, tie }
        : { first, second, pattern, tie },
      target: hero ? [BIN.x, BIN.z] : [x, BIN.z + z],
    };
  });
}

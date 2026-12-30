import { srgbToLinear } from '@typegpu/color';
import { mulberry32 } from 'math/random';
import { d } from 'typegpu';
import { BIN } from './ground.ts';
import type { Dye } from './nylon.ts';

export const KINDS = ['page', 'folder', 'picture', 'zip', 'song', 'sheet', 'code'] as const;
export type Kind = (typeof KINDS)[number];

export interface Entry {
  readonly name: string;
  readonly kind: Kind;
  /** Weight, 1 for a page of text. */
  readonly mass: number;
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
  [VERMILION, IVORY, 0],
  [MARIGOLD, ROSE, 1],
  [TEAL, IVORY, 0],
  [ROSE, MARIGOLD, 2],
  [COBALT, IVORY, 1],
  [IVORY, VERMILION, 2],
  [MARIGOLD, IVORY, 0],
  [PLUM, ROSE, 0],
  [SKY, COBALT, 3],
  [LEAF, IVORY, 2],
  [VERMILION, MARIGOLD, 1],
  [TEAL, MARIGOLD, 3],
];

/** Files in the window, in rows, then those that follow them out. */
const NAMES: readonly (readonly [string, Kind, number?, number?])[] = [
  ['taxes', 'folder', 1.5],
  ['holiday.jpg', 'picture'],
  ['old_ideas', 'folder', 1.3],
  ['mixtape.mp3', 'song'],
  ['budget.xls', 'sheet'],
  ['final_v7.doc', 'page'],
  ['bug.js', 'code', 0.7],
  ['node_modules', 'folder', 9, 0.42],
  ['cat_01.jpg', 'picture'],
  ['backup.zip', 'zip', 1.4],
  ['todo.txt', 'page', 0.7],
  ['demo.wav', 'song'],
  ['resume_v3.doc', 'page'],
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
  ['gym.xls', 'sheet', 0.7],
];
const MORE: readonly Kind[] = ['page', 'picture', 'page', 'sheet', 'page', 'code', 'song', 'page'];

/** The file the show opens with, the heavy one, the late one and the one that will not jump. */
export const HERO = 5;
export const HEAVY = 7;
export const LATE = 9;
export const COWARD = 0;
/** Files the window shows at once. */
export const CELLS = NAMES.length;

/** `count` files: the window's own, then unnamed ones from further down the list. */
export function createFiles(count: number): readonly Entry[] {
  const random = mulberry32.create(9);
  const next = () => mulberry32.sample(random);
  return Array.from({ length: count }, (_, i): Entry => {
    const [name, kind, mass = 1, size] = NAMES[i] ?? [
      `untitled(${i - CELLS + 2}).${['doc', 'jpg', 'txt', 'xls', 'log', 'js', 'mp3', 'md'][i % 8]}`,
      MORE[i % MORE.length]!,
      0.7 + next() * 0.5,
    ];
    const [first, second, pattern] = dyes[(i * 5 + (i > 11 ? 3 : 0)) % dyes.length]!;
    const angle = next() * Math.PI * 2;
    const away = 5 + 24 * Math.sqrt(next());
    const hero = i === HERO;
    return {
      name,
      kind,
      mass,
      size: size ?? 0.86 + next() * 0.3,
      delay: i === LATE ? 3.1 : i === HEAVY ? 0.9 : hero ? 0.62 : 0.55 + next() * 0.85,
      dye: hero
        ? { first: VERMILION, second: IVORY, pattern: 0, thick: 0 }
        : { first, second, pattern, thick: 0 },
      target: hero
        ? [BIN.x, BIN.z]
        : [BIN.x - 6 + Math.cos(angle) * away * 1.25, BIN.z - 10 + Math.sin(angle) * away * 0.85],
    };
  });
}

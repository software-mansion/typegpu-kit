// The figure of each word

import { cat } from './cat.ts';
import type { Creature } from './figures.ts';
import type { Word } from './layout.ts';
import { spider } from './spider.ts';
import { umbrella } from './umbrella.ts';
import { volcano } from './volcano.ts';
import { whale } from './whale.ts';

export const CREATURES: Readonly<Record<Word, Creature>> = {
  WHALE: whale,
  CAT: cat,
  SPIDER: spider,
  UMBRELLA: umbrella,
  VOLCANO: volcano,
};

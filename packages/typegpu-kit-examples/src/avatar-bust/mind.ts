// What a member has on its mind: whom it watches, what a tap set off, and how long each lasts

import type { MoodName, Reaction } from './mood.ts';
import { createBody, type Body, type Temper } from './poise.ts';

/** What a member looks at. */
type Focus = 'pointer' | 'viewer' | 'floor' | number;

export interface Member extends Body {
  focus: Focus;
  /** When it next looks elsewhere. */
  turns: number;
  reaction: Reaction | undefined;
  reacted: number;
  side: number;
  reactions: number;
  /** A mood it was given, and until when. */
  given: MoodName | undefined;
  until: number;
  /** Whether a reader set its reaction off, not the wall itself. */
  asked: boolean;
  /** When the pointer came to it, and when it last turned to the pointer. */
  roused: number;
  noticed: number;
  /** From when until when it is wishing someone well. */
  blessing: readonly [number, number];
  /** What its line says it is up to, if anything, and what it says out loud. */
  doing: string | undefined;
  speech: string | undefined;
}

export const createMember = (temper: Temper, index: number): Member => ({
  ...createBody(temper, index),
  focus: 'viewer',
  turns: 0,
  reaction: undefined,
  reacted: 0,
  side: 1,
  reactions: temper.first,
  given: undefined,
  until: 0,
  asked: false,
  roused: 0,
  noticed: 0,
  blessing: [0, 0],
  doing: undefined,
  speech: undefined,
});

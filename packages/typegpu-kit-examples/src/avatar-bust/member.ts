// What a member of the wall is: a marble head, and a temper to go with it

import type { Sculpt } from './clay.ts';
import type { Eye } from './face.ts';
import type { Temper } from './poise.ts';

export interface Member extends Temper {
  /** What its line says while nothing is going on. */
  readonly presence: string;
  readonly sculpt: Sculpt;
  readonly eye: Eye;
  /** The mouth's middle, and how far out its corners are. */
  readonly mouth: readonly [number, number, number, number];
  /** Pupils: round, a cat's slit or a goat's bar. */
  readonly pupil: 'round' | 'slit' | 'bar';
  /** How deeply its forehead creases when a brow goes up. Default 0. */
  readonly creases?: number;
  readonly body: 'mantle' | 'fur' | 'armour';
}

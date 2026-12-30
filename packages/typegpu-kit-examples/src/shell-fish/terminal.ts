// The terminal without its looks: the files in the directory, what the prompt says and who types

import { LOOKS, linear, type SpeciesName } from './species.ts';
import type { Color } from './letters.ts';

export interface File {
  readonly name: string;
  readonly mode: string;
  readonly date: string;
  readonly color: Color;
  /** Megabytes at the start. */
  readonly starts: number;
  /** Megabytes now. */
  size: number;
  /** Whether it is still in the directory. */
  present: boolean;
}

const file = (mode: string, starts: number, date: string, name: string, color: string): File => {
  const { x, y, z } = linear(color);
  return { name, mode, date, color: [x, y, z], starts, size: starts, present: true };
};
const named = (species: SpeciesName) => LOOKS[species].name;

const DIRECTORY = 'drwxr-xr-x';
const PLAIN = '-rw-r--r--';
const SCRIPT = '-rwxr-xr-x';
/** What a sardine weighs, in megabytes. */
export const SARDINE = 4;
export const SARDINES = 9;

/** What a prompt says before its command. */
export const PROMPT = 'reef $ ';
/** Seconds between two letters. */
const TYPING = 0.055;

export type Terminal = ReturnType<typeof createTerminal>;

export function createTerminal() {
  // In the order `ls` gives them
  const files = {
    env: file('-rw-------', 8, '30 Dec 01:58', '.env', named('eel')),
    angel: file(PLAIN, 32, ' 9 Aug 13:37', 'angel.svg', named('angel')),
    clown: file(PLAIN, 24, ' 4 Jul 11:03', 'clown.gif', named('clown')),
    crab: file(SCRIPT, 12, ' 2 Feb 22:22', 'crab.rs', '#ff7a66'),
    kelp: file(DIRECTORY, 128, '12 Mar 09:41', 'kelp/', '#ff8fb4'),
    koi: file(PLAIN, 64, '18 Nov 16:20', 'koi.json', named('koi')),
    puffer: file(PLAIN, 48, '21 Sep 07:55', 'puffer.zip', named('puffer')),
    sardines: file(DIRECTORY, SARDINE * SARDINES, '30 Dec 02:11', 'sardines/', named('sardine')),
    tuna: file(PLAIN, 612, '30 Dec 02:14', 'tuna.mov', named('tuna')),
    turtle: file(SCRIPT, 96, ' 1 Jan  1970', 'turtle.sh', '#7fe0b4'),
  };

  let typing = '';
  let typed = 0;
  let entered: (() => void) | undefined;
  let finished: (() => boolean) | undefined;
  let wait = 0;

  return {
    files,
    /** Whatever the shell answers, in place of its prompt. */
    answer: '',
    /** The command so far. */
    get command() {
      return typing.slice(0, Math.floor(typed));
    },
    get busy() {
      return typing !== '';
    },
    /** Letters the command will have. */
    get length() {
      return typing.length;
    },
    /**
     * Types `command`, then runs `then`, and leaves the command standing until `done`. A command
     * half typed is dropped.
     */
    type(command: string, then: () => void, done?: () => boolean) {
      finished = done;
      typing = command;
      typed = 0;
      wait = 0.32;
      entered = then;
    },
    /** Moves the typing on, and returns whether a key went down. */
    update(dt: number) {
      if (!typing) return false;
      const before = Math.floor(typed);
      if (typed < typing.length) {
        typed = Math.min(typing.length, typed + dt / TYPING);
        return Math.floor(typed) > before;
      }
      wait -= dt;
      if (wait > 0) return false;
      const run = entered;
      entered = undefined;
      run?.();
      if (finished?.() === false) return false;
      typing = '';
      typed = 0;
      return run !== undefined;
    },
    reset() {
      for (const each of Object.values(files)) {
        each.size = each.starts;
        each.present = true;
      }
      typing = '';
      entered = undefined;
      this.answer = '';
    },
  };
}
export type FileKey = keyof Terminal['files'];

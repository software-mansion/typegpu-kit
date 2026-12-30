import type { Heard } from './director.ts';

/** Hooks each half hangs from, and how many hold whatever pulls at it. */
export const HOOKS = 14;
const LAST = 4;
/** Seconds between hooks as they give, and as they are put back. */
const GIVES = 0.055;
const MENDS = 0.085;
/** Seconds the velvet lies there before somebody puts it back. */
const LEFT = 2.5;

/**
 * The hooks along the rail. A half that is pulled too far comes off them one by one, from its
 * leading edge to the wall, and is hung again a little later.
 */
export function createHooks(sound: Heard) {
  /** Hooks each half has lost. */
  const lost: [number, number] = [0, 0];
  /** The half that is giving, or none. */
  let giving = -1;
  let wait = 0;
  let lying = 0;

  return {
    lost,
    /** The half that gives, or -1. */
    get giving() {
      return giving;
    },
    /** Whether any of the velvet is down. */
    get down() {
      return lost[0] + lost[1] > 0;
    },
    /** Whether it is being hung again. */
    get mending() {
      return this.down && giving < 0 && lying > LEFT;
    },
    /** Seconds since the first hook gave. */
    since: 0,

    give(half: 0 | 1) {
      if (giving >= 0) return;
      giving = half;
      wait = 0;
    },

    /** `held` while a hand pulls at the velvet, and `hurried` when the curtain is wanted. */
    update(dt: number, held: boolean, hurried: boolean) {
      wait -= dt;
      this.since = this.down ? this.since + dt : 0;
      if (giving >= 0) {
        lying = 0;
        if (!held) {
          giving = -1;
        } else if (lost[giving]! < HOOKS - LAST) {
          for (; wait <= 0 && lost[giving]! < HOOKS - LAST; wait += GIVES) {
            lost[giving]!++;
            sound.cue('pop', lost[giving]! / HOOKS);
          }
        }
        return;
      }
      if (!this.down) return;
      lying += hurried ? LEFT : dt;
      if (lying < LEFT) {
        wait = 0;
        return;
      }
      for (; wait <= 0 && this.down; wait += MENDS) {
        for (const half of [0, 1]) lost[half] = Math.max(0, lost[half]! - 1);
        sound.cue('hook', 1 - Math.max(...lost) / HOOKS);
      }
    },
  };
}

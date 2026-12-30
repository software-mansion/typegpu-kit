import type { Cloth } from './cloth.ts';
import { ACROSS } from './layout.ts';

/** Hooks the page hangs from. */
const HOOKS = 13;

/** The hooks at the app bar, each of which holds a run of the cloth's columns. */
export function createHooks(cloth: Cloth, happen: (what: 'hook' | 'pop', how: number) => void) {
  const attached = Array<boolean>(HOOKS).fill(true);
  let holding = HOOKS;

  const set = (hook: number, on: boolean, across: number) => {
    attached[hook] = on;
    holding += on ? 1 : -1;
    for (let column = 0; column < across; column++) {
      if (Math.floor((column / across) * HOOKS) === hook) cloth.hook(column, on);
    }
    happen(on ? 'hook' : 'pop', hook / HOOKS);
  };

  return {
    /** Share of the hooks that are off. */
    get loose() {
      return 1 - holding / HOOKS;
    },
    /** Whether one hook is all that holds the page. */
    get last() {
      return holding === 1;
    },
    /** Puts every hook back at once. */
    reset() {
      for (let column = 0; column < ACROSS; column++) cloth.hook(column, true);
      attached.fill(true);
      holding = HOOKS;
    },
    /** Takes off the next hook on the side the finger leaves, `side` being the way it goes. */
    pop(side: number, across: number) {
      const hook = side > 0 ? attached.indexOf(true) : attached.lastIndexOf(true);
      if (hook >= 0) set(hook, false, across);
    },
    /** Puts on the next hook beside those that still hold, and says whether one was off. */
    zip(side: number, across: number) {
      const hook = side > 0 ? attached.lastIndexOf(false) : attached.indexOf(false);
      if (hook >= 0) set(hook, true, across);
      return hook >= 0;
    },
    /** Takes off the hook farthest from `finger`, from 0 at the left end to 1 at the right. */
    give(finger: number, across: number) {
      let farthest = -1;
      let most = -1;
      for (let hook = 0; hook < HOOKS; hook++) {
        const away = Math.abs(hook + 0.5 - finger * HOOKS);
        if (!attached[hook] || away <= most) continue;
        farthest = hook;
        most = away;
      }
      if (farthest >= 0) set(farthest, false, across);
    },
  };
}

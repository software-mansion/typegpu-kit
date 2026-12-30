// What the dialog reports: how far the river has come, and how long the rest will take

import type { Signs } from './signs.ts';

const UPDATES = 214;
/** What is said once this many percent are lost, each for a while before the next. */
const WAITS = [
  [0, 'About 1 second remaining'],
  [1.2, 'About 12 minutes remaining'],
  [6, 'About 3 hours remaining'],
  [15, 'About 2 days remaining'],
  [28, 'About 6 years remaining'],
  [45, 'Please do not turn off the river'],
  [64, 'About 1 beaver remaining'],
] as const;
/** Seconds each of them stays. */
const SAYS = 0.62;
/** How quickly the number follows the river: up to a dam, behind one, and once it is gone. */
const PACE = { coming: 11, dammed: 0.55, freed: 11 } as const;

export function createReport(signs: Signs) {
  let update = 0;
  let percent = 0;
  let stage: 'coming' | 'dammed' | 'freed' | 'done' = 'coming';
  let told = 0;
  let telling = 0;

  return {
    /** The number as shown, before rounding. */
    get percent() {
      return percent;
    },
    begin() {
      update = (update % UPDATES) + 1;
      percent = 0;
      stage = 'coming';
      signs.say('bar', `Update ${update} of ${UPDATES}`);
      signs.say('title', 'Installing Meander');
      signs.say('wait', 'About 3 minutes remaining');
    },
    /** The first log is down, a second too early. */
    dam() {
      stage = 'dammed';
      percent = 99.5;
      told = 0;
      telling = 0;
      signs.say('wait', WAITS[0][1]);
    },
    free() {
      stage = 'freed';
    },
    done() {
      stage = 'done';
      signs.say('title', 'Done');
      signs.say('wait', 'About 0 seconds remaining');
    },
    restart() {
      signs.say('wait', `Restarting to finish update ${update + 1}`);
    },

    /** Follows the river, `measured` percent along the bar. */
    follow(dt: number, measured: number) {
      if (stage === 'done') {
        percent = 100;
        signs.say('percent', '100%');
        return;
      }
      // An arriving river pulses, and its front has still come as far as it came
      const to = stage === 'coming' ? Math.max(measured, percent) : measured;
      percent += (to - percent) * (1 - Math.exp(-dt * PACE[stage]));
      signs.say('percent', `${Math.min(Math.floor(percent), stage === 'coming' ? 98 : 99)}%`);
      if (stage !== 'dammed') return;

      const lost = 99.5 - percent;
      telling += dt;
      const next = WAITS[told + 1];
      const back = lost < WAITS[told]![0] - 5;
      if (telling > SAYS && (back || (next && lost > next[0]))) {
        told += back ? -1 : 1;
        telling = 0;
        signs.say('wait', WAITS[told]![1]);
      }
    },
  };
}

export type Report = ReturnType<typeof createReport>;

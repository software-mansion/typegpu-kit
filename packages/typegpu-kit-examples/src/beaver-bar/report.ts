// What the dialog reports: how far the river has come, and how long the rest will take

import type { Signs } from './signs.ts';

const UPDATES = 214;
/** What is said once this many percent are lost, each for a while before the next. */
const WAITS = [
  [0, 'About 1 second remaining'],
  [1.5, 'About 3 hours remaining'],
  [32, 'About 6 years remaining'],
  [60, 'About 1 beaver remaining'],
] as const;
/** Seconds each of them stays. */
const SAYS = 0.85;
/** How quickly the number follows the river: up to a dam, behind one, and once it is gone. */
const PACE = { coming: 11, dammed: 0.55, freed: 11 } as const;

export function createReport(signs: Signs) {
  let update = 0;
  let percent = 0;
  let stage: 'coming' | 'stuck' | 'dammed' | 'freed' | 'done' = 'coming';
  let told = 0;
  let telling = 0;

  /** Leaves the number alone on the dialog, for a close-up. */
  const hush = () => {
    if (signs.narrow) return;
    for (const line of ['bar', 'title', 'wait'] as const) signs.say(line, '');
  };

  return {
    hush,
    /** The number as shown, before rounding. */
    get percent() {
      return percent;
    },
    /** Seconds the last thing there is to say has been up. */
    get told() {
      return stage === 'dammed' && told === WAITS.length - 1 ? telling : 0;
    },
    begin() {
      update = (update % UPDATES) + 1;
      percent = 0;
      stage = 'coming';
      signs.say('bar', `Update ${update} of ${UPDATES}`);
      signs.say('title', update > 1 ? `Update ${update} of ${UPDATES}` : 'Installing Meander');
      signs.say('wait', 'About 3 minutes remaining');
    },
    /** The first log is down, a second too early. The number stands alone, and stands still. */
    dam() {
      stage = 'stuck';
      percent = 99.5;
      signs.say('percent', '99%');
      hush();
    },
    /** Now it lets on what that means. */
    regret() {
      stage = 'dammed';
      told = 0;
      telling = 0;
      signs.say('bar', `Update ${update} of ${UPDATES}`);
      signs.say('title', WAITS[0][1]);
      signs.say('wait', 'Please do not turn off the river');
    },
    free() {
      stage = 'freed';
      hush();
    },
    done() {
      stage = 'done';
    },
    /** Says so, once the camera is back far enough. */
    announce() {
      signs.say('bar', `Update ${update} of ${UPDATES}`);
      signs.say('title', 'Done');
      signs.say('wait', 'About 0 seconds remaining');
    },
    restart() {
      signs.say('title', `Only ${UPDATES - update} to go`);
      signs.say('wait', `Restarting to finish update ${update + 1}`);
    },

    /** Follows the river, `measured` percent along the bar. */
    follow(dt: number, measured: number) {
      if (stage === 'stuck') return;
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
        signs.say('title', WAITS[told]![1]);
      }
    },
  };
}

export type Report = ReturnType<typeof createReport>;

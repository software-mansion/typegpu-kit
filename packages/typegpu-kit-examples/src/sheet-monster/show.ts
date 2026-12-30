// What happens on the page while nobody touches it

import { type Budget, type Place, TOTALS } from './budget.ts';
import type { Mind } from './mind.ts';

interface Stage {
  readonly mind: Mind;
  budget(): Budget;
  /** Has the cat wake where the page shows all of it. */
  wake(): void;
  hunt(place: Place): void;
  undo(): void;
}

/** Seconds of the show. */
export const SHOW = 12.4;

/** A cat wakes in the budget, turns its head, eats a figure and then the total, and is undone. */
export function createShow(stage: Stage) {
  const { mind } = stage;
  const moments: readonly (readonly [seconds: number, happens: () => void])[] = [
    [0.22, stage.wake],
    // The sheet turns its head
    [1.45, () => mind.watch('reader')],
    [
      2.5,
      () => stage.hunt({ column: stage.budget().months, row: TOTALS - 7 }),
    ],
    [6.4, () => stage.hunt({ column: stage.budget().total, row: TOTALS })],
    [9.9, stage.undo],
    [10.5, () => mind.leave()],
  ];
  let seconds = 0;
  let next = 0;

  return {
    restart() {
      seconds = 0;
      next = 0;
    },
    update(dt: number) {
      seconds += dt;
      while (next < moments.length && seconds >= moments[next]![0]) moments[next++]![1]();
      if (seconds > SHOW) {
        seconds = 0;
        next = 0;
      }
    },
  };
}

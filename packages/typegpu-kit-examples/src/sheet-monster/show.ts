// What happens on the page while nobody touches it

import type { Point } from './cat.ts';
import type { Mind } from './mind.ts';

/** Places on the page that the show's pointer goes to. */
export type Spot = 'start' | 'figure' | 'aside' | 'clear' | 'total' | 'high' | 'undo';

interface Stage {
  readonly mind: Mind;
  spot(name: Spot): Point;
  /** Leaves the last figure of the budget to be typed, then types its first `digits`. */
  open(): void;
  type(digits: number): void;
  select(spot: 'figure' | 'total'): void;
  /** Has the cat wake where the page shows all of it. */
  wake(): void;
  hunt(spot: 'figure' | 'total'): void;
  undo(): void;
}

/** Seconds of the show. */
const SHOW = 12.2;

/** The pointer's moves: when each begins and ends, and where it leads. */
const MOVES: readonly (readonly [from: number, to: number, spot: Spot])[] = [
  [0.02, 0.38, 'figure'],
  [0.95, 1.5, 'aside'],
  [3.7, 4.15, 'figure'],
  [4.75, 4.95, 'clear'],
  [5.9, 6.4, 'total'],
  [7.15, 7.4, 'high'],
  [8.75, 9.15, 'undo'],
  [10.4, 11.4, 'start'],
];
/** When it presses. */
const PRESSES = [0.42, 6.45, 9.2, 9.36, 9.52];

/**
 * Someone types the last figure of a budget. Two cells light up and follow the pointer, a cat rises
 * around them and turns its head, eats the figure, then the total, and is undone.
 */
export function createShow(stage: Stage) {
  const { mind } = stage;
  let seconds = 0;
  let next = 0;
  /** Whether the cat watches the pointer rather than the reader. */
  let follows = true;
  const watch = (pointer: boolean) => () => {
    follows = pointer;
    if (!pointer) mind.watch('reader');
  };
  const moments: readonly (readonly [seconds: number, happens: () => void])[] = [
    [0, stage.open],
    [0.42, () => stage.select('figure')],
    ...[1, 2, 3, 4].map((digits) => [0.42 + digits * 0.1, () => stage.type(digits)] as const),
    [0.95, stage.wake],
    [0.95, watch(true)],
    // The sheet turns its head
    [2.75, watch(false)],
    [3.75, watch(true)],
    [4.05, () => stage.hunt('figure')],
    [6.45, () => stage.hunt('total')],
    [9.2, stage.undo],
    [9.9, () => mind.leave()],
  ];

  const pointerAt = (): Point => {
    let at = stage.spot('start');
    for (const [from, to, spot] of MOVES) {
      if (seconds <= from) break;
      const t = Math.min(1, (seconds - from) / (to - from));
      const s = 1 - (1 - t) ** 3 * (1 + 3 * t);
      const end = stage.spot(spot);
      // A hand swings a little to one side of the straight way
      const swing = Math.sin(s * Math.PI) * 0.07;
      const [dx, dy] = [end.x - at.x, end.y - at.y];
      at = { x: at.x + dx * s + dy * swing, y: at.y + dy * s - dx * swing };
    }
    return at;
  };

  return {
    restart() {
      seconds = 0;
      next = 0;
      follows = true;
    },
    /** Moves the show on, and returns where its pointer is and how pressed. */
    update(dt: number) {
      seconds += dt;
      while (next < moments.length && seconds >= moments[next]![0]) moments[next++]![1]();
      if (seconds > SHOW) {
        seconds = 0;
        next = 0;
      }
      const at = pointerAt();
      if (follows) mind.watch(at);
      const pressed = PRESSES.reduce(
        (most, press) => Math.max(most, 1 - Math.abs(seconds - press) / 0.09),
        0,
      );
      return { ...at, pressed };
    },
  };
}

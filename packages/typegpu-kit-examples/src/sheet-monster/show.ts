// What happens on the page while nobody touches it

import type { Point } from './cat.ts';
import type { Mind } from './mind.ts';

/** Places on the page that the show's pointer goes to. */
export type Spot = 'start' | 'figure' | 'aside' | 'clear' | 'total' | 'mouth' | 'undo';
type Prey = 'figure' | 'total';

interface Stage {
  readonly mind: Mind;
  spot(name: Spot): Point;
  /** Leaves one figure of the budget to be typed, then types its first `digits`. */
  open(): void;
  type(digits: number): void;
  select(prey: Prey): void;
  /** Has the cat wake where the page shows all of it. */
  wake(): void;
  hunt(prey: Prey): void;
  eaten(prey: Prey): boolean;
  undo(): void;
  close(): void;
}

/** Seconds of the show, beside those it waits. */
const SHOW = 11.4;
/** When it waits for the cat to have eaten something, and the longest that it does. */
const WAITS: readonly (readonly [seconds: number, prey: Prey])[] = [
  [4.8, 'figure'],
  [6.6, 'total'],
];
const PATIENCE = 3.5;

/** The pointer's moves: when each begins and ends, and where it leads. */
const MOVES: readonly (readonly [from: number, to: number, spot: Spot])[] = [
  [0.02, 0.38, 'figure'],
  [0.95, 1.5, 'aside'],
  [3.7, 4.1, 'figure'],
  [4.6, 4.8, 'clear'],
  [5.75, 6.25, 'total'],
  // The cat takes the pointer with the total, shakes it and spits it out
  [6.62, 6.86, 'mouth'],
  [8.0, 8.42, 'undo'],
  [9.8, 10.9, 'start'],
];
const [CAUGHT, SPAT, LANDED] = [6.8, 8.0, 8.42];
/** When it presses. */
const PRESSES = [0.42, 6.3, 8.6, 8.76, 9.4];

/**
 * Someone types a figure into a budget. Two cells light up and follow the pointer, a cat rises
 * around them and turns its head, eats the figure, then the total and the pointer, and is undone.
 */
export function createShow(stage: Stage) {
  const { mind } = stage;
  let seconds = 0;
  let next = 0;
  let waited = 0;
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
    // The sheet holds its breath, then turns its head
    [2.4, () => (follows = false)],
    [2.4, () => mind.freeze()],
    [2.75, watch(false)],
    [3.8, watch(true)],
    [4.05, () => stage.hunt('figure')],
    [6.3, () => stage.hunt('total')],
    [8.6, stage.undo],
    [9.4, stage.close],
    [9.4, () => mind.leave()],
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
  const angleOf = () => {
    if (seconds > CAUGHT && seconds < SPAT) return Math.sin((seconds - CAUGHT) * 30) * 0.75;
    if (seconds < SPAT || seconds > LANDED) return 0;
    return ((seconds - SPAT) / (LANDED - SPAT)) * Math.PI * 2;
  };
  const restart = () => {
    seconds = 0;
    next = 0;
    waited = 0;
    follows = true;
  };

  return {
    restart,
    /** Moves the show on, and returns where its pointer is, how pressed, turned and large, and whether it is caught. */
    update(dt: number) {
      const wait = WAITS.find(([at, prey]) => {
        return seconds < at && seconds + dt >= at && !stage.eaten(prey);
      });
      if (wait && waited < PATIENCE) waited += dt;
      else {
        seconds += dt;
        if (!wait) waited = 0;
      }
      while (next < moments.length && seconds >= moments[next]![0]) moments[next++]![1]();
      if (seconds > SHOW) restart();
      const at = pointerAt();
      if (follows) mind.watch(at);
      const pressed = PRESSES.reduce(
        (most, press) => Math.max(most, 1 - Math.abs(seconds - press) / 0.09),
        0,
      );
      const [held, spat] = [(seconds - CAUGHT) / 0.12, (seconds - SPAT) / (LANDED - SPAT)];
      // The larger it is, the better it shows in a mouth
      const size = 1 + Math.min(1, Math.max(0, held)) * Math.min(1, Math.max(0, 1 - spat));
      return {
        ...at,
        pressed,
        angle: angleOf(),
        size,
        caught: seconds > CAUGHT && seconds < LANDED,
      };
    },
  };
}

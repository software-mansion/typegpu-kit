import { clock } from '@typegpu/kit';
import { DURATION } from './act.ts';
import type { Control, Player } from './director.ts';
import type { Layout } from './layout.ts';
import { along, between, eased } from './math.ts';
import { BUTTONS, knobAt } from './player.ts';

/** A place the cursor goes: `at` seconds into the loop, by when it has arrived. */
interface Mark {
  readonly at: number;
  readonly to: (layout: Layout) => readonly [number, number];
}

const aside = (layout: Layout) => [layout.window[0] * 0.62, layout.card.bottom - 0.16] as const;
/** On the velvet, where the cursor waits out a pause. */
const velvet = (layout: Layout) => [layout.window[0] * 0.5, -0.36] as const;
/** The velvet's leading edge, and where the cursor pulls it to. */
const edge = (layout: Layout) => [0.09, -0.3 + layout.lift * 0.6] as const;
const drawn = (layout: Layout) => [layout.window[0] * 0.52, -0.18 + layout.lift * 0.6] as const;
/** Where the velvet takes the cursor as it is tugged from its grip, and where that flinches to. */
const tugged = (layout: Layout) => [layout.window[0] * 0.33, -0.2 + layout.lift * 0.6] as const;
const recoiled = (layout: Layout) => [layout.window[0] * 0.62, 0.02 + layout.lift * 0.6] as const;
/** Where the cursor takes the velvet to bring it down, and how far it pulls. */
const grabbed = (layout: Layout) => [0.09, -0.12 + layout.lift * 0.6] as const;
const heaved = (layout: Layout) => [layout.window[0] * 0.76, -0.55 + layout.lift * 0.6] as const;
/** On the nose that he pokes out, stretched as it is then. */
const nose = (layout: Layout) => [0.01, -0.47 * layout.near + layout.lift] as const;
const large = () => [0.02, 0.13] as const;
const on = (control: keyof typeof BUTTONS) => (layout: Layout) => {
  const { x } = BUTTONS[control];
  return [x > 0 ? x - layout.window[0] : x + layout.window[0], layout.buttons - 0.01] as const;
};

/**
 * What the demo does while nobody touches it, in seconds. A peek, for which the curtain is tugged
 * shut. The show, paused as the paws have the magician's nose, then hauled back by its scrubber so
 * he comes out of the hat by his feet. Then a change of the set seen with the threads' strain, and
 * a pull that brings the velvet down on it.
 */
export const LENGTH = 34.4;
/** When the cursor presses the nose that is out. */
const BOOP = 9.65;
const PEEK = { from: 0.95, until: 2.95 };
const SCRUB = { from: 12.45, until: 15.2 };
const TEAR = { from: 26.7, until: 28.5 };
/** Seconds into the scrub, and into the show it hauls to. */
const HAULED: readonly (readonly [at: number, show: number])[] = [
  [0, 5.55],
  [0.25, 5.3],
  [0.65, 5.22],
  [1.2, 2.3],
  [1.45, 2.3],
  [2, 4.6],
  [2.25, 4.3],
  [2.6, 5.6],
];
const PRESSES: readonly (readonly [at: number, control: Control, to?: boolean])[] = [
  [3.8, 'big', true],
  [8.05, 'play', false],
  [10.5, 'big', true],
  [23.3, 'nerds', true],
  [24, 'next'],
  [29.9, 'captions', true],
];
const MARKS: readonly Mark[] = [
  { at: 0.1, to: velvet },
  { at: 0.8, to: edge },
  { at: 0.95, to: edge },
  { at: 1.55, to: drawn },
  { at: 2.5, to: drawn },
  { at: 2.72, to: tugged },
  { at: 3, to: recoiled },
  { at: 3.2, to: recoiled },
  { at: 3.7, to: large },
  { at: 4, to: large },
  { at: 4.8, to: aside },
  { at: 7, to: aside },
  { at: 7.9, to: on('play') },
  { at: 8.3, to: on('play') },
  { at: 8.9, to: velvet },
  { at: 9.1, to: velvet },
  { at: 9.55, to: nose },
  { at: 9.85, to: nose },
  { at: 10.4, to: large },
  { at: 10.7, to: large },
  { at: 11.4, to: aside },
  { at: 22.3, to: aside },
  { at: 23.2, to: on('nerds') },
  { at: 23.45, to: on('nerds') },
  { at: 23.9, to: on('next') },
  { at: 24.4, to: on('next') },
  { at: 26.1, to: grabbed },
  { at: 26.75, to: grabbed },
  { at: 27.45, to: heaved },
  { at: 28.9, to: heaved },
  { at: 29.8, to: on('captions') },
  { at: 30.2, to: on('captions') },
  { at: 30.9, to: aside },
  { at: LENGTH - 0.9, to: aside },
  { at: LENGTH, to: velvet },
];

/** Plays the demo through `player` while nobody touches it, with a cursor of its own. */
export function createLoop(player: Player) {
  const { state } = player;
  let now = -0.5;

  return {
    /** Starts the loop over, with a breath before the first mark. */
    restart() {
      now = -1.1;
    },

    update(dt: number, layout: Layout) {
      const before = now;
      now += dt;
      const passed = (at: number) => before < at && now >= at;
      for (const [at, control, to] of PRESSES) {
        if (passed(at)) player.use(control, to);
      }

      if (passed(BOOP)) player.boop(layout, ...nose(layout));

      if (passed(SCRUB.from)) state.scrubbing = true;
      if (passed(SCRUB.until)) state.scrubbing = false;
      if (state.scrubbing) {
        [state.show] = along<[number]>(now - SCRUB.from, HAULED);
      }

      let k = 0;
      while (k < MARKS.length - 1 && MARKS[k + 1]!.at <= now) k++;
      const from = MARKS[k]!;
      const next = MARKS[Math.min(k + 1, MARKS.length - 1)]!;
      const t = next.at > from.at ? eased(between((now - from.at) / (next.at - from.at), 0, 1)) : 0;
      const [ax, ay] = from.to(layout);
      const [bx, by] = next.to(layout);
      let x = ax + (bx - ax) * t;
      // Arcs, as a wrist moves
      let y = ay + (by - ay) * t - Math.sin(Math.PI * t) * 0.07 * Math.sign(bx - ax);
      const reach = Math.min(
        eased(between((now - SCRUB.from + 0.75) / 0.7, 0, 1)),
        eased(between((SCRUB.until + 1 - now) / 0.8, 0, 1)),
      );
      x += (knobAt(layout, state.show / DURATION) - x) * reach;
      y += (layout.scrubber - 0.015 - y) * reach;
      state.cursor.at = [x, y];
      state.cursor.shown += (1 - state.cursor.shown) * clock.ease(dt, 8);

      for (const { from: start, until } of [PEEK, TEAR]) {
        if (now >= start && before < until) player.hold(x, y, before < start);
        if (passed(until)) player.release();
      }
      if (now >= LENGTH) now = 0;
    },
  };
}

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
const large = () => [0.02, 0.13] as const;
const on = (control: keyof typeof BUTTONS) => (layout: Layout) => {
  const { x } = BUTTONS[control];
  return [x > 0 ? x - layout.window[0] : x + layout.window[0], layout.buttons - 0.01] as const;
};

/**
 * What the demo does while nobody touches it, in seconds. First a peek, for which the curtain is
 * tugged shut, and the show, hauled back once by its scrubber so the magician comes out of the hat
 * by his feet. Then a change of the set with the solver's threads coloured, and a pause that drops
 * the curtain at the best of the trick.
 */
const LENGTH = 40.6;
const PEEK = { from: 0.95, until: 2.95 };
const SCRUB = { from: 9.7, until: 12.3 };
/** Seconds into the scrub, and into the show it hauls to. */
const HAULED: readonly (readonly [at: number, show: number])[] = [
  [0, 5.2],
  [0.25, 5.15],
  [1, 2.3],
  [1.3, 2.3],
  [1.9, 4.4],
  [2.15, 4.2],
  [2.6, 5.4],
];
const PRESSES: readonly (readonly [at: number, control: Control])[] = [
  [4, 'big'],
  [19.6, 'nerds'],
  [20.4, 'next'],
  [23.2, 'nerds'],
  [24.1, 'big'],
  [26.6, 'play'],
  [29.4, 'big'],
];
const MARKS: readonly Mark[] = [
  { at: 0.1, to: velvet },
  { at: 0.8, to: edge },
  { at: 0.95, to: edge },
  { at: 1.55, to: drawn },
  { at: 2.5, to: drawn },
  { at: 2.72, to: tugged },
  { at: 3, to: recoiled },
  { at: 3.3, to: recoiled },
  { at: 3.9, to: large },
  { at: 4.25, to: large },
  { at: 5.1, to: aside },
  { at: 18.6, to: aside },
  { at: 19.5, to: on('nerds') },
  { at: 19.75, to: on('nerds') },
  { at: 20.3, to: on('next') },
  { at: 20.8, to: on('next') },
  { at: 23, to: on('nerds') },
  { at: 23.35, to: on('nerds') },
  { at: 24, to: large },
  { at: 24.4, to: large },
  { at: 25.1, to: aside },
  { at: 25.6, to: aside },
  { at: 26.45, to: on('play') },
  { at: 27, to: on('play') },
  { at: 27.8, to: velvet },
  { at: 28.7, to: velvet },
  { at: 29.3, to: large },
  { at: 29.7, to: large },
  { at: 30.6, to: aside },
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
      for (const [at, control] of PRESSES) {
        if (passed(at)) player.use(control);
      }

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

      if (now >= PEEK.from && before < PEEK.until) player.hold(x, y, before < PEEK.from);
      if (passed(PEEK.until)) player.release();
      if (now >= LENGTH) now = 0;
    },
  };
}

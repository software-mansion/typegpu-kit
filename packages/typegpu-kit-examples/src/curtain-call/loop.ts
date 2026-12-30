import { clock } from '@typegpu/kit';
import { DURATION } from './act.ts';
import type { Control, Player } from './director.ts';
import type { Layout } from './layout.ts';
import { between, eased } from './math.ts';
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
const large = () => [0.02, 0.13] as const;
const on = (control: keyof typeof BUTTONS) => (layout: Layout) => {
  const { x } = BUTTONS[control];
  return [x > 0 ? x - layout.window[0] : x + layout.window[0], layout.buttons - 0.01] as const;
};

/**
 * What the demo does while nobody touches it, in seconds. First a peek, for which the curtain is
 * snatched shut, and the whole show. Then a change of the set with the solver's threads coloured,
 * a pause at the best of the trick, a scrub, and the end.
 */
const LENGTH = 34.6;
const PEEK = { from: 0.95, until: 2.6 };
const SCRUB = { from: 28, until: 31 };
const PRESSES: readonly (readonly [at: number, control: Control])[] = [
  [3.35, 'big'],
  [17.4, 'nerds'],
  [18.2, 'next'],
  [21, 'nerds'],
  [21.9, 'big'],
  [24.25, 'play'],
  [27, 'big'],
];
const MARKS: readonly Mark[] = [
  { at: 0.1, to: velvet },
  { at: 0.8, to: edge },
  { at: 0.95, to: edge },
  { at: 1.55, to: drawn },
  { at: 2.6, to: drawn },
  { at: 3.25, to: large },
  { at: 3.6, to: large },
  { at: 4.5, to: aside },
  { at: 16.4, to: aside },
  { at: 17.3, to: on('nerds') },
  { at: 17.55, to: on('nerds') },
  { at: 18.1, to: on('next') },
  { at: 18.6, to: on('next') },
  { at: 20.8, to: on('nerds') },
  { at: 21.15, to: on('nerds') },
  { at: 21.8, to: large },
  { at: 22.2, to: large },
  { at: 22.9, to: aside },
  { at: 23.3, to: aside },
  { at: 24.1, to: on('play') },
  { at: 24.6, to: on('play') },
  { at: 25.5, to: velvet },
  { at: 26.2, to: velvet },
  { at: 26.9, to: large },
  { at: 27.2, to: large },
  { at: 28.4, to: aside },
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
        const t = between((now - SCRUB.from) / (SCRUB.until - SCRUB.from), 0, 1);
        const swing = Math.sin(Math.PI * 3 * eased(t)) * Math.sin(Math.PI * t);
        state.show = between(3.4 + 3 * t + swing * 4.4 * (1 - t * 0.25), 0.3, DURATION - 0.6);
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

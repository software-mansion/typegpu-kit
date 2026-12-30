import type { SizeSource } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { createBar } from './bar.ts';
import { buttonOf, type Layout } from './layout.ts';
import { FOV, PAGE, shiftAt, TALL } from './page.ts';
import type { Items } from './props.ts';
import { PATIENCE, type Ride } from './ride.ts';

/** Seconds the show waits in the street before it presses, and at the top before it accepts. */
const POISED = 0.55;
const READ = 2.3;
/** Screens a wheel's notch of e^0.1 scrolls. */
const WHEEL = 2.2;

interface Stage {
  readonly size: SizeSource;
  readonly ride: Ride;
  readonly items: Items;
  readonly bar: ReturnType<typeof createBar>;
  layout: Layout;
}

/** The hands on the page: the visitor's, and those of the show that plays when nobody is there. */
export function createHands(stage: Stage, wake: () => void) {
  const { ride, items, bar, size } = stage;
  const cursor = { x: 0.62, y: 0.6, shown: 0, pressed: 0 };
  let grabbed: 'thumb' | 'page' | undefined;
  let last = 0;
  let wanted = 0;
  /** Screens between the thumb's middle and the finger that holds it. */
  let grip = 0;

  /** Where a point of the page is on the screen, 0 to 1. */
  const seen = (x: number, y: number, z: number) => {
    const reach = Math.tan(FOV / 2) * -z;
    const middle = (shiftAt(ride.at) * -z) / PAGE;
    return [
      0.5 + x / (2 * reach * (size.width / size.height)),
      0.5 - (y - middle) / (2 * reach),
    ] as const;
  };
  const over = (name: 'top' | 'accept' | 'float', x: number, y: number) => {
    const at = buttonOf(items, stage.layout, name);
    const [cx, cy] = seen(at.x, at.y, at.z);
    const [ex, ey] = seen(at.x + at.wide, at.y + at.tall, at.z);
    return Math.abs(x - cx) < (ex - cx) * 1.1 && Math.abs(y - cy) < (cy - ey) * 1.25;
  };
  const aim = (name: 'top' | 'accept', dt: number, pace: number) => {
    const at = buttonOf(items, stage.layout, name);
    const [x, y] = seen(at.x + at.wide * 0.8, at.y - at.tall * 0.5, at.z);
    const share = 1 - Math.exp(-dt * pace);
    cursor.x += (x - cursor.x) * share;
    cursor.y += (y - cursor.y) * share;
  };
  const touch = () => {
    ride.touch();
    wake();
  };

  const pointing: Pointing = {
    move() {
      if (!ride.playing) ride.touch();
    },
    press(x, y) {
      touch();
      if (ride.at < 1 && ride.mode !== 'climb' && over('top', x, y)) ride.climb();
      else if (ride.at > TALL - 0.5 && over('accept', x, y)) ride.accept();
      else if (ride.at > TALL - 0.5 && over('float', x, y)) ride.float();
    },
    drag(x, y, start) {
      touch();
      if (start) {
        grabbed = bar.grabs(x) ? 'thumb' : 'page';
        ride.hold();
        last = y;
        wanted = ride.at;
        grip = grabbed === 'thumb' ? bar.grip(y, ride.at) : 0;
      }
      if (grabbed === 'thumb') wanted = bar.scrolled(y, grip);
      else wanted = Math.min(Math.max(wanted + (y - last) * 1.35, 0), TALL);
      last = y;
      ride.move(wanted);
    },
    end() {
      // A browser lets sound start as a finger lifts, not as it lands
      wake();
      // A small move of the thumb is many screens, too many to throw the page by
      ride.release(grabbed === 'page');
      grabbed = undefined;
    },
    zoom(by) {
      touch();
      ride.push(Math.min(Math.max(-Math.log(by) * WHEEL, -0.8), 0.8));
    },
  };

  let pressed = 0;
  return {
    pointing,
    /** Plays the show's hand for `dt` seconds. */
    show(dt: number) {
      const { playing, mode } = ride;
      // Counted from when the show took over, so its cursor is seen before it presses
      const since = Math.min(ride.since, ride.untouched - PATIENCE);
      const there =
        playing &&
        ((mode === 'rest' && since > 0) ||
          (mode === 'climb' && since < 0.5) ||
          (mode === 'top' && since > 0.2));
      cursor.shown += ((there ? 1 : 0) - cursor.shown) * (1 - Math.exp(-dt * 14));
      pressed -= dt;
      cursor.pressed += ((pressed > 0 ? 1 : 0) - cursor.pressed) * (1 - Math.exp(-dt * 40));
      if (!playing) return;
      if (mode === 'rest') {
        aim('top', dt, 9);
        if (since > POISED) {
          pressed = 0.18;
          ride.climb();
        }
      } else if (mode === 'top') {
        if (since < 0.3) [cursor.x, cursor.y] = [0.7, 0.9];
        aim('accept', dt, 4.5);
        if (since > READ) {
          pressed = 0.18;
          ride.accept();
        }
      } else if (mode === 'splash') {
        [cursor.x, cursor.y] = [0.66, 0.72];
      }
    },
    /** Hands the cursor to the browser's bar. */
    point(state: { cursor: d.v2f; shown: number; pressed: number }) {
      state.cursor = d.vec2f(cursor.x * size.width, cursor.y * size.height);
      state.shown = cursor.shown;
      state.pressed = cursor.pressed;
    },
  };
}

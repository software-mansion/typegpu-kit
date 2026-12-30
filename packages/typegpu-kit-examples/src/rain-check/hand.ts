// The pointer: what it holds, and what the meetings and the water hear of it

import { cameras, clock } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Sounds } from './audio.ts';
import { CLOUD_HEIGHT } from './shower.ts';
import type { Story } from './story.ts';
import { PAGE } from './week.ts';

/** How high over the page the finger reaches for the meetings. */
const REACH = 0.35;
/** What a tap drops into the water: for how long, in cubic day columns a second. */
const PLOP = { seconds: 0.1, pour: 0.5 } as const;
/** What a finger drawn through the water pours. */
const TRICKLE = 0.12;
/** A stroke picks a meeting up once it has gone this far, or rested this many seconds: a tap doesn't. */
const PICKS = { far: 0.07, after: 0.16 } as const;
const NOWHERE = 99;

const kept = ([x, z]: readonly [number, number]) =>
  [
    Math.min(Math.max(x, -PAGE.width / 2 - 0.3), PAGE.width / 2 + 0.3),
    Math.min(Math.max(z, -PAGE.depth / 2 - 0.4), PAGE.depth / 2),
  ] as const;

/** Lets the pointer drag the cloud, carry a meeting, tap one and stir the water. */
export function createHand(view: cameras.OrbitCamera, story: Story, sounds: Sounds) {
  const ray = { origin: [0, 0, 0], direction: [0, -1, 0] };
  const spot = [0, 0, 0];
  /** The ray of a press or of a stroke's first point, kept until a tick has heard it. */
  const aim = { origin: d.vec3f(), direction: d.vec3f(0, -1, 0) };
  /** What the stroke holds. */
  let holds: 'cloud' | 'week' | undefined;
  let grab = 0;
  /** Seconds until the stroke picks up what it began on, while it hasn't. */
  let picks: number | undefined;
  let from: readonly [number, number] = [NOWHERE, NOWHERE];
  let beat = 0;
  /** Seconds a tap still splashes. */
  let plop = 0;
  /** Where the finger meets the water, how it moves there, and how far it went since a tick. */
  let at: readonly [number, number] = [NOWHERE, NOWHERE];
  const push: [number, number] = [0, 0];
  const moved: [number, number] = [0, 0];

  /** Points the ray and finds where it meets a height, on the page. */
  const reach = (x: number, y: number, height: number) => {
    view.rayAt(x, y, ray);
    return cameras.hitHeight(ray, height, spot) ? ([spot[0]!, spot[2]!] as const) : undefined;
  };
  const aimed = () => {
    aim.origin = d.vec3f(ray.origin[0]!, ray.origin[1]!, ray.origin[2]!);
    aim.direction = d.vec3f(ray.direction[0]!, ray.direction[1]!, ray.direction[2]!);
  };

  const pickUp = () => {
    if (picks === undefined) return;
    picks = undefined;
    grab = 1;
  };

  const pointing: Pointing = {
    press(x, y) {
      sounds.open();
      const tapped = reach(x, y, REACH);
      if (!tapped) return;
      story.touch();
      aimed();
      grab = 2;
      picks = undefined;
      at = tapped;
      plop = PLOP.seconds;
    },
    drag(x, y, start) {
      sounds.open();
      if (start) {
        const { cloud } = story.now;
        const near = reach(x, y, CLOUD_HEIGHT);
        const far = near ? Math.hypot(near[0] - cloud[0], (near[1] - cloud[1]) * 0.8) : 9;
        holds = far < 0.95 ? 'cloud' : 'week';
        if (holds === 'week') {
          from = reach(x, y, REACH) ?? from;
          aimed();
          picks = PICKS.after;
        }
      }
      if (holds === 'cloud') {
        const over = reach(x, y, CLOUD_HEIGHT);
        if (over) story.hold(kept(over));
        return;
      }
      story.touch();
      const now = reach(x, y, REACH);
      if (!now) return;
      if (!start) {
        moved[0] += now[0] - at[0];
        moved[1] += now[1] - at[1];
      }
      at = now;
      if (Math.hypot(now[0] - from[0], now[1] - from[1]) > PICKS.far) pickUp();
    },
    end() {
      if (holds === 'cloud') story.hold(undefined);
      else story.touch();
      holds = undefined;
      picks = undefined;
      // Let go before a tick heard it
      if (grab === 1) grab = 0;
    },
  };

  return {
    pointing,
    /** Follows the finger through the seconds that tick this frame. */
    update(seconds: number) {
      if (holds === 'week') story.touch(true);
      if (seconds <= 0) return;
      if (picks !== undefined) {
        picks -= seconds;
        if (picks <= 0) pickUp();
      }
      // Eased, since pointers report less often than the water steps
      const eased = clock.ease(seconds, 24);
      for (const a of [0, 1] as const) {
        push[a] += (moved[a] / seconds - push[a]) * eased;
        moved[a] = 0;
      }
    },
    /** What it does to the water. */
    stirs() {
      const stirring = holds === 'week';
      return {
        finger: stirring || plop > 0 ? d.vec2f(...at) : d.vec2f(NOWHERE),
        push: stirring ? d.vec2f(...push) : d.vec2f(),
        pour: plop > 0 ? PLOP.pour : stirring ? TRICKLE : 0,
      };
    },
    /** What it orders of the meetings. */
    orders: () => ({
      origin: aim.origin,
      direction: aim.direction,
      holding: holds === 'week' ? 1 : 0,
      reach: d.vec2f(...at),
      grab,
      beat,
    }),
    /** Notes that the ticks of a frame have heard its orders. */
    heard(seconds: number) {
      grab = 0;
      beat++;
      plop -= seconds;
    },
  };
}

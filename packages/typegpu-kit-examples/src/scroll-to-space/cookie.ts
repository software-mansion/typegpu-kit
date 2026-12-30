import { d } from 'typegpu';
import type { Layout, Stirred } from './layout.ts';
import { ease, heightAt, PAGE, shiftAt, STOPS } from './page.ts';
import { ITEMS, type Items } from './props.ts';
import type { Ride } from './ride.ts';
import { THICK } from './slabs.ts';
import { GLASS } from './snack.ts';

/** Metres in front of the page that the cookie falls. */
const NEARER = 4.5;
/** Seconds from where the fall ends to the milk. */
const DUNK = 0.11;

const mix = (from: number, to: number, share: number) => from + (to - from) * share;

/** The cookie waits at the banner, comes along on every fall, and ends in the milk. */
export function placeCookie(
  items: Items,
  layout: Layout,
  ride: Ride,
  time: number,
  state: Stirred,
) {
  const cookie = items.values[ITEMS.cookie]!;
  const milk = items.values[ITEMS.milk]!;
  const banner = items.values[ITEMS.banner]!;
  const { narrow, k, half } = layout;
  const { falling, at } = ride;
  const metres = heightAt(at);
  cookie.pressed = ride.heat;
  cookie.height = metres / 1000;
  cookie.time = time;

  if (ride.mode === 'splash') {
    const { splash } = state;
    const bob = 0.14 * Math.sin(Math.min(splash, 3) * 9) * Math.exp(-splash * 2.5);
    // It floats for a moment, then goes under
    const under = 1.5 * ease(0.05, 0.3, splash);
    const sunk = (GLASS.milk - under) * milk.scale + 0.23 + bob - metres;
    const share = Math.min(ride.since / DUNK, 1);
    cookie.position = d.vec3f(
      milk.position.x,
      mix(state.drop, sunk, share * share),
      milk.position.z,
    );
    items.turn(ITEMS.cookie, 0.25, mix(-0.32, -0.5, share), state.roll);
  } else {
    const home = [
      banner.position.x + (narrow ? half - 1.1 : -layout.banner.half[0]! + 1.62 * k),
      banner.position.y + (narrow ? 2.2 : 0) + state.drift * 0.5,
      -PAGE + 1 + THICK + 0.42,
    ] as const;
    // Until it joins the fall, and once a hand stops it, it is on its way from or to the banner
    const join = ease(0, 1, ride.company);
    // Over the last of the fall it finds the glass
    const aim = falling >= 0 ? ease(1.7, 0, at) : 0;
    const loose = join * (1 - aim);
    const beside = falling < 0 ? time : falling;
    const depth = -PAGE + NEARER;
    const goal = 0.4 + 0.5 * Math.sin(beside * 1.3) * (1 - aim);
    const y = ((shiftAt(at) + goal) * -depth) / PAGE;
    // On a tall page it keeps to the left of the frog
    const past = narrow ? ease(1.7, 0.8, Math.abs(at - STOPS.frog + 0.2)) : 0;
    const x = mix(home[0], 0.35 * Math.sin(beside * 1.9) - past * half * 0.3, join);
    cookie.position = d.vec3f(
      mix(x, milk.position.x, aim),
      mix(Math.min(home[1] + join * 1.5, y + 11), y, join),
      mix(mix(home[2], depth, join), milk.position.z, aim),
    );
    const size = narrow ? 0.85 : 1.25 * k;
    cookie.scale = mix(size * (1 + 0.12 * join), 0.8 * milk.scale, aim);
    state.drop = cookie.position.y;
    state.roll = time * 0.35 + 1.1 * Math.max(falling, 0) ** 1.5 + state.drift * 2;
    // It wheels as it falls, its face to the eye
    items.turn(
      ITEMS.cookie,
      0.25 + 0.25 * Math.sin(time * 1.4) * (1 - aim),
      0.1 - join * 0.42 - loose * 0.14 * Math.sin(time * 2.3),
      state.roll,
    );
  }
  // Which way is down in its own plane, for its front to glow
  cookie.size = d.vec4f(-cookie.right.y, -cookie.up.y, ride.char, 0);
}

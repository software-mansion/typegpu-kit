// The camera of the order: where it looks from second to second, and how large it prints

import { vec3n } from 'wgpu-matrix';
import { CUES, mix, smooth } from './cues.ts';
import type { Point } from './torus.ts';

/** How high it looks from: at the donut, at its box and along the planet's skyline. */
export const PITCH = { donut: 0.82, box: 0.6, road: 0.34 };
/** How much larger the characters of the terminal, the close-up and the crumb are. */
const PRINT = { terminal: 1.45, lip: 2.1, crumb: 1.45 };
/** Seconds it takes to come over when a hand takes the donut or lets it go. */
const TURNOVER = 0.3;

/** What the camera shows. */
interface Shot {
  readonly focus: Point;
  zoom: number;
  /** How much larger characters are printed. */
  print: number;
  /** How far the donut is from the screen's middle to its place beside the headline. */
  aside: number;
  /** Height above the counter, in radians. */
  pitch: number;
}

const shot = (): Shot => ({ focus: [0, 0, 0], zoom: 1, print: 1, aside: 0, pitch: PITCH.donut });

/** The shot of a moment of the order, with the box `riding` from 0, on the counter, to 1. */
function film(t: number, riding: number, out: Shot) {
  const { focus } = out;
  const lip = smooth(CUES.closer, CUES.close, t) * (1 - smooth(CUES.back, CUES.wide, t));
  // Down with the icing as it runs
  const down = mix(0.12, -0.24, smooth(CUES.close, CUES.back, t));
  vec3n.set(0.12 * lip, down * lip, 1.35 * lip, focus);
  const boxed = smooth(CUES.box, CUES.shut, t) * (1 - smooth(CUES.night, CUES.end, t));
  const drift = smooth(CUES.sprinkles, CUES.box, t) * (1 - smooth(CUES.box, CUES.shut, t));
  out.zoom = mix(mix(1, 0.8, boxed), 2.5, lip) * (1 + 0.1 * drift);
  const packed = smooth(CUES.box, CUES.shut, t) * (1 - smooth(CUES.arrive, CUES.open, t));
  out.pitch = mix(mix(PITCH.donut, PITCH.box, packed), PITCH.road, riding);
  if (riding > 0) {
    const meal = smooth(CUES.eating, CUES.eating + 0.35, t) * riding;
    vec3n.lerp(focus, [0.08 * meal, mix(1.32, 1.92, meal), -0.6], riding, focus);
    out.zoom = mix(mix(0.8, 1, riding), 1.62, meal);
  }
  const near = smooth(CUES.open + 0.15, CUES.open + 0.8, t) * (1 - smooth(CUES.night, CUES.end, t));
  vec3n.lerp(focus, [0, 0.1, 0], near, focus);
  out.zoom = mix(out.zoom, 2.1, near);
  // The old donut turns in the middle of its terminal
  const old = 1 - smooth(CUES.hit, CUES.hit + 0.55, t) + smooth(CUES.night + 0.1, CUES.end, t);
  out.aside = 1 - old;
  out.print = Math.max(
    mix(1, PRINT.lip, lip),
    mix(1, PRINT.crumb, near),
    mix(1, PRINT.terminal, old),
  );
}

/** The camera, easing over whenever the donut changes hands. */
export function createCamera() {
  const now = shot();
  const from = shot();
  const wanted = shot();
  let held = false;
  let since = TURNOVER;
  /** Comes over from here, whatever it is to show next. */
  const ease = () => {
    since = 0;
    Object.assign(from, now, { focus: [...now.focus] });
  };
  return {
    now: now as Readonly<Shot>,
    ease,

    update(dt: number, t: number, hands: boolean, riding: number) {
      if (hands !== held) {
        held = hands;
        ease();
      }
      if (hands) {
        vec3n.set(0, 0, 0, wanted.focus);
        wanted.zoom = wanted.print = wanted.aside = 1;
        wanted.pitch = PITCH.donut;
      } else film(t, riding, wanted);

      since += dt;
      const k = smooth(0, TURNOVER, since);
      vec3n.lerp(from.focus, wanted.focus, k, now.focus);
      for (const key of ['zoom', 'print', 'aside', 'pitch'] as const)
        now[key] = mix(from[key], wanted[key], k);
    },
  };
}

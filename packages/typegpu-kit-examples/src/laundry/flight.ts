// How the wind carries washing: up over the roofs, or past the camera, its message in sight

import { d } from 'typegpu';
import type { Layout } from './layout.ts';
import type { Garment } from './washing.ts';

/** How a flying piece lies: facing the street, rolling as it goes. */
export const lieOf = (g: Garment, i: number) => {
  const t = g.since;
  const lens = g.way === 'lens';
  const tumble = g.side * (0.15 + t * 0.2) + Math.sin(i * 2.4) * 0.25;
  // Never so far over that its message stops reading
  const roll = lens ? 0.3 + t * 0.12 : Math.min(Math.max(tumble, -0.5), 0.5);
  const turn = lens ? -0.2 : Math.sin(t * 2.2 + i) * 0.45;
  const tilt = lens ? -0.35 : -0.25 + Math.sin(t * 1.7 + i * 2) * 0.3;
  const [cr, sr] = [Math.cos(roll), Math.sin(roll)];
  return {
    right: d.vec3f(cr * Math.cos(turn), sr, -cr * Math.sin(turn)),
    up: d.vec3f(-sr, cr * Math.cos(tilt), Math.sin(tilt)),
  };
};

/** How a pegged piece lies in a gust: its hem lifted towards the street, never over its line. */
export const liftOf = (blowing: number, i: number, t: number) => {
  const lift = 0.3 + blowing * 0.55 + Math.sin(t * 7 + i * 2) * 0.12 * blowing;
  return { right: d.vec3f(1, 0, 0), up: d.vec3f(0, Math.cos(lift), -Math.sin(lift)) };
};

/** Where the wind carries a loose piece, and how fast it takes that on. */
export const carryOf = (g: Garment, i: number, eye: d.v3f, layout: Layout) => {
  const t = g.since;
  const from = layout.places[i]![1];
  if (g.way === 'lens') {
    // Past the camera's shoulder, close enough to feel, leaving the street in sight
    const rise = layout.passing.rise + Math.max(t - 0.6, 0) * 8;
    return d.vec4f((eye.x - layout.passing.left - from) * 1.5, rise, 2.6 + t * 9, 6);
  }
  const spin = Math.sin(t * 5 + i * 2);
  // Out past its neighbours, up between the houses, then away over the roofs
  return d.vec4f(
    g.side * layout.walls * 0.22 - from * 0.45 + spin * 0.9,
    1.9 + t * 1.5 + Math.cos(t * 4 + i) * 0.5,
    2.2 - t * 4.6,
    3,
  );
};

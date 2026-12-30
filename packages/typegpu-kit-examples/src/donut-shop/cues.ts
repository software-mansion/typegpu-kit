// The order's timetable: when each thing happens, what the app says to it and in which colours

import type { Point } from './torus.ts';

/** When each thing happens, in seconds from the prompt. */
export const CUES = {
  spout: -0.1,
  hit: 0.58,
  /** The stream has been round the ring and stays at the front, while the camera comes in. */
  front: 1.55,
  closer: 1.3,
  close: 1.8,
  poured: 2.2,
  back: 2.45,
  wide: 2.85,
  sprinkles: 2.6,
  sprinkled: 3.45,
  bite: 3.85,
  another: 4.3,
  box: 4.8,
  shut: 5.18,
  ride: 5.4,
  eating: 5.95,
  arrive: 7.15,
  open: 7.55,
  night: 8.9,
  end: 9.5,
};

/** Page colours. */
export const PAGES = {
  night: [0.035, 0.043, 0.05],
  mint: [0.72, 0.93, 0.87],
  butter: [1, 0.87, 0.5],
  rose: [1, 0.8, 0.86],
} as const satisfies Record<string, Point>;
/** A page's colour. */
export type Page = readonly [number, number, number];

export const FLAVOURS = {
  strawberry: [1, 0.43, 0.7],
  chocolate: [0.38, 0.17, 0.12],
  pistachio: [0.6, 0.83, 0.32],
  blueberry: [0.44, 0.4, 0.96],
} as const satisfies Record<string, Point>;
export type Flavour = keyof typeof FLAVOURS;

/** What the app says: a headline over up to two lines, and the news under it. */
export interface Status {
  readonly title: string;
  readonly news: string;
}
export const SAYS = {
  waiting: { title: '', news: '' },
  icing: { title: 'Icing it', news: 'Order 0x2A. ETA 14 min' },
  sprinkles: { title: 'Adding\npunctuation', news: 'ETA 14 min' },
  bites: { title: 'Quality\ncontrol', news: 'ETA 19 min. Sorry.' },
  boxed: { title: 'Boxed.\nMostly.', news: 'ETA 9 min' },
  eating: { title: 'Driver is\neating it', news: 'ETA, honestly, never' },
  open: { title: 'Enjoy your\ncrumb', news: 'Delivered. Rate your donut: *....' },
  hands: { title: 'Your order', news: 'Drag to pour. Tap to bite.' },
  gone: { title: 'You ate it', news: 'Sending the rest' },
} satisfies Record<string, Status>;

export const smooth = (from: number, to: number, t: number) => {
  const s = Math.min(1, Math.max(0, (t - from) / (to - from)));
  return s * s * (3 - 2 * s);
};
/** Runs past its goal and settles, for things that land. */
export const land = (from: number, to: number, t: number) => {
  const s = Math.min(1, Math.max(0, (t - from) / (to - from)));
  return 1 - Math.exp(-6 * s) * Math.cos(s * 9) * (1 - s);
};
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;

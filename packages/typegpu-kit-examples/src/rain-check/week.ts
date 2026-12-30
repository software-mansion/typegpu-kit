// The week: its page, its meetings and who sits in them. Plain data, without the GPU

import { srgbToLinear } from '@typegpu/color';
import { d } from 'typegpu';

/** The page inside the rim, in day columns: a day is 1 unit wide. */
export const PAGE = { width: 8, depth: 5.2 } as const;
/** Water cells across and down the page. */
export const CELLS = { x: 640, z: 416 } as const;
/** The edge of a water cell. */
export const CELL = PAGE.width / CELLS.x;

/** Where Monday starts, where nine o'clock is and how deep an hour. */
export const GRID = { left: -3.42, top: -2.3, hour: 0.565, from: 9, hours: 8 } as const;
export const DAYS = ['MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN'] as const;
/** The Monday the first week starts on, a day of March, and that week's number. */
export const FIRST = { day: 16, week: 12 } as const;

/** The front edge the week spills over, and the spout in it. */
export const LIP = { from: 2.36, height: 0.29 } as const;
export const SPOUT = { x: -0.42, half: 0.66, height: 0.1 } as const;

const ink = (hex: string) => {
  const channel = (at: number) => Number.parseInt(hex.slice(at, at + 2), 16) / 255;
  return srgbToLinear(d.vec3f(channel(0), channel(2), channel(4)));
};

export const INKS = {
  tomato: ink('e8442f'),
  tangerine: ink('ef6c0c'),
  banana: ink('f9bd12'),
  basil: ink('159a63'),
  peacock: ink('1c8fe3'),
  blueberry: ink('4353d6'),
  grape: ink('9240cf'),
  flamingo: ink('f0609a'),
} as const;

export interface Meeting {
  /** Its title, broken where the block needs it. */
  readonly title: string;
  readonly day: number;
  /** How many days it takes. Default 1. */
  readonly days?: number;
  readonly from: number;
  readonly hours: number;
  readonly height: number;
  /** How deep it floats: the first to lift are the lightest. */
  readonly draft: number;
  readonly ink: keyof typeof INKS;
  /** How many sit in it. */
  readonly people: number;
  /** Whether its title fills it, without its times. */
  readonly loud?: boolean;
}

/** The meeting nobody can get past, first in the list. */
export const SYNC = 0;
/** The meeting that always comes back. */
export const DUCK = 1;
/** The first to float, with the clearest water before it. */
export const STAR = 11;
/** Whoever naps on Saturday brings a swimming ring. */
export const NAP = 15;

export const MEETINGS: readonly Meeting[] = [
  {
    title: 'Weekly sync\nabout the sync',
    day: 2,
    days: 2,
    from: 12.5,
    hours: 3,
    height: 0.62,
    draft: 0.25,
    ink: 'tomato',
    people: 5,
  },
  {
    title: 'Stand-up',
    day: 0,
    from: 9,
    hours: 1,
    height: 0.42,
    draft: 0.13,
    ink: 'banana',
    people: 0,
  },
  {
    title: 'Quick 5 min',
    day: 0,
    from: 10.25,
    hours: 2.25,
    height: 0.5,
    draft: 0.21,
    ink: 'peacock',
    people: 1,
  },
  {
    title: 'Circle back',
    day: 0,
    from: 13,
    hours: 1.5,
    height: 0.4,
    draft: 0.17,
    ink: 'flamingo',
    people: 1,
  },
  {
    title: 'Deck about\nthe deck',
    day: 0,
    from: 15,
    hours: 1.75,
    height: 0.56,
    draft: 0.23,
    ink: 'grape',
    people: 1,
  },
  {
    title: 'Pre-meeting',
    day: 1,
    from: 9,
    hours: 1.25,
    height: 0.38,
    draft: 0.15,
    ink: 'basil',
    people: 1,
  },
  {
    title: 'Meeting',
    day: 1,
    from: 10.5,
    hours: 1.75,
    height: 0.56,
    draft: 0.21,
    ink: 'blueberry',
    people: 1,
  },
  {
    title: 'Post-meeting',
    day: 1,
    from: 12.5,
    hours: 1.25,
    height: 0.4,
    draft: 0.16,
    ink: 'basil',
    people: 1,
  },
  {
    title: 'Touch base',
    day: 1,
    from: 14.75,
    hours: 1.75,
    height: 0.46,
    draft: 0.18,
    ink: 'peacock',
    people: 1,
  },
  {
    title: '1:1\n(6 people)',
    day: 2,
    from: 9,
    hours: 1.5,
    height: 0.48,
    draft: 0.18,
    ink: 'grape',
    people: 2,
  },
  {
    title: 'Synergy',
    day: 2,
    from: 10.75,
    hours: 1.25,
    height: 0.38,
    draft: 0.17,
    ink: 'flamingo',
    people: 1,
  },
  {
    title: 'Could be\nan email',
    day: 4,
    from: 11,
    hours: 2.25,
    height: 0.46,
    draft: 0.095,
    ink: 'tangerine',
    people: 1,
    loud: true,
  },
  {
    title: 'Follow-up',
    day: 3,
    from: 15.75,
    hours: 1,
    height: 0.36,
    draft: 0.13,
    ink: 'flamingo',
    people: 1,
  },
  {
    title: 'No-meeting day\nplanning',
    day: 4,
    from: 9,
    hours: 1.75,
    height: 0.5,
    draft: 0.19,
    ink: 'basil',
    people: 1,
  },
  {
    title: 'All hands',
    day: 3,
    from: 9.75,
    hours: 2.25,
    height: 0.58,
    draft: 0.24,
    ink: 'blueberry',
    people: 2,
  },
  {
    title: 'Nap\n(tentative)',
    day: 5,
    from: 14,
    hours: 1.5,
    height: 0.32,
    draft: 0.13,
    ink: 'flamingo',
    people: 1,
  },
  {
    title: 'Sunday dread',
    day: 6,
    from: 15.5,
    hours: 1.25,
    height: 0.4,
    draft: 0.16,
    ink: 'grape',
    people: 1,
  },
];

export const COUNT = MEETINGS.length;

/** The gap kept round a meeting in its slot. */
const GAP = 0.05;

/** A meeting's slot on the page: its middle and half size. */
export function slotOf({ day, days = 1, from, hours }: Meeting) {
  return {
    x: GRID.left + day + days / 2,
    z: GRID.top + (from - GRID.from + hours / 2) * GRID.hour,
    halfX: days / 2 - GAP,
    halfZ: (hours * GRID.hour) / 2 - GAP / 2,
  };
}

const clockOf = (hour: number) => {
  const minutes = Math.round((hour % 1) * 60);
  return `${Math.floor(hour)}:${String(minutes).padStart(2, '0')}`;
};

export const timesOf = ({ from, hours }: Meeting) => `${clockOf(from)} - ${clockOf(from + hours)}`;

/** Slots left free, sunk a little into the page so that water finds them: left, top, right, bottom. */
export const HOLLOWS = [
  [5.04, 9, 5.96, 13.75],
  [5.04, 15.75, 5.96, 16.9],
  [6.04, 9, 6.96, 15.25],
  [4.04, 13.5, 4.96, 16.9],
  [2.04, 15.75, 2.96, 16.9],
].map(([left = 0, top = 0, right = 0, bottom = 0]) => ({
  x: GRID.left + (left + right) / 2,
  z: GRID.top + ((top + bottom) / 2 - GRID.from) * GRID.hour,
  halfX: (right - left) / 2,
  halfZ: ((bottom - top) / 2) * GRID.hour,
}));

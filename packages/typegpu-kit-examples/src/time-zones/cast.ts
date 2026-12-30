// The nine colleagues, west to east: where each lives, which way the window faces, and what the
// day holds hour by hour. Reads no GPU

/** What a colleague is up to, each a pose in `acting.ts`. */
export type Act =
  | 'asleep'
  | 'yawn'
  | 'coffee'
  | 'work'
  | 'shades'
  | 'party'
  | 'dog'
  | 'free'
  | 'cheers';

/** From this local hour on, until the next line: the act, its caption, and the answer when asked. */
type Line = readonly [from: number, act: Act, says: string, answers: string];

/** What someone says on days with a midnight sun, by what they say on others. */
const MIDNIGHT_SUN: Readonly<Record<string, string>> = {
  'cannot sleep': 'what is night?',
  'sleeping in': 'asleep in broad day',
  'still up': 'still sunny',
  'replied at once': 'next sunset: August',
};

export interface Colleague {
  readonly city: string;
  /** The city's three letters, where there is no room for more. */
  readonly code: string;
  /** Degrees north and east. */
  readonly place: readonly [north: number, east: number];
  /** Hours ahead of UTC in winter and in summer, by the northern months. */
  readonly offset: readonly [january: number, june: number];
  /** The bearing the window faces, in degrees clockwise from north. */
  readonly faces: number;
  /** The sun's height in degrees when they reply, each at another moment of a dusk or a dawn. */
  readonly golden: number;
  /** The side of the window the desk is on, which leaves the other to the sun. */
  readonly sits: 'left' | 'right';
  /** Linear-light colours are made from these. */
  readonly skin: string;
  readonly shirt: string;
  readonly hair: string;
  /** Of the nightcap, the mug and the lamp. */
  readonly trim: string;
  /** How they take the news that there is no meeting. */
  readonly relieved: readonly [act: Act, says: string];
  readonly day: readonly Line[];
}

export const CAST: readonly Colleague[] = [
  {
    city: 'Honolulu',
    code: 'HNL',
    place: [21.31, -157.86],
    offset: [-10, -10],
    faces: 264,
    golden: 1.2,
    sits: 'left',
    skin: '#c98a5e',
    shirt: '#ff6f59',
    hair: '#2b1d1a',
    trim: '#1fa7a0',
    relieved: ['shades', 'gone swimming'],
    day: [
      [0, 'asleep', 'fast asleep', 'no.'],
      [6, 'yawn', 'not before the surf', 'surf first.'],
      [8, 'coffee', 'first coffee', 'mm?'],
      [10, 'work', 'free', 'hey!'],
      [17, 'party', 'gone to the beach', 'aloha!'],
      [22, 'asleep', 'fast asleep', 'no.'],
    ],
  },
  {
    city: 'New York',
    code: 'NYC',
    place: [40.71, -74.01],
    offset: [-5, -4],
    faces: 90,
    golden: 3,
    sits: 'right',
    skin: '#f0c3a0',
    shirt: '#3056d3',
    hair: '#8c3b1f',
    trim: '#ffc531',
    relieved: ['asleep', 'back to bed'],
    day: [
      [0, 'asleep', 'asleep at the desk', 'five more...'],
      [6, 'yawn', 'five more minutes', 'five more.'],
      [7.5, 'coffee', 'third coffee', 'WHAT.'],
      [10, 'work', 'free', 'hey!'],
      [18, 'coffee', 'ninth coffee', 'HELLO.'],
      [20, 'yawn', 'fading', 'so tired.'],
      [22.5, 'asleep', 'asleep at the desk', 'five more...'],
    ],
  },
  {
    city: 'Rio',
    code: 'RIO',
    place: [-22.91, -43.17],
    offset: [-3, -3],
    faces: 20,
    golden: 4.5,
    sits: 'left',
    skin: '#9a6544',
    shirt: '#ffd23f',
    hair: '#1d1413',
    trim: '#ee4266',
    relieved: ['party', 'replied: yay'],
    day: [
      [0, 'party', 'it is Friday', 'woo!'],
      [2, 'asleep', 'asleep in shoes', 'shh.'],
      [7.5, 'yawn', 'never again', 'too loud.'],
      [9, 'work', 'free', 'hey!'],
      [17, 'party', 'it is Friday', 'woo!'],
    ],
  },
  {
    city: 'Lisbon',
    code: 'LIS',
    place: [38.72, -9.14],
    offset: [0, 1],
    faces: 265,
    golden: -1.6,
    sits: 'left',
    skin: '#e8b48c',
    shirt: '#f4efe4',
    hair: '#4a2c20',
    trim: '#2f6fed',
    relieved: ['free', 'will reply later'],
    day: [
      [0, 'asleep', 'fast asleep', 'no.'],
      [7, 'yawn', 'one eye open', 'is it Monday?'],
      [8.5, 'coffee', 'second coffee', 'mm?'],
      [10, 'work', 'free', 'hey!'],
      [19, 'yawn', 'done for today', 'I left.'],
      [22, 'asleep', 'fast asleep', 'no.'],
    ],
  },
  {
    city: 'Svalbard',
    code: 'LYR',
    place: [78.22, 15.65],
    offset: [1, 2],
    faces: 18,
    golden: 3,
    sits: 'right',
    skin: '#f6d2ba',
    shirt: '#e4572e',
    hair: '#e9b44c',
    trim: '#5b8e7d',
    relieved: ['shades', 'replied at once'],
    day: [
      [0, 'shades', 'cannot sleep', 'you too?'],
      [4, 'asleep', 'sleeping in', 'too bright.'],
      [10, 'yawn', 'what day is it?', 'what day?'],
      [11.5, 'work', 'free', 'hey!'],
      [20, 'shades', 'still up', 'sunny!'],
    ],
  },
  {
    city: 'Nairobi',
    code: 'NBO',
    place: [-1.29, 36.82],
    offset: [3, 3],
    faces: 258,
    golden: 2.4,
    sits: 'left',
    skin: '#8f5c43',
    shirt: '#17a398',
    hair: '#171212',
    trim: '#ff9f1c',
    relieved: ['dog', 'good dog'],
    day: [
      [0, 'asleep', 'fast asleep', 'no.'],
      [6, 'yawn', 'up with the birds', 'chirp.'],
      [7.5, 'work', 'free', 'hey!'],
      [13, 'dog', 'the dog is free', 'woof.'],
      [18, 'yawn', 'the dog is tired', 'the dog: no.'],
      [21, 'asleep', 'fast asleep', 'no.'],
    ],
  },
  {
    city: 'Kathmandu',
    code: 'KTM',
    place: [27.72, 85.32],
    offset: [5.75, 5.75],
    faces: 95,
    golden: 0.6,
    sits: 'right',
    skin: '#c68f66',
    shirt: '#a4243b',
    hair: '#201718',
    trim: '#f6ae2d',
    relieved: ['cheers', 'more tea'],
    day: [
      [0, 'asleep', 'fast asleep', 'no.'],
      [5, 'yawn', 'sunrise yoga', 'ommm.'],
      [6.5, 'coffee', 'butter tea', 'tea?'],
      [9, 'work', 'free', 'hey!'],
      [18, 'yawn', '15 minutes off', '15 past?'],
      [20.5, 'asleep', 'fast asleep', 'no.'],
    ],
  },
  {
    city: 'Tokyo',
    code: 'TYO',
    place: [35.68, 139.69],
    offset: [9, 9],
    faces: 281,
    golden: -3.2,
    sits: 'left',
    skin: '#f2cba6',
    shirt: '#6c4ab6',
    hair: '#15151c',
    trim: '#f25f5c',
    relieved: ['free', 'can go home'],
    day: [
      [0, 'asleep', 'asleep on the G key', 'gggg.'],
      [7, 'yawn', 'one more dream', 'no, dream.'],
      [8.5, 'work', 'free', 'hey!'],
      [19, 'coffee', 'last train missed', 'help.'],
      [21.5, 'yawn', 'typing with one eye', 'yes. zzz.'],
      [23, 'asleep', 'asleep on the G key', 'gggg.'],
    ],
  },
  {
    city: 'Auckland',
    code: 'AKL',
    place: [-36.85, 174.76],
    offset: [13, 12],
    faces: 21,
    golden: 2.6,
    sits: 'left',
    skin: '#d9a066',
    shirt: '#2e4057',
    hair: '#5c4033',
    trim: '#66d7d1',
    relieved: ['cheers', 'back to the weekend'],
    day: [
      [0, 'coffee', 'it is Saturday here', 'Saturday.'],
      [1, 'asleep', 'fast asleep', 'no.'],
      [6.5, 'yawn', 'too early', 'too early.'],
      [8, 'coffee', 'flat white', 'flat what?'],
      [9.5, 'work', 'free', 'hey!'],
      [17, 'party', 'the weekend is on', 'cheers!'],
      [22.5, 'coffee', 'one last thing', 'one sec.'],
    ],
  },
];

/** Whether someone doing this can take the call. */
export const joins = (act: Act): boolean =>
  act === 'work' || act === 'coffee' || act === 'shades' || act === 'dog';

/** The local time in hours, from 0 to 24, at an hour UTC on a day of the year. */
export function localHour(who: Colleague, hour: number, day: number): number {
  // Clocks change around the equinoxes, close enough for a meeting nobody will attend
  const summer = day > 87 && day < 298;
  return (((hour + who.offset[summer ? 1 : 0]) % 24) + 24) % 24;
}

/** What a colleague is doing at a local hour, and what the caption says. */
export function doing(who: Colleague, local: number): Line {
  let now = who.day[0]!;
  for (const line of who.day) if (local >= line[0]) now = line;
  return now;
}

/** A caption, which knows whether the sun is up all day. */
export const saying = (says: string, midnightSun: boolean): string =>
  (midnightSun ? MIDNIGHT_SUN[says] : undefined) ?? says;

/** An answer to being asked `times` in a row, louder each time. */
export function louder(answer: string, times: number): string {
  if (times < 2) return answer;
  if (times < 3) return answer[0]!.toUpperCase() + answer.slice(1);
  return `${answer.replace(/[.?!]+$/, '').toUpperCase()}!`;
}

/** The middle of the longest time of a day when the most can join, and someone who can't. */
export function bestOf(day: number): { hour: number; count: number; missing: number } {
  const slots = 96;
  const free = Array.from({ length: slots }, (_, slot) =>
    CAST.map((who) => joins(doing(who, localHour(who, ((slot + 0.5) * 24) / slots, day))[1])),
  );
  const counts = free.map((row) => row.filter(Boolean).length);
  const count = Math.max(...counts);
  let from = 0;
  let long = 0;
  for (let slot = 0; slot < slots; slot++) {
    let run = 0;
    while (run < slots && counts[(slot + run) % slots] === count) run++;
    if (run > long) [from, long] = [slot, run];
  }
  const middle = (from + long / 2) % slots;
  return {
    hour: (middle * 24) / slots,
    count,
    missing: Math.max(0, free[Math.floor(middle)]!.indexOf(false)),
  };
}

const two = (n: number) => String(n).padStart(2, '0');

/** `13:45` of 13.75 hours. */
export function clockFace(hours: number): string {
  const minutes = Math.floor((((hours % 24) + 24) % 24) * 60 + 0.01) % 1440;
  return `${two(Math.floor(minutes / 60))}:${two(minutes % 60)}`;
}

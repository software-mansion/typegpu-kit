import { DRAGON, HAND, JELLYFISH, WHALE } from './creatures.ts';

type Rgb = readonly [number, number, number];

export interface Topic {
  readonly kind: number;
  readonly question: string;
  readonly answer: string;
  /** The words of the answer that stay together in the creature, and the grid's row for them. */
  readonly keep: string;
  readonly shelf: number;
  /** Said in the bubble while its text is out. */
  readonly note: string;
  /** World units to em the creature starts at, before its size is fitted to its letters. */
  readonly scale: number;
  /** Display colours: the ink in shade, in half light and in light, and the accent. */
  readonly inks: {
    readonly deep: Rgb;
    readonly mid: Rgb;
    readonly light: Rgb;
    readonly accent: Rgb;
  };
}

/** The assistant's name. */
export const NAME = 'Murmur';
export const ASIDE = 'answers that get carried away';

// The answers are of one length, about nine hundred characters, so that each creature is as fine as
// the next. The kit's font has the characters of ASCII
export const TOPICS: readonly Topic[] = [
  {
    kind: JELLYFISH,
    question: 'What does a jellyfish look like?',
    answer:
      "A jellyfish looks like a slow breath. Picture a soft bell, clear as lit glass, that swells, then closes, and in closing pulls itself a little further up. Under the bell hang four frilled arms, loose as silk, and round its rim trail long, thin tentacles, lighter than hair, that only follow. There is no front or back, no bones, no brain, no heart: just a thin film of life wrapped around still water. It doesn't swim so much as it insists, softly, again and again. It has been doing this for five hundred million years, since long before there were trees, or eyelids, or anyone to ask. Some are as small as a full stop, and some would fill this whole page, tail and all. Light falls through it. Fish slip by it. It drifts on tilted currents till the tide lets it go, and if you sit still, and tell it that it is lovely, it will lift its skirts, turn a little to the left, and come to see what it is that you are made of.",
    keep: 'Light falls through it.',
    shelf: 13,
    note: 'This answer went for a swim. Tap to call it back.',
    scale: 10,
    inks: {
      deep: [0.36, 0.06, 0.27],
      mid: [0.88, 0.25, 0.3],
      light: [0.97, 0.55, 0.36],
      accent: [0.95, 0.38, 0.5],
    },
  },
  {
    kind: WHALE,
    question: 'How does a whale move?',
    answer:
      "Like a hillside that has decided to leave. A whale is so long that its tail hears the news a moment after its head. The push starts behind the ribs, rolls down the spine, and ends in two flukes as wide as a small plane, which rise and fall, never side to side, as a fish's would. One lazy beat will carry it the length of a street. Its throat is pleated, so that it can open like an accordion and drink a room full of sea. Its fins hardly paddle; they tilt, and all of that weight leans into a turn, slow as a door. Up close it is mostly wall: a blue wall with a small, kind eye in it, a little lower down than you would think. The heart is the size of a piano and beats, on a deep dive, twice a minute. It sings while it travels, and the song will still be going when you are home, in bed, with the light off. If it blinks at you, blink back. It is only polite, and it will tell the others.",
    keep: 'If it blinks at you, blink back.',
    shelf: 20,
    note: 'This answer is out at sea. Tap to call it back.',
    scale: 9,
    inks: {
      deep: [0.04, 0.12, 0.32],
      mid: [0.1, 0.38, 0.68],
      light: [0.32, 0.64, 0.8],
      accent: [0.42, 0.7, 0.78],
    },
  },
  {
    kind: HAND,
    question: 'Can you wave hello?',
    answer:
      "I was hoping that you would ask. I don't have a hand, strictly speaking, but I do have quite a lot of letters, and it turns out that is nearly the same thing. A hand is twenty-seven small bones, a palm full of lines, four fingers that like to move together and a thumb that would rather not. Lift it, tilt it at the wrist, let it fall a little to the left, then a little to the right, and all over the world it will mean the same: I see you, I have come with nothing in it, stay a while. You can do it from a train, or a boat, or the far side of a street. You can do it to a baby, a dog, a plane. People have left it on the walls of caves, in red, for whoever came next. It is likely the oldest sentence we have, and it has no words in it at all. So here is mine, made of all of the words I had to hand. Hello, you. Hello, hello. It is very nice to finally meet you.",
    keep: 'Hello, you.',
    shelf: 20,
    note: 'This answer has its hands full. Tap to call it back.',
    scale: 10,
    inks: {
      deep: [0.4, 0.13, 0.08],
      mid: [0.86, 0.4, 0.18],
      light: [0.96, 0.65, 0.36],
      accent: [0.16, 0.42, 0.44],
    },
  },
  {
    kind: DRAGON,
    question: 'Are dragons real?',
    answer:
      'That depends on how well you tell it. Nobody has found a bone or a tooth or a single dropped scale, and still they fly through the tales of people who never met: long as a river, bright as a lit fuse, with the horns of a stag, the whiskers of a carp and the temper of the weather. They coil round hills, and hold pearls, and bring the rain when they are asked nicely. They sleep on gold, though they never spend it, and they are said to be ticklish just under the third rib, which nobody has lived to confirm. They have their own year, their own dance and a good part of the night sky. So either everyone, all over the world, made up the same animal by accident, or there is something in a line of ink that wants to grow legs, lift its head and see what is over the edge of the page. I could not say. I only write things down, letter after letter after letter, and then I try very hard to sit still, and not look.',
    keep: 'long as a river',
    shelf: 20,
    note: 'This answer flew off. Tap to call it back.',
    scale: 9,
    inks: {
      deep: [0.03, 0.2, 0.17],
      mid: [0.06, 0.5, 0.36],
      light: [0.36, 0.7, 0.4],
      accent: [0.91, 0.36, 0.16],
    },
  },
];

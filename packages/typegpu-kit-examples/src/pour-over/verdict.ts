import { LOST } from './story.ts';

// The tasting notes

export interface Note {
  readonly score: number;
  readonly title: string;
  readonly line: string;
}

/** What a brew is judged by. */
export interface Cup {
  /** Water poured. */
  readonly grams: number;
  /** How unevenly it went through the bed, from 0. */
  readonly uneven: number;
  /** Seconds that whoever poured kept the stream on the house and on the boat. */
  readonly houseStruck: number;
  readonly boatStruck: number;
}

/**
 * The tasting note, honest to a fault. `round` picks a wording, and `played` tells a brew by hand
 * from one that the app poured itself.
 */
export function noteOf(cup: Cup, round: number, played: boolean): Note {
  const { grams, houseStruck, boatStruck, uneven } = cup;
  const pick = (lines: readonly (readonly [string, string])[]) => lines[round % lines.length]!;
  // Slow circles wet the bed to about 0.4, and a stream held still leaves it past 1
  const even = Math.min(1, Math.max(0, 1.3 - uneven * 1.2));
  const strength = Math.min(1, grams / 190) * Math.min(1, 380 / Math.max(grams, 1));
  const best = Math.round(34 + 65 * even * strength);
  const note = (most: number, [title, line]: readonly [string, string]): Note => ({
    score: Math.max(3, Math.min(most, best)),
    title,
    line,
  });

  if (played && houseStruck > LOST) {
    return note(
      12,
      pick([
        ['You aimed.', 'Brick, plaster, and a letter from his lawyer.'],
        ['Again?', 'He has started parking the house elsewhere.'],
      ]),
    );
  }
  if (grams < 70) return note(31, ['Damp.', 'Notes of dust, and of giving up.']);
  if (played && boatStruck > 0.9) {
    return note(38, ['Personal.', 'Bright acidity. He was sitting right there.']);
  }
  if (grams > 400) return note(47, ['A lake.', 'Mostly lake. He has asked for a motor.']);
  if (!played) {
    return note(
      64,
      pick([
        ['Full-bodied.', "Cedar, dark chocolate, and somebody's roof."],
        ['Structural.', 'Warm lamplight, brick, a hint of chimney.'],
        ['Decent.', 'Toffee, red apple, and one damp fisherman.'],
      ]),
    );
  }
  if (even < 0.45) {
    return note(
      58,
      pick([
        ['Channelled.', 'It all left by one hole. So would I.'],
        ['Hollow.', 'Sour, then bitter, then gone.'],
      ]),
    );
  }
  if (best >= 80) {
    return note(
      99,
      pick([
        ['Transcendent.', 'Apricot, jasmine, a standing ovation.'],
        ['Oh, wow.', 'Peach, bergamot. He wept into the boat.'],
      ]),
    );
  }
  return note(
    79,
    pick([
      ['Drinkable.', 'Hazelnut, brown sugar, wet oars.'],
      ['Decent.', 'Toffee, red apple, and one damp fisherman.'],
    ]),
  );
}

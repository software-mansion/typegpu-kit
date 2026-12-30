// What the busts' faces can say, as numbers the marble is bent by, and how they react to a tap

/** A face's expression. Each member adds its own resting lids to these. */
export interface Mood {
  /** Brows' lift on the viewer's left and right, in head units, and their slant toward a scowl. */
  browL: number;
  browR: number;
  slant: number;
  /** How far the mouth's corners sink, below 0 for a smile, and how open it is. */
  sour: number;
  open: number;
  /** Air in the cheeks. */
  puff: number;
  /** Upper lids over their rest, in radians, and how far the lower ones come up. */
  lidL: number;
  lidR: number;
  squint: number;
  /** How wide the pupils are over their rest. */
  pupil: number;
}

export const calm: Mood = {
  browL: 0,
  browR: 0,
  slant: 0,
  sour: 0,
  open: 0,
  puff: 0,
  lidL: 0,
  lidR: 0,
  squint: 0,
  pupil: 1,
};
const mood = (parts: Partial<Mood>): Mood => ({ ...calm, ...parts });

export const MOODS = {
  calm,
  /** One brow up, the other eye half shut. */
  doubt: mood({ browR: 0.18, browL: -0.04, lidL: -0.24, lidR: 0.14, sour: 0.03 }),
  asleep: mood({ lidL: -0.9, lidR: -0.9, squint: 0.05, sour: 0.02 }),
  /** One eye open, to see who it is. */
  waking: mood({ browR: 0.2, browL: -0.04, lidL: -0.9, lidR: 0.06, sour: 0.05 }),
  startled: mood({ browL: 0.12, browR: 0.12, lidL: 0.2, lidR: 0.2, squint: -0.1, pupil: 0.72 }),
  amused: mood({ browL: 0.04, browR: 0.08, sour: -0.05, squint: 0.16, lidL: -0.05, lidR: -0.05 }),
  scowl: mood({ slant: 0.5, browL: -0.04, browR: -0.04, lidL: -0.12, lidR: -0.12, sour: 0.04 }),
  sulk: mood({ slant: 0.45, sour: 0.075, puff: 0.075, lidL: -0.2, lidR: -0.2, squint: 0.1 }),
  tickled: mood({ browL: 0.12, browR: 0.12, slant: -0.4, lidL: -0.3, lidR: -0.3, open: 0.5 }),
  sneezing: mood({ slant: 0.6, lidL: -0.9, lidR: -0.9, squint: 0.2, open: 1 }),
  cool: mood({ browL: 0.03, browR: 0.1, sour: -0.055 }),
} satisfies Record<string, Mood>;

export type MoodName = keyof typeof MOODS;

/** What a tap sets off, by turns. */
export const REACTIONS = ['sulk', 'sneeze', 'shades'] as const;
export type Reaction = (typeof REACTIONS)[number];

/** What a reaction asks of its member at a time: a mood, and where the head goes instead. */
export interface Act {
  readonly mood: MoodName;
  /** Yaw and pitch the head takes, or none to go on looking. */
  readonly turn?: readonly [number, number];
  /** Whether the eyes go with the head, away from what they watched. */
  readonly away?: boolean;
  /** Height of the sunglasses over the nose, in head units, or none. */
  readonly shades?: number;
  /** What its presence line says it is up to, and what it says out loud. */
  readonly does?: string;
  readonly says?: string;
}

/** Seconds from the tap until the sneeze goes off, and until the glasses land. */
export const SNEEZE_AT = 0.85;
export const LANDED = 0.42;
/** Seconds each reaction takes, and the last of them in which glasses leave. */
export const LENGTHS: Record<Reaction, number> = { sulk: 4.4, sneeze: 2.6, shades: 3.2 };
export const LEAVING = 0.4;

/** What a member does `t` seconds after a tap, or none once it is over it. `side` is away from the tap. */
export function act(reaction: Reaction, t: number, side: number): Act | undefined {
  if (t > LENGTHS[reaction]) return undefined;
  if (reaction === 'sulk') {
    if (t < 2.7)
      return { mood: 'sulk', turn: [side * 0.95, -0.12], away: true, does: 'left the chat' };
    // A look back, to see whether it worked
    if (t < 3.5) return { mood: 'sulk', turn: [side * 0.8, -0.05], does: 'left the chat' };
    return { mood: 'doubt', does: 'rejoined' };
  }
  if (reaction === 'sneeze') {
    if (t < SNEEZE_AT - 0.1)
      return { mood: 'tickled', turn: [0, -0.34], away: true, says: 'ah... ah...' };
    if (t < SNEEZE_AT + 0.35)
      return { mood: 'sneezing', turn: [0, 0.16], away: true, says: 'CHOO!' };
    return { mood: 'startled', says: 'excuse me' };
  }
  const left = LENGTHS.shades - t;
  if (t < LANDED) return { mood: 'startled', shades: 1.5 * (1 - (t / LANDED) ** 2) };
  const since = t - LANDED;
  const bounce = 0.16 * Math.abs(Math.sin(since * 13)) * Math.exp(-since * 7);
  // Down the nose for a look over the rims, then back up
  const peek = since > 1.35 && since < 2.2 ? -0.13 : 0;
  const leaving = left < LEAVING ? 2.6 * (1 - left / LEAVING) ** 2 : 0;
  return {
    mood: peek ? 'doubt' : 'cool',
    ...(since < 1.4 && { turn: [side * 0.25, -0.2] as const }),
    does: 'too cool to reply',
    shades: bounce + peek + leaving,
  };
}

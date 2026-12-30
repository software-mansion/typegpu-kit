// How the cat holds itself when it stands, slinks, sits, sleeps and stretches

/** How the cat holds itself, in board units over the floor and along the trail. */
export interface Posture {
  readonly hips: number;
  readonly middle: number;
  readonly chest: number;
  /** Trail from the hips to the chest. */
  readonly long: number;
  /** The head over and ahead of the chest. */
  readonly over: number;
  readonly ahead: number;
  /** The tail: up like a question mark, or laid around the paws. The rest drags. */
  readonly lift: number;
  readonly wrap: number;
}

export const POSTURES = {
  stand: {
    hips: 0.32,
    middle: 0.31,
    chest: 0.32,
    long: 0.42,
    over: 0.17,
    ahead: 0.16,
    lift: 0.85,
    wrap: 0,
  },
  slink: {
    hips: 0.33,
    middle: 0.27,
    chest: 0.27,
    long: 0.46,
    over: 0.12,
    ahead: 0.2,
    lift: 0.2,
    wrap: 0,
  },
  sit: {
    hips: 0.14,
    middle: 0.22,
    chest: 0.32,
    long: 0.21,
    over: 0.21,
    ahead: 0.05,
    lift: 0,
    wrap: 1,
  },
  /** Sits with its tail still where it came from. */
  smug: {
    hips: 0.14,
    middle: 0.22,
    chest: 0.32,
    long: 0.21,
    over: 0.2,
    ahead: 0.05,
    lift: 0,
    wrap: 0,
  },
  perch: {
    hips: 0.15,
    middle: 0.23,
    chest: 0.32,
    long: 0.3,
    over: 0.2,
    ahead: 0.04,
    lift: 0,
    wrap: 1,
  },
  sleep: {
    hips: 0.15,
    middle: 0.17,
    chest: 0.14,
    long: 0.32,
    over: 0.09,
    ahead: 0.08,
    lift: 0,
    wrap: 1,
  },
  long: {
    hips: 0.28,
    middle: 0.27,
    chest: 0.27,
    long: 3.35,
    over: 0.16,
    ahead: 0.17,
    lift: 0.9,
    wrap: 0,
  },
} satisfies Record<string, Posture>;
export type PostureName = keyof typeof POSTURES;

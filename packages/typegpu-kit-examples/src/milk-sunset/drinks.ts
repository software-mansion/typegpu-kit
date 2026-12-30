// The menu: four drinks, named for the skies they make. Plain data

export interface Drink {
  readonly name: string;
  /** What is in it, under its name. */
  readonly line: string;
  /** Drops of milk, and how strong each is. */
  readonly drops: number;
  readonly dose: number;
  /** Fat in the milk, as a share of its fine particles. */
  readonly fat: number;
  /** Crème de violette, as optical depth a unit. */
  readonly violet: number;
  /** Height of the torch it is served with. */
  readonly height: number;
}

export const DRINKS: readonly Drink[] = [
  {
    name: 'Last Ferry',
    line: 'one drop of milk, one low sun',
    drops: 1,
    dose: 1,
    fat: 0.05,
    violet: 0.62,
    height: 1.13,
  },
  {
    name: 'Red Sky at Night',
    line: 'two drops, served late',
    drops: 2,
    dose: 0.85,
    fat: 0.03,
    violet: 0.7,
    height: 1.16,
  },
  {
    name: 'Blue Hour',
    line: 'a trace of milk, extra violette',
    drops: 1,
    dose: 0.4,
    fat: 0.02,
    violet: 0.7,
    height: 0.98,
  },
  {
    name: 'Sea Fret',
    line: 'cream, for fog',
    drops: 1,
    dose: 0.9,
    fat: 0.45,
    violet: 0.12,
    height: 1.55,
  },
];

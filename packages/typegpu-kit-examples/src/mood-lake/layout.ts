import { FACES } from './relief.ts';

/** Where things stand on the table for a picture of some shape, in world units. */
export interface Layout {
  /** The middle and size of each place for a face, the chosen one's first. */
  readonly places: readonly { readonly x: number; readonly z: number; readonly size: number }[];
  readonly slider: { readonly x: number; readonly z: number; readonly half: number };
  readonly title: {
    readonly x: number;
    readonly z: number;
    readonly em: number;
    readonly text: string;
    readonly align: 'left' | 'center';
  };
  /** What the camera looks at and how far it stands. */
  readonly target: readonly [number, number, number];
  readonly distance: number;
}

export const FOV = 0.27;
export const PITCH = 1.0;

/** Lays the table for a picture `aspect` times as wide as it is tall. */
export function layoutFor(aspect: number): Layout {
  const wide = aspect > 1.05;
  // World units the view must show across and down the table
  const across = wide ? 4.75 : 2.42;
  const down = wide ? 3.72 : 4.7;
  const tall = Math.max(across / aspect, down * Math.sin(PITCH));
  const distance = tall / 2 / Math.tan(FOV / 2) + 0.3;
  if (wide) {
    return {
      places: [
        { x: 0.12, z: 0.06, size: 1.06 },
        { x: -1.62, z: 0.66, size: 0.46 },
        { x: 1.88, z: 0.5, size: 0.46 },
      ].slice(0, FACES),
      slider: { x: 0.12, z: 1.52, half: 0.72 },
      title: { x: -2.32, z: -1.42, em: 0.25, text: 'How are\nyou today?', align: 'left' },
      target: [0, 0.1, 0.02],
      distance,
    };
  }
  return {
    places: [
      { x: 0, z: 0.35, size: 1.06 },
      { x: -0.55, z: -1.32, size: 0.36 },
      { x: 0.55, z: -1.32, size: 0.36 },
    ].slice(0, FACES),
    slider: { x: 0, z: 2.05, half: 0.72 },
    title: { x: 0, z: -2.05, em: 0.27, text: 'How are you today?', align: 'center' },
    target: [0, 0.1, 0.1],
    distance,
  };
}

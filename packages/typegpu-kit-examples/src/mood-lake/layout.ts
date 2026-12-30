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
  const across = wide ? 4.85 : 2.72;
  const down = wide ? 3.74 : 6.2;
  const tall = Math.max(across / aspect, down * Math.sin(PITCH));
  const distance = tall / 2 / Math.tan(FOV / 2) + 0.3;
  if (wide) {
    return {
      places: [
        { x: 0.12, z: 0.12, size: 1.12 },
        { x: -1.66, z: 0.72, size: 0.46 },
        { x: 1.9, z: 0.62, size: 0.46 },
      ].slice(0, FACES),
      slider: { x: 0.12, z: 1.62, half: 0.72 },
      title: { x: -2.3, z: -1.58, em: 0.23, text: 'How are\nyou today?', align: 'left' },
      target: [0.1, 0.1, 0.13],
      distance,
    };
  }
  return {
    places: [
      { x: 0, z: 0.42, size: 1.06 },
      { x: -0.64, z: -1.84, size: 0.46 },
      { x: 0.64, z: -1.84, size: 0.46 },
    ].slice(0, FACES),
    slider: { x: 0, z: 2.4, half: 0.74 },
    title: { x: 0, z: -3.12, em: 0.28, text: 'How are you today?', align: 'center' },
    target: [0, 0.1, -0.24],
    distance,
  };
}

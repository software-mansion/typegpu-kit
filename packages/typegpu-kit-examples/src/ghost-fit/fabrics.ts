// The shop's stock: cloths by how they hang and shine, and each garment's colours

import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d } from 'typegpu';
import type { Fabric } from './weave.ts';
import type { Look } from './drape.ts';
import type { GarmentName } from './garments.ts';

const color = (hex: string) => srgbToLinear(hexToRgb(hex));

export const FABRICS = {
  silk: {
    hang: { stretch: 0, shear: 4e-6, fold: 4e-5, air: 5.5, damping: 0.5, friction: 0.13 },
    shine: { thick: 0.0011, sheen: 0.1, satin: 1, through: 0.32, weave: 0.03 },
  },
  cotton: {
    hang: { stretch: 0, shear: 5e-7, fold: 4e-5, air: 4, damping: 1.4, friction: 0.28 },
    shine: { thick: 0.0018, sheen: 0.35, satin: 0, through: 0.2, weave: 0.9 },
  },
  jersey: {
    hang: { stretch: 6e-7, shear: 2e-6, fold: 9e-5, air: 2.2, damping: 1.8, friction: 0.3 },
    shine: { thick: 0.0024, sheen: 1, satin: 0, through: 0.08, weave: 0.45 },
  },
  velvet: {
    hang: { stretch: 0, shear: 9e-7, fold: 3e-5, air: 1.4, damping: 1.6, friction: 0.34 },
    shine: { thick: 0.0028, sheen: 4.2, satin: 0, through: 0, weave: 0.1 },
  },
} as const satisfies Record<
  string,
  {
    readonly hang: d.InferInput<typeof Fabric>;
    readonly shine: Omit<
      d.InferInput<typeof Look>,
      'outer' | 'inner' | 'trim' | 'second' | 'depths' | 'signed' | 'into'
    >;
  }
>;
export type FabricName = keyof typeof FABRICS;

export interface Colourway {
  readonly name: string;
  readonly outer: d.v3f;
  readonly inner: d.v3f;
  readonly trim: d.v3f;
  readonly second: d.v3f;
  /** The paper roll it is photographed on. */
  readonly paper: d.v3f;
}
const way = (
  name: string,
  outer: string,
  inner: string,
  paper: string,
  trim = outer,
  second = outer,
): Colourway => ({
  name,
  outer: color(outer),
  inner: color(inner),
  trim: color(trim),
  second: color(second),
  paper: color(paper),
});

export const COLOURS: Record<GarmentName, readonly Colourway[]> = {
  dress: [
    way('Vermilion', '#d81e0c', '#ea5f78', '#f3bfc0'),
    way('Cobalt', '#2440c8', '#8fa2f0', '#c3d2ee'),
    way('Moss', '#5c6b2a', '#c3c98a', '#dfd9b4'),
    way('Ink', '#17161c', '#77707f', '#cfc6d6'),
  ],
  // The hoodie's lining, its ribs, then the joggers
  hoodie: [
    way('Lime', '#c2e01c', '#e4f07a', '#c9d3f2', '#c2e01c', '#9da3a8'),
    way('Sky', '#6fb1ee', '#a9d6ff', '#f4d9c4', '#6fb1ee', '#2b3550'),
    way('Marl', '#a7a6a4', '#cfc6bd', '#f0c9cf', '#a7a6a4', '#a7a6a4'),
    way('Tomato', '#e2452c', '#ff9a7d', '#bfe0d6', '#e2452c', '#2a2527'),
  ],
  coat: [
    way('Camel', '#c08a4e', '#b9a2ee', '#d8d0f0', '#a87440'),
    way('Ink', '#1c1d24', '#f1cf3f', '#efe3b8', '#15161b'),
    way('Bottle', '#1f4a3a', '#f39ab5', '#cfe0d4', '#17392d'),
    way('Chalk', '#e4ddd0', '#f0642f', '#f5c7a8', '#d6cdbd'),
  ],
};

/** What each garment is cut from when it is first put on. */
export const CLOTH: Record<GarmentName, FabricName> = {
  dress: 'silk',
  hoodie: 'jersey',
  coat: 'cotton',
};

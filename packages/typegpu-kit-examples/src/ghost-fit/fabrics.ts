// The shop's stock: cloths by how they hang and shine, and each garment's colours

import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d } from 'typegpu';
import type { Fabric } from './cloth.ts';
import type { Look } from './drape.ts';
import type { GarmentName } from './garments.ts';

const color = (hex: string) => srgbToLinear(hexToRgb(hex));

export const FABRICS = {
  silk: {
    hang: { stretch: 0, shear: 4e-6, fold: 4e-4, air: 5.5, damping: 0.5, friction: 0.35 },
    shine: { thick: 0.0011, sheen: 0.25, satin: 1, through: 0.32, weave: 0.03 },
  },
  cotton: {
    hang: { stretch: 0, shear: 5e-7, fold: 4e-5, air: 4, damping: 1.4, friction: 0.7 },
    shine: { thick: 0.0018, sheen: 0.55, satin: 0, through: 0.2, weave: 0.5 },
  },
  jersey: {
    hang: { stretch: 6e-7, shear: 2e-6, fold: 9e-5, air: 2.2, damping: 1.8, friction: 0.8 },
    shine: { thick: 0.0024, sheen: 0.8, satin: 0, through: 0.08, weave: 0.35 },
  },
  velvet: {
    hang: { stretch: 0, shear: 9e-7, fold: 3e-5, air: 1.4, damping: 1.6, friction: 0.9 },
    shine: { thick: 0.0028, sheen: 3.2, satin: 0, through: 0, weave: 0.1 },
  },
} as const satisfies Record<
  string,
  {
    readonly hang: d.InferInput<typeof Fabric>;
    readonly shine: Omit<d.InferInput<typeof Look>, 'outer' | 'inner' | 'trim' | 'second'>;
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
    way('Vermilion', '#e0301e', '#f08a78', '#f3bfc0'),
    way('Cobalt', '#2440c8', '#8fa2f0', '#c3d2ee'),
    way('Moss', '#5c6b2a', '#c3c98a', '#dfd9b4'),
    way('Ink', '#17161c', '#77707f', '#cfc6d6'),
  ],
};

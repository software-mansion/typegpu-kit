// What the shop sells, in which sizes, and what its page says of them

import type { FabricName } from './fabrics.ts';
import type { GarmentName } from './garments.ts';

/** The sizes: how much wider and longer than an M, and what the page says of the fit. */
export const SIZES = {
  XS: { girth: 0.85, length: 0.94, note: 'Nobody can breathe in this one.' },
  S: { girth: 0.93, length: 0.97, note: 'A close fit on nobody.' },
  M: { girth: 1, length: 1, note: 'Nobody is 178 cm and wears a size M.' },
  L: { girth: 1.1, length: 1.03, note: 'A little room for nobody.' },
  XL: { girth: 1.24, length: 1.07, note: 'Nobody likes it loose.' },
  '3XL': { girth: 1.5, length: 1.14, note: 'Two nobodies would fit.' },
  '6XL': { girth: 1.9, length: 1.24, note: 'Nobody is lost in here somewhere.' },
} as const;
export type SizeName = keyof typeof SIZES;

/** What the page says of each garment. */
export const STORY: Record<GarmentName, { title: string; price: string; tab: string }> = {
  dress: { title: 'The Circle\nDress', price: 'EUR 420', tab: 'Dress' },
  hoodie: { title: 'The Day Off\nHoodie', price: 'EUR 240', tab: 'Hoodie' },
  coat: { title: 'The Long\nCoat', price: 'EUR 890', tab: 'Coat' },
};

/** What the page says while nobody is up to something. */
export const NEWS = {
  bare: 'Nobody is getting changed.',
  held: 'Nobody would like that back.',
  away: 'Nobody is out for a walk.',
} as const;
export type News = keyof typeof NEWS;

export interface Choice {
  garment: GarmentName;
  colour: number;
  size: SizeName;
  fabric: FabricName;
}
export type Tap =
  | { readonly kind: 'garment'; readonly value: GarmentName }
  | { readonly kind: 'colour'; readonly value: number }
  | { readonly kind: 'size'; readonly value: SizeName }
  | { readonly kind: 'fabric'; readonly value: FabricName }
  | { readonly kind: 'bag' };

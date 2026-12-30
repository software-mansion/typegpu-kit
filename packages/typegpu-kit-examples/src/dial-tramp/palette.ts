// The toy's paints, in linear light

import { hexToRgb, srgbToLinear } from '@typegpu/color';
import type { d } from 'typegpu';

const paint = (hex: string): d.v3f => srgbToLinear(hexToRgb(hex));

export const PAINT = {
  backdrop: paint('#ffc93c'),
  deck: paint('#1f4fe0'),
  ring: paint('#fff3dc'),
  well: paint('#0c1c5c'),
  digit: paint('#ff4b3e'),
  odd: paint('#8b4dff'),
  call: paint('#12b76a'),
  ink: paint('#fff6e2'),
  steel: paint('#c9ced8'),
  lcd: paint('#c6e34a'),
  pixel: paint('#1c2b0f'),
};

/** The balls: the one that dials, then the crowd. */
export const BODIES: readonly d.v3f[] = [
  '#fff4e0',
  '#ffd23f',
  '#36c5f0',
  '#ff7ab6',
  '#7bdc65',
  '#ff9436',
  '#b28dff',
  '#fff4e0',
  '#ffd23f',
  '#36c5f0',
  '#ff7ab6',
  '#7bdc65',
  '#ff9436',
  '#b28dff',
  '#ffd23f',
  '#36c5f0',
].map(paint);

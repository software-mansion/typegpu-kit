// The toy's paints, in linear light

import { hexToRgb, srgbToLinear } from '@typegpu/color';
import type { d } from 'typegpu';

const paint = (hex: string): d.v3f => srgbToLinear(hexToRgb(hex));

export const PAINT = {
  backdrop: paint('#ffc93c'),
  deck: paint('#1740d8'),
  ring: paint('#fff3dc'),
  well: paint('#0c1c5c'),
  digit: paint('#f5281c'),
  odd: paint('#6a2cf0'),
  call: paint('#00a352'),
  ink: paint('#fff6e2'),
  steel: paint('#c9ced8'),
  lcd: paint('#c6e34a'),
  pixel: paint('#1c2b0f'),
};

/** The balls: the yellow one that dials, then the crowd. */
export const BODIES: readonly d.v3f[] = [
  '#ffcf33',
  '#fff6ec',
  '#36c5f0',
  '#ff7ab6',
  '#7bdc65',
  '#ff9436',
  '#b28dff',
  '#ffcf33',
  '#fff6ec',
  '#36c5f0',
  '#ff7ab6',
  '#7bdc65',
  '#ff9436',
  '#b28dff',
  '#ffd23f',
  '#36c5f0',
].map(paint);

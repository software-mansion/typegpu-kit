// The editor's themes, which light the city too

import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d } from 'typegpu';

/** Inks after the lexer's eight kinds of token, for the editor's own words, and the one of theirs
 * that says all is well. */
export const INK = { right: 4, dim: 8, plain: 9, alarm: 10, sun: 11 };
const INKS = 12;

/** Linear colours. */
export const Palette = d.struct({
  inks: d.arrayOf(d.vec3f, INKS),
  /** The sheet code is written on, the panels round it, and the line under the caret. */
  sheet: d.vec3f,
  panel: d.vec3f,
  lit: d.vec3f,
  /** The air: straight up, over the horizon, round the sun, and the sea below it. */
  zenith: d.vec3f,
  horizon: d.vec3f,
  glow: d.vec3f,
  deep: d.vec3f,
  /** Lamplight in windows. */
  lamp: d.vec3f,
  /** 1 where ink is dark on a light page, so shade takes more of it rather than less. */
  paper: d.f32,
});

interface Theme {
  /** Marks, names, keywords, calls, types, strings, numbers, comments; dim, plain, alarm, sun. */
  readonly inks: string;
  readonly sheet: string;
  readonly panel: string;
  readonly lit: string;
  readonly zenith: string;
  readonly horizon: string;
  readonly glow: string;
  readonly deep: string;
  readonly lamp: string;
  readonly paper: number;
}

const THEMES = {
  dusk: {
    inks: '#7f97ad #cddcf0 #7cc4ff #ffe2a6 #74dcc0 #ffb35c #ff9a76 #5f8f86 #56708a #dfe7ee #ff3d45 #ff9a52',
    sheet: '#101d2c',
    panel: '#0b1623',
    lit: '#1b2d40',
    zenith: '#1a5470',
    horizon: '#e27f68',
    glow: '#ffbc72',
    deep: '#0d2a3c',
    lamp: '#ffcf7d',
    paper: 0,
  },
  midnight: {
    inks: '#6d7fa0 #e6ebf7 #9db8ff #f3e9c8 #8fd6e8 #ffd07a #f7a98c #5d7a99 #4c5d7d #e6ebf7 #ff3d45 #f4f1e2',
    sheet: '#0b1020',
    panel: '#070b17',
    lit: '#182140',
    zenith: '#070b18',
    horizon: '#34508c',
    glow: '#b9cbf2',
    deep: '#050812',
    lamp: '#ffdf9a',
    paper: 0,
  },
  paper: {
    inks: '#8b8577 #2b2d33 #1f5fa8 #8a4b12 #0f7a68 #b3490f #a33a2a #7f927c #a19a8a #2b2d33 #e0202b #e8622c',
    sheet: '#f6f1e6',
    panel: '#ece5d6',
    lit: '#e9dfc9',
    zenith: '#dfe7e4',
    horizon: '#f3c9a0',
    glow: '#e8622c',
    deep: '#d9d3c4',
    lamp: '#c9861e',
    paper: 1,
  },
} as const satisfies Record<string, Theme>;

export type ThemeName = keyof typeof THEMES;
export const themes = Object.keys(THEMES) as ThemeName[];

const linear = (hex: string) => srgbToLinear(hexToRgb(hex));

export function paletteOf(name: ThemeName): d.InferInput<typeof Palette> {
  const { inks, paper, ...colours } = THEMES[name];
  const { sheet, panel, lit, zenith, horizon, glow, deep, lamp } = colours;
  return {
    inks: inks.split(' ').map(linear),
    sheet: linear(sheet),
    panel: linear(panel),
    lit: linear(lit),
    zenith: linear(zenith),
    horizon: linear(horizon),
    glow: linear(glow),
    deep: linear(deep),
    lamp: linear(lamp),
    paper,
  };
}

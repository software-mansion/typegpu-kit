import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d, tgpu } from 'typegpu';

/** What the picture is made of, each with caps in shade, in half light and in light. */
export const Matter = {
  field: 0,
  body: 1,
  hair: 2,
  dark: 3,
  ground: 4,
  water: 5,
  foam: 6,
  skin: 7,
  nail: 8,
  sun: 9,
} as const;
export const MATTERS = 10;

export const Palette = d.struct({
  /** Three caps for each matter, darkest first. */
  ramps: d.arrayOf(d.vec3f, MATTERS * 3),
  /** Caps of the ordinary keyboard: letters, modifiers and the accents. */
  plastics: d.arrayOf(d.vec3f, 3),
  /** Legends on a dark cap and on a light one. */
  pale: d.vec3f,
  ink: d.vec3f,
  /** The sweep the keyboard stands on, its case, and the caps typed by hand. */
  floor: d.vec3f,
  casing: d.vec3f,
  typed: d.vec3f,
  typedInk: d.vec3f,
});

type Ramp = readonly [string, string, string];
interface Colours {
  readonly field: Ramp;
  readonly body: Ramp;
  readonly hair: Ramp;
  readonly dark: Ramp;
  readonly ground: Ramp;
  readonly water: Ramp;
  readonly foam: Ramp;
  readonly skin: Ramp;
  readonly nail: Ramp;
  readonly sun: Ramp;
  readonly plastics: Ramp;
  readonly pale: string;
  readonly ink: string;
  readonly floor: string;
  readonly casing: string;
  readonly typed: string;
  readonly typedInk: string;
}

const COLOURWAYS = {
  studio: {
    field: ['#D8C6A6', '#F2E7D2', '#FFF8EA'],
    body: ['#6E1A1C', '#C73B1F', '#F0783A'],
    hair: ['#15131B', '#26212C', '#4A3B45'],
    dark: ['#121017', '#1D1A22', '#332B33'],
    ground: ['#4A5338', '#74794C', '#B0AE7C'],
    water: ['#0E3443', '#1A5767', '#3F8F97'],
    foam: ['#BFD6D0', '#E6EFE6', '#F7F6EC'],
    skin: ['#A33A2C', '#EC8258', '#FBC49B'],
    nail: ['#F0D9C4', '#F8EBDD', '#FFF6EA'],
    sun: ['#E39A34', '#F6BC4E', '#FCD98C'],
    plastics: ['#EFE5D3', '#1C5563', '#E2502A'],
    pale: '#F7EFDF',
    ink: '#1B1922',
    floor: '#D9A893',
    casing: '#F1E9DC',
    typed: '#15131B',
    typedInk: '#FFC23C',
  },
  midnight: {
    field: ['#12141F', '#1C2030', '#2B3147'],
    body: ['#7B4A1E', '#E0A03A', '#FBD884'],
    hair: ['#C9482E', '#EC6A43', '#FF9A6B'],
    dark: ['#2A1420', '#451C2B', '#6B2A38'],
    ground: ['#3A2A5C', '#5A4590', '#9480CC'],
    water: ['#0D2B45', '#15507A', '#3A8BB8'],
    foam: ['#9CC8DC', '#CFE8EE', '#F2FAF8'],
    skin: ['#7A2F4E', '#D86A7C', '#FBB6A6'],
    nail: ['#F4D8CC', '#FBE8DE', '#FFF4EE'],
    sun: ['#7E84A8', '#B9BEDA', '#E4E6F4'],
    plastics: ['#232838', '#3A4258', '#E0A03A'],
    pale: '#F3E9D8',
    ink: '#0E0F17',
    floor: '#3B3F57',
    casing: '#161926',
    typed: '#F3E9D8',
    typedInk: '#C9482E',
  },
  mint: {
    field: ['#8FBFA9', '#B9DCC8', '#D6EDDC'],
    body: ['#2A2050', '#4B3A8C', '#8C78D0'],
    hair: ['#F06A5B', '#FF8F7A', '#FFC0A8'],
    dark: ['#17122E', '#241C46', '#3A2F66'],
    ground: ['#F0B84A', '#F8D27A', '#FCE6AE'],
    water: ['#1E6E6A', '#3A9C90', '#86CDBB'],
    foam: ['#E3F1E6', '#F3F9F0', '#FFFFFA'],
    skin: ['#C2485A', '#F58C7E', '#FFCDB4'],
    nail: ['#FBE3D6', '#FFF1E6', '#FFFAF4'],
    sun: ['#EFA98F', '#FFD0B8', '#FFE9DA'],
    plastics: ['#F2F4EA', '#5FA58D', '#F06A5B'],
    pale: '#FBFAF0',
    ink: '#1E1838',
    floor: '#8CC7B2',
    casing: '#F6F6EE',
    typed: '#1E1838',
    typedInk: '#FFD23F',
  },
} satisfies Record<string, Colours>;

export type Colourway = keyof typeof COLOURWAYS;
export const COLOURWAY_NAMES = Object.keys(COLOURWAYS) as Colourway[];

/** The look of a colour to the eye, from 0 to 1, to compare a legend's shade with its cap's. */
export const lightnessOf = tgpu.fn(
  [d.vec3f],
  d.f32,
)((color) => {
  'use gpu';
  return Math.sqrt(0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z);
});

const linear = (hex: string) => srgbToLinear(hexToRgb(hex));

export function paletteOf(name: Colourway): d.InferInput<typeof Palette> {
  const { plastics, pale, ink, floor, casing, typed, typedInk, ...ramps } = COLOURWAYS[name];
  const listed = Object.keys(Matter) as (keyof typeof Matter)[];
  return {
    ramps: listed.flatMap((matter) => ramps[matter].map(linear)),
    plastics: plastics.map(linear),
    pale: linear(pale),
    ink: linear(ink),
    floor: linear(floor),
    casing: linear(casing),
    typed: linear(typed),
    typedInk: linear(typedInk),
  };
}

/** What a forecast changes in the globe, each number eased from one to the next. */
export interface Look {
  /** Light of the sun, and from everywhere. */
  sun: number;
  ambient: number;
  /** Brightness of the sky overhead and at the horizon. */
  zenith: number;
  horizon: number;
  /** Brightness of the bare ground. */
  ground: number;
  /** Snow on whatever faces up. */
  snow: number;
  /** Light in the windows. */
  lamps: number;
  /** Height of the water or the fog in the globe, under the ground when there is none. */
  level: number;
  /** 0 for water, 1 for fog. */
  fog: number;
  /** Share of the flakes in the air, how fast they fall, and 0 for snow to 1 for rain. */
  flakes: number;
  fall: number;
  rain: number;
  /** The paper sun and the cloud, 0 to 1 in size, and the cloud's brightness. */
  sunUp: number;
  cloudUp: number;
  cloudTone: number;
  /** How far the snowman has melted. */
  melt: number;
}

export type Dog = 'stand' | 'swim' | 'roof' | 'shade';

export interface Forecast {
  readonly name: string;
  readonly temperature: string;
  /** The widget's lines, one for each time the forecast comes up. */
  readonly feels: readonly string[];
  /** Hex colours: what is dark, what is light, and the light through the glass's edge. */
  readonly ink: number;
  readonly paper: number;
  readonly look: Look;
  /** What changes once the globe has calmed, for all to see. */
  readonly later?: Partial<Look>;
  /** How far into the glass the camera goes to see it, from 0 to 1, when not as far as usual. */
  readonly peek?: number;
  readonly dog: Dog;
  /** The glyph on the widget. */
  readonly glyph: number;
}

/** Glyphs the widget draws. */
export const GLYPH = { snow: 0, storm: 1, flood: 2, fog: 3, heat: 4 } as const;

const NONE = -0.75;

export const forecasts: readonly Forecast[] = [
  {
    name: 'Snow',
    temperature: '-4',
    feels: ['feels like a Monday', 'feels like wet socks', 'feels like -4, honestly'],
    ink: 0x1b2a78,
    paper: 0xe6eff5,
    dog: 'stand',
    glyph: GLYPH.snow,
    look: {
      sun: 0.75,
      ambient: 0.34,
      zenith: 0.02,
      horizon: 0.24,
      ground: 0.5,
      snow: 1,
      lamps: 0,
      level: NONE,
      fog: 0,
      flakes: 0.3,
      fall: 0.24,
      rain: 0,
      sunUp: 0,
      cloudUp: 0,
      cloudTone: 0.8,
      melt: 0,
    },
  },
  {
    name: 'Thunder',
    temperature: '11',
    feels: ['feels like regret', 'feels personal', 'feels like your fault'],
    ink: 0x25104d,
    paper: 0xffdc2e,
    dog: 'stand',
    glyph: GLYPH.storm,
    look: {
      sun: 0.62,
      ambient: 0.16,
      zenith: 0,
      horizon: 0.2,
      ground: 0.6,
      snow: 0,
      lamps: 1,
      level: NONE,
      fog: 0,
      flakes: 0.05,
      fall: 2.3,
      rain: 1,
      sunUp: 0,
      cloudUp: 1,
      cloudTone: 0.42,
      melt: 0.12,
    },
  },
  {
    name: 'Flood',
    temperature: '9',
    feels: ['feels like a boat day', 'feels like soup', 'the dog is thriving'],
    ink: 0x00464f,
    paper: 0x9fead0,
    dog: 'swim',
    glyph: GLYPH.flood,
    look: {
      sun: 0.65,
      ambient: 0.3,
      zenith: 0.08,
      horizon: 0.42,
      ground: 0.4,
      snow: 0,
      lamps: 0,
      level: -0.2,
      fog: 0,
      flakes: 0.05,
      fall: 1.8,
      rain: 1,
      sunUp: 0,
      cloudUp: 0.85,
      cloudTone: 0.8,
      melt: 0.3,
    },
  },
  {
    name: 'Fog',
    temperature: '??',
    feels: ['church: unconfirmed', 'feels like a rumour', 'feels like nothing'],
    ink: 0x5c1a52,
    paper: 0xf8c3d8,
    dog: 'roof',
    later: { level: 0.02 },
    peek: 0.1,
    glyph: GLYPH.fog,
    look: {
      sun: 0.6,
      ambient: 0.35,
      zenith: 0.3,
      horizon: 0.86,
      ground: 0.7,
      snow: 0,
      lamps: 0,
      level: -0.3,
      fog: 1,
      flakes: 0,
      fall: 0.1,
      rain: 0,
      sunUp: 0,
      cloudUp: 0,
      cloudTone: 0.9,
      melt: 0.1,
    },
  },
  {
    name: 'Heat wave',
    temperature: '41',
    feels: ['rest well, snowman', 'feels like an oven', 'feels like dry soup'],
    ink: 0xb3200f,
    paper: 0xffc487,
    dog: 'shade',
    later: { melt: 1 },
    glyph: GLYPH.heat,
    look: {
      sun: 1,
      ambient: 0.22,
      zenith: 0.4,
      horizon: 0.74,
      ground: 0.82,
      snow: 0,
      lamps: 0,
      level: NONE,
      fog: 0,
      flakes: 0,
      fall: 0.05,
      rain: 0,
      sunUp: 1,
      cloudUp: 0,
      cloudTone: 0.9,
      melt: 0,
    },
  },
];

/** What the widget says while it is shaken. */
export const PLEAS = [
  'stop that',
  'please hold',
  'tomorrow is fragile',
  'ok ok ok',
  'that was Tuesday',
];

const names = Object.keys(forecasts[0]!.look) as (keyof Look)[];

/** Moves each number of `goal` in `look` a share of the way there. */
export function approach(look: Look, goal: Partial<Look>, share: number) {
  for (const name of names) look[name] += ((goal[name] ?? look[name]) - look[name]) * share;
}

import { d } from 'typegpu';

/**
 * A planet's air in kilometres. Densities fall off as `exp(-altitude / height)`; coefficients are
 * per kilometre at the ground, for red, green and blue light.
 */
export const Air = d.struct({
  /** Radii of the ground and of the top of the air, and where the eye stands above the ground. */
  ground: d.f32,
  top: d.f32,
  eye: d.f32,
  /** Scale heights of the gas and of the dust or haze. */
  gasHeight: d.f32,
  dustHeight: d.f32,
  /** Middle and half-width of the layer that only absorbs, such as ozone. */
  layerMiddle: d.f32,
  layerWidth: d.f32,
  /** Rayleigh scattering by the gas. */
  gas: d.vec3f,
  /** Scattering and absorption by the dust. */
  dust: d.vec3f,
  dustLoss: d.vec3f,
  /** Henyey-Greenstein asymmetry of the dust, a colour's own: 0 scatters evenly, 1 ahead. */
  forward: d.vec3f,
  /** Absorption in the layer. */
  layer: d.vec3f,
  /** What the ground gives back. */
  albedo: d.vec3f,
});

export type AirValues = d.InferInput<typeof Air>;

export interface Planet {
  readonly name: string;
  readonly air: AirValues;
  /** Light of its two suns above the air, their drawn radii in radians, and the second's place. */
  readonly suns: readonly [readonly number[], readonly number[]];
  readonly radii: readonly [number, number];
  /** The second sun's turn and rise from the first, in radians. */
  readonly beside: readonly [number, number];
  /** Seconds the cat leaves it on. */
  readonly stay: number;
  /** How bright its lamp is in the room, and how evenly: 1 throws no shadow, as under cloud. */
  readonly bright: number;
  readonly even: number;
  /** The chip's disc: its lit and its shaded colour, linear. */
  readonly swatch: readonly [readonly number[], readonly number[]];
  /** The height of the sun the idle show starts from and sinks to, in radians. */
  readonly show: readonly [number, number];
}

const DARK = [0, 0, 0] as const;

/**
 * The scenes, in the order the cat goes through them.
 *
 * Earth holds Bruneton's and Hillaire's published coefficients. Mars has almost no gas: its dust
 * grains are wider than the wavelength, so they throw blue light into a narrow cone round the sun
 * and red light wide, and they absorb blue, which leaves a blue sunset in a butterscotch sky.
 * Titan's haze eats blue and green; Venus is seen from inside its sulphur clouds. The last is a
 * gas giant close to two stars, where hydrogen scatters blue and sodium absorbs the orange.
 */
export const PLANETS: readonly Planet[] = [
  {
    name: 'Earth',
    air: {
      ground: 6360,
      top: 6460,
      eye: 0.4,
      gasHeight: 8,
      dustHeight: 1.2,
      layerMiddle: 25,
      layerWidth: 15,
      gas: [0.0058, 0.01356, 0.0331],
      dust: [0.008, 0.008, 0.008],
      dustLoss: [0.0009, 0.0009, 0.0009],
      forward: [0.8, 0.8, 0.8],
      layer: [0.00065, 0.00188, 0.000085],
      albedo: [0.15, 0.17, 0.2],
    },
    suns: [[20, 20, 20], DARK],
    radii: [0.085, 0],
    beside: [0, 0],
    stay: 4.6,
    bright: 1,
    even: 0,
    swatch: [
      [0.12, 0.4, 0.85],
      [0.95, 0.42, 0.12],
    ],
    show: [0.085, 0],
  },
  {
    name: 'Mars',
    air: {
      ground: 3390,
      top: 3480,
      eye: 0.1,
      gasHeight: 11,
      dustHeight: 11,
      layerMiddle: 0,
      layerWidth: 1,
      gas: [0.00006, 0.00015, 0.00037],
      dust: [0.034, 0.0255, 0.021],
      dustLoss: [0.0006, 0.007, 0.0105],
      forward: [0.62, 0.73, 0.875],
      layer: [0, 0, 0],
      albedo: [0.32, 0.16, 0.08],
    },
    suns: [[20, 20, 20], DARK],
    radii: [0.062, 0],
    beside: [0, 0],
    stay: 4.6,
    bright: 1,
    even: 0,
    swatch: [
      [0.85, 0.27, 0.09],
      [0.12, 0.34, 0.85],
    ],
    show: [0.1, 0.025],
  },
  {
    name: 'Twin Suns',
    air: {
      ground: 9000,
      top: 9500,
      eye: 4,
      gasHeight: 50,
      dustHeight: 14,
      layerMiddle: 0,
      layerWidth: 260,
      gas: [0.0007, 0.0016, 0.0052],
      dust: [0.0014, 0.0014, 0.0016],
      dustLoss: [0.0001, 0.0001, 0.0001],
      forward: [0.7, 0.7, 0.72],
      layer: [0.0016, 0.0009, 0.00002],
      albedo: [0.12, 0.1, 0.25],
    },
    suns: [
      [9, 17, 30],
      [30, 4.5, 6],
    ],
    radii: [0.1, 0.17],
    beside: [-0.72, 0.09],
    stay: 4.6,
    bright: 1,
    even: 0,
    swatch: [
      [0.1, 0.75, 0.85],
      [0.9, 0.12, 0.45],
    ],
    show: [0.2, 0.06],
  },
  {
    name: 'Titan',
    air: {
      ground: 2575,
      top: 2875,
      eye: 0.5,
      gasHeight: 21,
      dustHeight: 45,
      layerMiddle: 0,
      layerWidth: 1,
      gas: [0.0002, 0.0005, 0.0012],
      dust: [0.0105, 0.0125, 0.0085],
      dustLoss: [0.0003, 0.0085, 0.026],
      forward: [0.55, 0.55, 0.5],
      layer: [0, 0, 0],
      albedo: [0.12, 0.07, 0.03],
    },
    suns: [[20, 20, 20], DARK],
    radii: [0.07, 0],
    beside: [0, 0],
    stay: 3.4,
    bright: 0.5,
    even: 0.35,
    swatch: [
      [0.95, 0.45, 0.06],
      [0.4, 0.12, 0.02],
    ],
    show: [0.3, 0.1],
  },
  {
    name: 'Venus',
    air: {
      ground: 6052,
      top: 6120,
      eye: 1,
      gasHeight: 6,
      dustHeight: 5,
      layerMiddle: 0,
      layerWidth: 1,
      gas: [0.006, 0.014, 0.034],
      dust: [0.09, 0.081, 0.056],
      dustLoss: [0.0005, 0.013, 0.04],
      forward: [0.76, 0.75, 0.72],
      layer: [0, 0, 0],
      albedo: [0.35, 0.22, 0.08],
    },
    suns: [[24, 24, 24], DARK],
    radii: [0.09, 0],
    beside: [0, 0],
    stay: 3.4,
    bright: 1,
    even: 0.8,
    swatch: [
      [0.95, 0.8, 0.32],
      [0.75, 0.42, 0.08],
    ],
    show: [0.3, 0.1],
  },
];

const at = (name: string) => PLANETS.findIndex((planet) => planet.name === name);
/** The planets whose land has its own shape, by their place in `PLANETS`. */
export const [EARTH, MARS, TWIN, TITAN] = [at('Earth'), at('Mars'), at('Twin Suns'), at('Titan')];

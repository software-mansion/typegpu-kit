import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CRUISE, EARTH, WINDOWS, type Atmosphere } from './atmosphere.ts';

// What each window looks at: its sun, its weather, its price, and the light it lets in

export const ENGINE = 0;
export const DAWN = 1;
export const AURORA = 2;
export const STORM = 3;
export const SUNSET = 4;
export const DUSK = 5;

const DEGREE = Math.PI / 180;

/** A window on sale. */
export interface Offer {
  readonly seat: string;
  /** Dollars at boarding. */
  readonly price: number;
  /** Degrees the sun stands over the horizontal, and to the right of straight out. */
  readonly height: number;
  readonly azimuth: number;
  readonly haze: number;
  /** Brightness its sky is exposed to: a camera's meter, set a window at a time. */
  readonly key: number;
  /** Share of its sun let into the cabin, so that no window drowns its neighbours. */
  readonly gain: number;
  /** Sky light the sun has no part in, such as airglow. */
  readonly glow: readonly [number, number, number];
  /** Light its weather sends indoors, over what the meter reads. */
  readonly shed?: readonly [number, number, number];
  /** The cloud deck: its base and top in kilometres, its cover and the width of its billows. */
  readonly deck: readonly [number, number, number, number];
}

export const OFFERS: readonly Offer[] = [
  {
    seat: '11A',
    price: 9,
    height: 42,
    azimuth: -38,
    haze: 0.6,
    key: 0.16,
    gain: 0.34,
    glow: [0, 0, 0],
    deck: [1, 3.4, 0.36, 10],
  },
  {
    seat: '12A',
    price: 89,
    height: -1.4,
    azimuth: 5.5,
    haze: 1.6,
    key: 0.17,
    gain: 0.85,
    glow: [0, 0, 0],
    deck: [6.2, 9.7, 0.62, 13],
  },
  {
    seat: '14A',
    price: 140,
    height: -40,
    azimuth: 20,
    haze: 1,
    key: 0.05,
    gain: 1,
    glow: [0.0012, 0.0032, 0.0026],
    shed: [0.01, 0.46, 0.2],
    deck: [1, 2, 0, 10],
  },
  {
    seat: '15A',
    price: 60,
    height: 5,
    azimuth: -74,
    haze: 1.6,
    key: 0.075,
    gain: 0.16,
    glow: [0, 0, 0],
    shed: [0.005, 0.045, 0.12],
    deck: [3, 7.4, 0.6, 15],
  },
  {
    seat: '16A',
    price: 1440,
    height: -2.2,
    azimuth: 23,
    haze: 2,
    key: 0.15,
    gain: 0.32,
    glow: [0, 0, 0],
    deck: [7, 7.9, 0.2, 18],
  },
  {
    seat: '17A',
    price: 1,
    height: -6.2,
    azimuth: 176,
    haze: 1.2,
    key: 0.26,
    gain: 1,
    glow: [0, 0, 0],
    deck: [2, 4.2, 0.5, 14],
  },
];

/** A window as shaders read it. Cabin axes: x to the tail, y up, z into the cabin. */
export const View = d.struct({
  /** The cabin's axes in the window's world, whose y is up. */
  right: d.vec3f,
  /** Height of the shade's lower edge over the window's middle, in metres. */
  edge: d.f32,
  up: d.vec3f,
  key: d.f32,
  back: d.vec3f,
  /** Lightning, 0 to 1. */
  flash: d.f32,
  /** Towards the sun in the world, and in the cabin. */
  sun: d.vec3f,
  /** Where along the cabin the window's middle is, in metres. */
  x: d.f32,
  sunIn: d.vec3f,
  haze: d.f32,
  glow: d.vec3f,
  /** Share of the sun's strength it lets into the cabin. */
  gain: d.f32,
  deck: d.vec4f,
  /** Kilometres flown. */
  travel: d.vec2f,
  /** Light its weather sends indoors, such as the aurora's. */
  shed: d.vec3f,
  /** Which way the last bolt of lightning stands, and which bolt it is. */
  bolt: d.vec2f,
});

export const Views = d.arrayOf(View, WINDOWS);

/** Light a window lets in, exposed by its own meter. */
export const Light = d.struct({
  /** Sunlight on a surface facing the sun. */
  sun: d.vec3f,
  /** What the sky is multiplied by to reach the window's key. */
  exposure: d.f32,
  /** Mean radiance of the view. */
  sky: d.vec3f,
  /** Light from straight above, for clouds and the wing. */
  top: d.vec3f,
});

/** Directions the meter reads. */
const TAPS = 48;

/** The sun `height` degrees up and `azimuth` degrees right of straight out of the window. */
export const sunOf = (height: number, azimuth: number): [number, number, number] => {
  const h = height * DEGREE;
  const a = azimuth * DEGREE;
  return [Math.sin(a) * Math.cos(h), Math.sin(h), -Math.cos(a) * Math.cos(h)];
};

export type Meter = ReturnType<typeof createMeter>;

/** Holds the views, and meters each sky for its exposure and the light it sends indoors. */
export function createMeter(root: TgpuRoot, air: Atmosphere) {
  const views = root.createUniform(Views);
  const lights = root.createMutable(d.arrayOf(Light, WINDOWS));

  const meter = tgpu.computeFn({
    workgroupSize: [1],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const view = views.$[gid.x];
    let sky = d.vec3f();
    for (let k = d.u32(0); k < TAPS; k++) {
      // A Fibonacci spiral over the half of the world a level window faces
      const out = std.sqrt((d.f32(k) + 0.5) / TAPS);
      const turn = d.f32(k) * 2.399963;
      const flat = d.vec2f(std.cos(turn), std.sin(turn)) * out * 0.8;
      const dir = std.normalize(d.vec3f(flat, -std.sqrt(std.max(1 - out * out * 0.64, 0))));
      sky += air.skyAt(d.i32(gid.x), dir, view.sun);
    }
    const mean = sky / TAPS + view.glow;
    const exposure = view.key / std.max(std.dot(mean, d.vec3f(0.2126, 0.7152, 0.0722)), 1e-7);
    const top = air.skyAt(d.i32(gid.x), std.normalize(d.vec3f(0.1, 1, -0.2)), view.sun);
    const sun = air.sunlight(d.f32(EARTH + CRUISE), view.sun.y);
    lights.$[gid.x] = Light({
      sun: sun * (exposure * view.gain),
      exposure,
      sky: mean * exposure + view.shed,
      top: (top + view.glow) * exposure,
    });
  });
  const pipeline = root.createComputePipeline({ compute: meter });

  return {
    views,
    lights: lights.buffer.as('readonly'),
    record(pass: TgpuComputePass) {
      pipeline.with(pass).dispatchWorkgroups(WINDOWS);
    },
  };
}

/** A direction in the cabin, turned into a window's world. */
export const outOf = (view: d.Infer<typeof View>, dir: d.v3f) => {
  'use gpu';
  return view.right * dir.x + view.up * dir.y + view.back * dir.z;
};

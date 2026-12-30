import { d, std } from 'typegpu';

/** The pan, in units of its floor's radius. The yolk sits at the origin, behind its middle. */
export const PAN = { middle: d.vec2f(0, 0.24), floor: 1, rim: 1.17, height: 0.21 };
/** Half the side of the square of floor that the egg's maps cover. */
export const REACH = 1.06;
/** The yolk's radius, and half its height. */
export const YOLK = { radius: 0.285, half: 0.175 };
/** The highest cloud, collar or yolk of the egg. */
export const CEILING = 0.34;
/** Radians that the ground curves away under a unit of floor, so the crust is a later hour. */
const CURVE = 0.27;

/** The height at which a thing is out of sight, and skipped. */
export const AWAY = 99;

/** Everything about a moment that the shaders read. */
export const Shot = d.struct({
  /** Height of the sun over the pan's floor, negative before it rises. */
  sun: d.f32,
  /** Height that its light comes from, over the top of the yolk even before the hour is right. */
  lamp: d.f32,
  /** The yolk's middle over the floor. */
  yolk: d.f32,
  /** How far the white has run, from 0 to 1. */
  spread: d.f32,
  /** Browning of the crust, from 0 to 1 and on to burnt at 2. */
  crisp: d.f32,
  /** White left over the yolk, in units of floor. Negative tears it open. */
  film: d.f32,
  time: d.f32,
  /** How far the air has gone from Earth's to that of Venus. */
  venus: d.f32,
  /** Radians that lay the sky's horizon on the pan's far rim. */
  tilt: d.f32,
  /** Haze in the pan's own air. */
  haze: d.f32,
  /** What is left of the yolk, from 1 for whole to 0 for run out. */
  whole: d.f32,
  /** Spatula: its middle, and the angle its blade is pitched by. */
  spatula: d.vec4f,
  /** Size of the spatula, a mountain range's while it is far off. */
  blade: d.f32,
  /** How far the egg has been carried from its place in the pan, and its pitch. */
  carried: d.vec4f,
  /** Shells: where they hang, and how far they have opened. */
  shells: d.vec4f,
  /** The raw egg falling out of them: its height and its size. */
  drop: d.vec2f,
  /** Yolk welling out of its wound, from 0 to 1. */
  wound: d.f32,
  /** Heat of the yolk that ran out, from 0 to 1. */
  heat: d.f32,
  /** Share of the oil's droplets that fly. */
  spit: d.f32,
});

/** The middle of the egg, which the spatula carries it by. */
export const EGG = d.vec3f(0, 0, 0.2);

/** Turns a direction in the world to one in the frame of something pitched by `angle`. */
export const pitched = (v: d.v3f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec3f(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
};

/** The sine of the sun's height, seen `away` from the yolk along the floor and `y` over it. */
export const sunSine = (sun: number, y: number, away: number) => {
  'use gpu';
  return std.sin(std.atan2(sun - y * 0.3, std.max(away, 0.04)) - away * CURVE);
};

/** Coordinates on the egg's maps for a place on the floor. */
export const mapUv = (place: d.v2f) => {
  'use gpu';
  return (place - PAN.middle) / (2 * REACH) + 0.5;
};

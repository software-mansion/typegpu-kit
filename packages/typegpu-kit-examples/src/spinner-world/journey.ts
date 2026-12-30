import { RADIUS } from './air.ts';

// The way in, on the CPU and in double precision: from a long lens fifty thousand kilometres off,
// where the planet is a spinner, to a phone's screen five centimetres away, where the next one is

type Key = readonly [at: number, value: number];
export type Vector = readonly [x: number, y: number, z: number];

/** Seconds from one spinner to the next. */
export const TURN = 11.4;

/** Latitude of the bench below the ring's top. */
const BENCH = 0.27;

/** Metres the bench stands above the sea. */
export const BASE = 1.5;
/** The phone's screen in metres from the foot of the bench: its middle, sides, and where it faces. */
export const PHONE = {
  middle: [0.17, 1.04, -0.42] as Vector,
  short: 0.084,
  long: 0.172,
  pitch: 0.62,
  yaw: 0.2,
};

/** Half the ring's size against the picture's half height, at the start. */
export const RING = 0.2;

/** Radians a second the sun runs around the spinner. */
const PACE = (Math.PI * 2) / 1.25;
/** When the days begin to lengthen, how fast they do, and how the last one creeps, in seconds. */
const SLOWS = 0.5;
const SLOWING = 1.0;
const CREEP = 0.035;
/** When whoever waits last taps the phone, and how long after the first time. */
const TAP = 9.6;
const AGAIN = 0.5;
/** Where the sun stands when the way in ends, in radians before noon. */
const ARRIVES = -0.12;

/** Folds any time into one way in. */
export const wrap = (t: number) => ((t % TURN) + TURN) % TURN;

/** A monotone cubic through keys, flat beyond the first and last. */
const through = (keys: readonly Key[]) => {
  const slope = keys.slice(1).map(([t, v], i) => (v - keys[i]![1]) / (t - keys[i]![0]));
  const tangent = keys.map((_, i) => {
    const before = slope[i - 1] ?? slope[i]!;
    const after = slope[i] ?? before;
    return before * after <= 0 ? 0 : (2 * before * after) / (before + after);
  });
  return (t: number) => {
    const last = keys.length - 1;
    if (t <= keys[0]![0]) return keys[0]![1];
    if (t >= keys[last]![0]) return keys[last]![1];
    const i = keys.findIndex(([at]) => at > t) - 1;
    const [from, a] = keys[i]!;
    const [to, b] = keys[i + 1]!;
    const h = to - from;
    const s = (t - from) / h;
    const s2 = s * s;
    const s3 = s2 * s;
    return (
      a * (2 * s3 - 3 * s2 + 1) +
      tangent[i]! * h * (s3 - 2 * s2 + s) +
      b * (3 * s2 - 2 * s3) +
      tangent[i + 1]! * h * (s3 - s2)
    );
  };
};

/** How much of the way out to the planet's axis the eye still stands. */
const axis = through([
  [0, 1],
  [1.2, 1],
  [2.6, 0.82],
  [3.8, 0.4],
  [5, 0.06],
  [5.8, 0],
]);
/** Full angle of the lens over its short side. */
const lens = through([
  [0, Math.log(0.1)],
  [0.6, Math.log(0.105)],
  [3.6, Math.log(0.8)],
  [5, Math.log(0.86)],
]);
/** Where the eye stands around the phone. */
const pitch = through([
  [0, BENCH],
  [3.8, BENCH],
  [5.1, 0.22],
  [5.8, 0.23],
  [6.2, 0.17],
  [6.7, 0.13],
  [7.3, 0.125],
  [8.4, 0.2],
  [9, 0.28],
  [9.8, 0.39],
  [10.7, PHONE.pitch],
]);
/** Where the planet's edge ahead stands in the picture, in half pictures above its middle. */
const edge = through([
  [0, RING],
  [0.6, RING * 1.09],
  [1.6, 0.41],
  [2.6, 0.5],
  [3.8, 0.42],
  [5.4, 0.3],
  [7.4, 0.3],
]);
/** How far the eye has turned from that edge to the phone. */
const turned = through([
  [6.1, 0],
  [8.2, 1],
]);
/** Stops of exposure. */
const stops = through([
  [0, 6.9],
  [0.4, 6.7],
  [1.15, 3.9],
  [2.4, 3.2],
  [3.6, 4.6],
  [4.4, 4.6],
  [5.2, 3.5],
  [6.4, 3.5],
  [7.6, 3.75],
]);
/** How far the sun stands from the ring's axis: a wide angle darkens the spinner's tail. */
const tilt = through([
  [0, 0.3],
  [0.3, 0.33],
  [1.1, 0.72],
  [2.2, 0.68],
  [3.5, 0.33],
  [7.6, 0.294],
]);
/** Brightness of the sun's own disc, and how much of its light blooms in the lens. */
const glare = through([
  [3, 0],
  [3.6, 3],
  [5, 5],
  [6, 12],
  [7.4, 30],
]);
const glow = through([
  [0.35, 0],
  [1.6, 0.1],
  [10, 0.1],
  [11, 0],
]);
const grounded = through([
  [4.6, 0],
  [6.2, 1],
  [10.6, 1],
  [11.2, 0],
]);
/** Night's own light: airglow, stars and cities. */
const track = through([
  [0, 0.00032],
  [0.6, 0.00028],
  [1.8, 0.0008],
  [4, 0.0005],
  [6, 0.0001],
  [7, 0],
]);
const stars = through([
  [0.4, 0],
  [1.8, 0.2],
  [4.2, 0.3],
  [5.1, 0.06],
  [7, 0.03],
]);
const cities = through([
  [0.3, 0],
  [1.2, 0.35],
  [2.4, 0.8],
  [3.6, 0.45],
  [5, 0.4],
  [6.4, 0.1],
]);
/** How much weather there is: a page has none. */
const weather = through([
  [0.3, 0],
  [1.2, 1],
]);
/** How much colour shows: a page is grey, its spinner too. */
const tint = through([
  [0.2, 0],
  [1, 1],
]);
/** The page's grey behind the spinner. */
const page = through([
  [0, 0.02],
  [0.35, 0.016],
  [1.2, 0],
]);

/** How far a thumb is down on the glass, and how far both have left it. */
const tap = through([
  [TAP - AGAIN - 0.16, 0],
  [TAP - AGAIN, 1],
  [TAP - AGAIN + 0.2, 0],
  [TAP - 0.13, 0],
  [TAP, 1],
  [TAP + 0.3, 0],
]);
/** How far whoever waits has looked up at the sun. */
const glance = through([
  [6.9, 0],
  [7.35, 1],
  [8.15, 1],
  [8.55, 0],
]);
const parted = through([
  [TAP + 0.4, 0],
  [TAP + 1.2, 1],
]);

const facing = (up: number, round: number): Vector => [
  Math.cos(up) * Math.sin(round),
  Math.sin(up),
  Math.cos(up) * Math.cos(round),
];
const cross = (a: Vector, b: Vector): Vector => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const scaled = (a: Vector, by: number): Vector => [a[0] * by, a[1] * by, a[2] * by];
const unit = (a: Vector) => scaled(a, 1 / Math.hypot(...a));

/** The way the phone's screen faces. */
export const PHONE_FACES = facing(PHONE.pitch, PHONE.yaw);

/** How much of a turn is left of the one that a tap at `at` gives the phone's spinner. */
const left = (t: number, at: number) => (1 - Math.min(1, Math.max(0, (t + TURN - at) / 1.1))) ** 3;

/** The sun's angle around the ring from its top, clockwise, `t` seconds from a spinner's start. */
export const turnAt = (t: number) => {
  // Integrated from the end, so that every way in ends at the same hour
  const slow = Math.exp(-Math.max(t - SLOWS, 0) / SLOWING);
  const tapped = Math.PI * 2 * (left(t, TAP - AGAIN) + left(t, TAP));
  const spent = SLOWING * slow - SLOWING * Math.exp(-(TURN - SLOWS) / SLOWING);
  return ARRIVES - PACE * (spent + Math.max(SLOWS - t, 0)) - CREEP * (TURN - t) - tapped;
};

/** The unit vector to the sun at an angle around the ring, `from` radians off its axis. */
export const sunAt = (angle: number, from: number): Vector => {
  const u = Math.sin(from) * Math.cos(angle);
  const a = -Math.cos(from);
  return [
    Math.sin(from) * Math.sin(angle),
    a * Math.sin(BENCH) + u * Math.cos(BENCH),
    a * Math.cos(BENCH) - u * Math.sin(BENCH),
  ];
};

/** The planet's radius against the way left to the phone. */
const size = (km: number) => RADIUS / km;

/** Makes the way in for a picture `aspect` times as wide as high. */
export function chart(aspect: number) {
  /** The lens over the picture's half height: a narrow picture sees more up and down. */
  const spread = (t: number) => Math.tan(Math.exp(lens(t)) / 2) * Math.max(1, aspect ** -0.55);
  // The phone lies on its side in a wide picture, so that the next spinner is as large in it
  const [width, height] = aspect > 1 ? [PHONE.long, PHONE.short] : [PHONE.short, PHONE.long];
  // A narrow picture swings less far round, which keeps the sun in it
  const swing = 0.36 * Math.min(1, 0.2 + 0.6 * aspect);
  const yaw = through([
    [5.8, 0],
    [6.7, swing * 0.3],
    [7.6, swing],
    [9, swing],
    [10.3, PHONE.yaw],
  ]);
  /** Kilometres from the phone where its screen just covers the picture. */
  const end = Math.min(width / aspect, height) / (2 * spread(TURN) * 1000) / 1.09;
  const reach = through(
    (
      [
        [0, RING * spread(0)],
        [0.6, RING * 1.09 * spread(0.6)],
        [1.6, 0.44 * spread(1.6)],
        [2.6, 0.95 * spread(2.6)],
        [3.8, 2.5 * spread(3.8)],
        [5.2, size(130)],
        [5.7, size(14)],
        [6.2, size(1)],
        [6.7, size(0.08)],
        [7.35, size(0.0062)],
        [8.4, size(0.0022)],
        [9, size(0.001)],
        [9.5, size(end * 4)],
        [10.4, size(end * 2.7)],
        [TURN - 0.3, size(end * 1.08)],
        [TURN, size(end)],
      ] satisfies Key[]
    ).map(([t, v]) => [t, Math.log(v)] as const),
  );

  const poseAt = (t: number) => {
    const km = RADIUS / Math.exp(reach(t));
    const from = facing(pitch(t), yaw(t));
    // Off the axis, but never so far down that the planet is in the way
    const down = RADIUS * axis(t);
    const above = from[1] * km + (km * km * (1 - from[1] ** 2)) / (2 * RADIUS);
    const drop = down / (1 + (down / (0.62 * above)) ** 4) ** 0.25;
    const position: Vector = [
      from[0] * km + PHONE.middle[0] / 1000,
      from[1] * km + (BASE + PHONE.middle[1]) / 1000 - drop,
      from[2] * km + PHONE.middle[2] / 1000,
    ];
    const half = spread(t);
    // The edge ahead stands an angle above the planet's middle, however far the eye is
    const [dx, dy, dz] = [position[0], position[1] + RADIUS, position[2]];
    const away = Math.max(Math.hypot(dx, dy, dz), RADIUS * (1 + 1e-9));
    const limb = -Math.atan2(dy, Math.hypot(dx, dz)) + Math.asin(RADIUS / away);
    const ahead = limb - Math.atan(edge(t) * half);
    const forward = scaled(facing(-ahead + (pitch(t) + ahead) * turned(t), yaw(t)), -1);
    const right = unit(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    return {
      position,
      forward,
      right: scaled(right, half * aspect),
      up: scaled(up, half),
      half,
      /** Kilometres from the phone. */
      km,
      /** The ring's radius against the picture's half height. */
      ring: Math.exp(reach(t)) / half,
      exposure: 2 ** stops(t),
      /** How much the light on the ground sets the exposure. */
      grounded: grounded(t),
      airglow: track(t),
      stars: stars(t),
      cities: cities(t),
      page: page(t),
      weather: weather(t),
      tint: tint(t),
      tilt: tilt(t),
      tap: tap(t),
      parted: parted(t),
      glance: glance(t),
      glare: glare(t),
      glow: glow(t),
      /** The planet's middle against the picture's half height. */
      middle: ((): number => {
        const c: Vector = [-position[0], -RADIUS - position[1], -position[2]];
        const dot = (a: Vector) => a[0] * c[0] + a[1] * c[1] + a[2] * c[2];
        return dot(up) / Math.max(dot(forward), 1e-9) / half;
      })(),
    };
  };

  return {
    poseAt,
    /** Half the phone's screen in metres, as it is held. */
    half: [width / 2, height / 2] as const,
    /** Metres of the phone's screen that the next page fills. */
    span: [2000 * end * spread(TURN) * aspect, 2000 * end * spread(TURN)] as const,
  };
}

export type Pose = ReturnType<ReturnType<typeof chart>['poseAt']>;

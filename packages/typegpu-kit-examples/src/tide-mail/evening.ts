import { d, std, type TgpuRoot } from 'typegpu';
import type { Bakes } from './bakes.ts';

export const Evening = d.struct({
  /** The way to the sun, and its light on a surface that faces it. */
  sun: d.vec3f,
  sunlight: d.vec3f,
  /** The light of the whole sky on level ground. */
  skylight: d.vec3f,
  /** The sky's colour low over the land, and high up. */
  low: d.vec3f,
  high: d.vec3f,
  cloud: d.vec3f,
  /** The colour of deep water. */
  deep: d.vec3f,
  /** Seconds the clouds have drifted. */
  time: d.f32,
  /** Where along the shore the sun glints off still water, in metres. */
  glint: d.f32,
});

type Hue = readonly [number, number, number];
interface Hour {
  /** Degrees above the horizon. */
  readonly height: number;
  readonly sunlight: Hue;
  readonly skylight: Hue;
  readonly low: Hue;
  readonly high: Hue;
  readonly cloud: Hue;
  readonly deep: Hue;
}

/** From late afternoon, through sunset, into the blue hour. */
const HOURS: readonly Hour[] = [
  {
    height: 27,
    sunlight: [4.1, 3.1, 2.05],
    skylight: [0.44, 0.52, 0.72],
    low: [1.05, 0.86, 0.66],
    high: [0.36, 0.56, 0.86],
    cloud: [1.5, 1.24, 1.0],
    deep: [0.02, 0.15, 0.17],
  },
  {
    height: 15.5,
    sunlight: [3.9, 2.02, 0.92],
    skylight: [0.19, 0.18, 0.38],
    low: [1.35, 0.56, 0.2],
    high: [0.2, 0.2, 0.42],
    cloud: [2.3, 1.12, 0.52],
    deep: [0.004, 0.13, 0.17],
  },
  {
    height: 9,
    sunlight: [1.7, 0.62, 0.5],
    skylight: [0.2, 0.25, 0.52],
    low: [0.95, 0.36, 0.36],
    high: [0.1, 0.17, 0.42],
    cloud: [0.95, 0.36, 0.42],
    deep: [0.008, 0.045, 0.085],
  },
];

/** The sun stands over the land to the left, so ridges throw shadows toward the reader. */
const AZIMUTH = 2.42;

/** The evening's light at `hour`, from 0 for late afternoon to 1 for the blue hour. */
export function eveningAt(hour: number) {
  const at = Math.min(Math.max(hour, 0), 1) * (HOURS.length - 1);
  const index = Math.min(Math.floor(at), HOURS.length - 2);
  const [from, to] = [HOURS[index]!, HOURS[index + 1]!];
  const t = at - index;
  const blend = (a: Hue, b: Hue) =>
    d.vec3f(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t);
  const height = ((from.height + (to.height - from.height) * t) * Math.PI) / 180;
  return {
    sun: d.vec3f(
      Math.cos(AZIMUTH) * Math.cos(height),
      Math.sin(AZIMUTH) * Math.cos(height),
      Math.sin(height),
    ),
    sunlight: blend(from.sunlight, to.sunlight),
    skylight: blend(from.skylight, to.skylight),
    low: blend(from.low, to.low),
    high: blend(from.high, to.high),
    cloud: blend(from.cloud, to.cloud),
    deep: blend(from.deep, to.deep),
  };
}

/** The sun and the sky every surface reflects. */
export function createEvening(root: TgpuRoot, bakes: Bakes) {
  const evening = root.createUniform(Evening);

  /** The sky in direction `way`, blurred to mip level `blur` of its clouds. */
  const sky = (way: d.v3f, blur: number) => {
    'use gpu';
    const q = way.xy / (std.max(way.z, 0) + 0.35);
    const land = std.smoothstep(-0.2, 0.55, q.y - q.x * 0.2);
    const clear = std.mix(evening.$.high, evening.$.low, land);
    const uv = q * d.vec2f(1.1, 1.5) + d.vec2f(evening.$.time * 0.0035 + 0.2, 0.31);
    const cover = std.textureSampleLevel(bakes.clouds.$, bakes.smooth.$, uv, blur).x;
    const lit = evening.$.cloud * (0.42 + 0.58 * land);
    return std.mix(clear, lit, cover * 0.85);
  };

  return { uniform: evening, sky };
}

export type EveningParts = ReturnType<typeof createEvening>;

import { ao } from '@typegpu/kit';
import { std, type d } from 'typegpu';
import { clamp } from '../home/geometry.ts';

export type Settings = d.Infer<typeof ao.Settings>;

/** A point of the cut: across the screen and up from the ground, in world units. */
export type Point = readonly [x: number, height: number];

/** One depth read of the walk. */
export interface Step {
  /** The pixel it read, which can lie off the screen, where the read counts for nothing. */
  readonly pixel: number;
  /** Where the depth there puts the surface. */
  readonly at: Point;
  /** How much the read counts, from 1 near the pixel to 0 at the end of the reach. */
  readonly weight: number;
  /** The cosine of the horizon it gives, eased towards the lowest by `weight`. */
  readonly horizon: number;
}

/** What the walk from one pixel finds on one side. */
export interface Side {
  readonly steps: readonly Step[];
  /** The step that set the horizon, if one rose above the pixel's own surface. */
  readonly highest: Step | undefined;
  /** The horizon's angle from the direction to the eye, in radians, positive to the right. */
  readonly angle: number;
}

export interface Trace {
  readonly pixel: number;
  readonly at: Point;
  readonly left: Side;
  readonly right: Side;
  /** The share of the sky this slice leaves open, before the denoise averages it and raises it to `power`. */
  readonly visibility: number;
}

// The trace's constants in ao.ts, which it keeps to itself
const STEPS = 3;
const REACH = 1.457;
const FALLOFF = 0.615;
const CLOSEST = 1.3;
const HALF_PI = Math.PI / 2;
const GOLDEN = 0.6180339887498949;
/** The least light the denoise leaves. */
const LEAST = 0.03;
/** Slope-adjusted surface tolerance and slope cap for the 3 × 3 denoise. */
const DENOISE_SAME = 0.01;
const DENOISE_CAP = 0.07;
const PAIRS = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
] as const;

/**
 * The eye's height over the ground. The orthographic trace sees the same from any height, and the
 * denoise's test for the same surface scales with it.
 */
const EYE = 2;

/** The width of a pixel on the surface, in world units. */
const TEXEL = 0.025;

/**
 * Ground with a crease, a block and a thinner one a narrow gap away. Walls stand on pixel edges.
 */
const PROFILE: readonly Point[] = [
  [0, 0],
  [0.6, 0],
  [0.8, -0.3],
  [1, 0],
  [1.55, 0],
  [1.55, 0.25],
  [2, 0.25],
  [2, 0],
  [2.25, 0],
  [2.25, 0.25],
  [2.35, 0.25],
  [2.35, 0],
  [3, 0],
];

/** As the picture draws a view-space point `[x, z]`, z away from the eye. */
const drawn = ([x, z]: readonly [number, number]): Point => [x, EYE - z];

/** The step whose horizon rose highest above `low`, if one did. */
const highest = (steps: readonly Step[], low: number) =>
  steps.reduce<Step | undefined>(
    (best, step) => (step.horizon > (best?.horizon ?? low + 1e-6) ? step : best),
    undefined,
  );

/** A side the walk never left, whose horizon is the surface itself. */
const open = (angle: number): Side => ({ steps: [], highest: undefined, angle });

/** Each pixel's deterministic step offset from the Graeco-Latin 3 × 3 rank-1 lattice. */
const jitterAt = (px: number, py: number) => {
  const x = ((px % 3) + 3) % 3;
  const y = ((py % 3) + 3) % 3;
  const rank = 3 * ((x + y) % 3) + ((x + 2 * y) % 3);
  return std.fract(rank * GOLDEN);
};

export interface Options {
  readonly profile?: readonly Point[];
  readonly settings?: Partial<Settings>;
}

/**
 * One slice of `ao.create`'s trace on the CPU, over the depth an orthographic eye straight above a
 * cut surface draws: a row of pixels, and the one direction that lies in the cut.
 */
export function createProgram({ profile = PROFILE, settings: given }: Options = {}) {
  /** Patched as `occlusion.settings` is. */
  const settings: Settings = { ...ao.defaults, ...given };
  const pixels = Math.round(profile.at(-1)![0] / TEXEL);

  /** The height of the surface the eye sees at `x`. */
  const heightAt = (x: number) => {
    for (let i = 1; i < profile.length; i++) {
      const [x0, y0] = profile[i - 1];
      const [x1, y1] = profile[i];
      if (x >= x0 && x < x1) return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
    }
    return profile.at(x < profile[0][0] ? 0 : -1)![1];
  };

  /** The depth prepass: the distance from the eye at each pixel centre. */
  const depth = Float64Array.from({ length: pixels }, (_, i) => EYE - heightAt((i + 0.5) * TEXEL));

  // In view space a point is [x, z]: x across the screen, z away from the eye. The eye is
  // orthographic, so the direction to it is [0, -1] from every pixel
  const placed = (sample: number): [number, number] => [
    sample * TEXEL,
    depth[clamp(Math.floor(sample), 0, pixels - 1)],
  ];

  /**
   * `fromDepth` on one axis: the normal from the neighbour nearer in depth, as its angle from the
   * direction to the eye, `n` in the trace.
   */
  const normalAt = (pixel: number, center: readonly [number, number]) => {
    const left = placed(pixel - 0.5);
    const right = placed(pixel + 1.5);
    const rightward =
      pixel === 0 ||
      (pixel < pixels - 1 && Math.abs(right[1] - center[1]) < Math.abs(center[1] - left[1]));
    const across = rightward
      ? [right[0] - center[0], right[1] - center[1]]
      : [center[0] - left[0], center[1] - left[1]];
    const length = Math.hypot(across[0], across[1]);
    // The cross product with the screen's other axis, which the cut leaves flat
    const facing: readonly [number, number] = [across[1] / length, -across[0] / length];
    const cosNormal = std.saturate(-facing[1]);
    return { facing, cosNormal, n: Math.sign(facing[0]) * Math.acos(cosNormal) };
  };

  /** `horizonOf`: the cosine of the horizon a sample gives, eased to `low` by XeGTAO's falloff. */
  const horizonOf = (
    sample: number,
    center: readonly [number, number],
    facing: readonly [number, number],
    low: number,
  ): Step => {
    const at = placed(sample);
    const delta = [at[0] - center[0], at[1] - center[1]];
    const length = Math.hypot(delta[0], delta[1]);
    const reach = settings.radius * REACH;
    const range = FALLOFF * reach;
    const inside = sample >= 0 && sample < pixels;
    const weight = inside ? std.saturate((reach - length) / range) : 0;
    const abovePlane = delta[0] * facing[0] + delta[1] * facing[1] > length * 2e-3;
    const valid = inside && length > 1e-6 && length < reach && abovePlane;
    return {
      pixel: Math.floor(sample),
      at: drawn(at),
      weight,
      horizon: valid ? std.mix(low, -delta[1] / length, weight) : low,
    };
  };

  /**
   * The trace's fragment for `pixel`, with one slice turned into the cut. `jitter` is the step
   * offset from 0 to 1, drawn from the 3 × 3 lattice for each pixel.
   */
  const trace = (pixel: number, jitter = 0.5): Trace => {
    const position = pixel + 0.5;
    const center = placed(position);
    const { facing, cosNormal, n } = normalAt(pixel, center);
    const low0 = Math.cos(n + HALF_PI);
    const low1 = Math.cos(n - HALF_PI);

    const reach = settings.radius * REACH;
    const spread = reach / TEXEL;
    const base = { pixel, at: drawn(center) };
    if (spread < CLOSEST) {
      return { ...base, left: open(n - HALF_PI), right: open(n + HALF_PI), visibility: 1 };
    }
    const closest = CLOSEST / spread;

    const right: Step[] = [];
    const left: Step[] = [];
    for (let step = 0; step < STEPS; step++) {
      const shift = std.fract(jitter + step * STEPS * GOLDEN);
      const s = ((step + shift) / STEPS) * ((step + shift) / STEPS) + closest;
      const offset = std.round(spread * s);
      right.push(horizonOf(position + offset, center, facing, low0));
      left.push(horizonOf(position - offset, center, facing, low1));
    }
    const horizon0 = Math.max(low0, ...right.map((step) => step.horizon));
    const horizon1 = Math.max(low1, ...left.map((step) => step.horizon));

    const h0 = n + Math.max(-Math.acos(clamp(horizon1, -1, 1)) - n, -HALF_PI);
    const h1 = n + Math.min(Math.acos(clamp(horizon0, -1, 1)) - n, HALF_PI);
    const arc0 = (cosNormal + 2 * h0 * Math.sin(n) - Math.cos(2 * h0 - n)) / 4;
    const arc1 = (cosNormal + 2 * h1 * Math.sin(n) - Math.cos(2 * h1 - n)) / 4;
    // Normalize by the slice's unoccluded arc and fade small screen radii towards 1
    const openArc = cosNormal + n * Math.sin(n);
    const rawVis = openArc > 1e-6 ? (arc0 + arc1) / openArc : 1;
    const visibility = std.mix(rawVis, 1, std.saturate((10 - spread) / 100) * 0.5);

    return {
      ...base,
      left: { steps: left, highest: highest(left, low1), angle: h0 },
      right: { steps: right, highest: highest(right, low0), angle: h1 },
      visibility,
    };
  };

  return {
    settings,
    profile,
    texel: TEXEL,
    pixels,
    heightAt,
    trace,

    /** How far from the pixel a depth read still counts, in world units: `radius` × 1.457. */
    get reach() {
      return settings.radius * REACH;
    },

    /**
     * The denoise at `pixel`: opposite pairs in the 3 × 3 neighbourhood weighed by their second
     * difference, averaged, raised to `power` and never below 0.03. The cut repeats the row above
     * and below, which differ only in their lattice offset.
     */
    kept(pixel: number) {
      const middle = depth[pixel];
      const tol = Math.max(Math.abs(middle) * DENOISE_SAME, 1e-4);
      const cap = Math.max(Math.abs(middle) * DENOISE_CAP, 1e-4);
      let sum = trace(pixel, jitterAt(pixel, 1)).visibility;
      let total = 1;
      for (const [dx, dy] of PAIRS) {
        const ax = pixel + dx;
        const bx = pixel - dx;
        const inA = ax >= 0 && ax < pixels;
        const inB = bx >= 0 && bx < pixels;
        const dA = depth[clamp(ax, 0, pixels - 1)];
        const dB = depth[clamp(bx, 0, pixels - 1)];
        const diffA = Math.abs(dA - middle);
        const diffB = Math.abs(dB - middle);
        const second = Math.abs(dA + dB - 2 * middle);
        const useSecond = inA && inB && diffA < cap && diffB < cap;
        const errA = useSecond ? Math.min(diffA, second) : diffA;
        const errB = useSecond ? Math.min(diffB, second) : diffB;
        const wA = inA ? std.saturate(2 - errA / tol) : 0;
        const wB = inB ? std.saturate(2 - errB / tol) : 0;
        if (wA > 0) sum += trace(ax, jitterAt(ax, 1 + dy)).visibility * wA;
        if (wB > 0) sum += trace(bx, jitterAt(bx, 1 - dy)).visibility * wB;
        total += wA + wB;
      }
      return Math.max(std.pow(std.saturate(sum / total), settings.power), LEAST);
    },
  };
}

export type Program = ReturnType<typeof createProgram>;

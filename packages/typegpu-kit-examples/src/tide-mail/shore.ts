import { passes } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuBindGroup } from 'typegpu';
import { GRAIN_METRES, LACE_METRES, type Bakes } from './bakes.ts';
import { SLOPE, type BeachParts } from './beach.ts';
import type { EveningParts } from './evening.ts';
import { standing, type Sand } from './sand.ts';
import { DRIFT, floating, type Sea } from './sea.ts';

const DRY = d.vec3f(0.66, 0.43, 0.27);
const WET = d.vec3f(0.066, 0.041, 0.037);
const FOAM = d.vec3f(0.92, 0.88, 0.84);
/** Light that comes through a wave. */
const GLASS = d.vec3f(0.01, 0.1, 0.095);
const SILT = d.vec3f(0.34, 0.22, 0.14);
/** How fast water takes red, green and blue from light, per metre, exaggerated for its depth. */
const ABSORB = d.vec3f(42, 10, 8);

/** Ripples per metre, along the shore and up it. */
const RIPPLES = d.vec2f(24, 58);

/** Sunlight that ripples gather into threads, from 0 to about 1, found by bending `p` over and over. */
const threads = (at: d.v2f, time: number) => {
  'use gpu';
  // The sum below only evens out this far from the origin
  const p = at - 250;
  let q = d.vec2f(p);
  let sum = d.f32(1);
  for (const i of std.range(0, 4)) {
    const t = time * 0.9 * (1 - 3.5 / (d.f32(i) + 1));
    q = p + d.vec2f(std.cos(t - q.x) + std.sin(t + q.y), std.sin(t - q.y) + std.cos(t + q.x));
    const way = d.vec2f(p.x / (std.sin(q.x + t) * 200), p.y / (std.cos(q.y + t) * 200));
    sum += 1 / std.length(way);
  }
  return std.saturate(std.pow(std.abs(1.17 - std.pow(sum / 4, 1.4)), 8));
};

/** Draws the whole beach: sand and its shadows, and the water over it. */
export function createShore(options: {
  readonly beach: BeachParts;
  readonly evening: EveningParts;
  readonly bakes: Bakes;
  readonly sand: Sand;
  readonly sea: Sea;
}) {
  const { beach, evening, bakes, sand, sea } = options;

  const sandAt = (p: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(standing.$.sand, bakes.smooth.$, beach.uvAt(p), 0);
  };
  const waterAt = (uv: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(sea.surface.$, bakes.smooth.$, uv, 0);
  };

  const laceAt = (p: d.v2f, level: number) => {
    'use gpu';
    return std.textureSampleLevel(bakes.lace.$, bakes.tiled.$, p / LACE_METRES, level).xy;
  };

  /** The water at `uv` through a cubic B-spline, which rounds the grid's corners off. */
  const smoothWater = (uv: d.v2f) => {
    'use gpu';
    const size = beach.uniform.$.size;
    const at = uv * size - 0.5;
    const cell = std.floor(at);
    const f = at - cell;
    const w0 = ((1 - f) * (1 - f) * (1 - f)) / 6;
    const w1 = 2 / 3 - (f * f * (2 - f)) / 2;
    const w3 = (f * f * f) / 6;
    const w2 = 1 - w0 - w1 - w3;
    const low = w0 + w1;
    const high = w2 + w3;
    const a = (cell - 0.5 + w1 / low) / size;
    const b = (cell + 1.5 + w3 / high) / size;
    return (
      (waterAt(a) * low.x + waterAt(d.vec2f(b.x, a.y)) * high.x) * low.y +
      (waterAt(d.vec2f(a.x, b.y)) * low.x + waterAt(b) * high.x) * high.y
    );
  };

  /** Sunlit sand at `p`, `wet` from 0 to 1, with `sun` and `sky` shares of their light. */
  const sandColor = (
    p: d.v2f,
    state: d.v4f,
    lean: d.v2f,
    sun: number,
    sky: number,
    wet: number,
  ) => {
    'use gpu';
    const level = std.max(d.f32(0), std.log2((beach.uniform.$.pixel * 1024) / GRAIN_METRES));
    const grain = std.textureSampleLevel(bakes.grain.$, bakes.tiled.$, p / GRAIN_METRES, level);
    const rough = (1 - state.w * 0.3) * (1 - wet * 0.4);
    const slope = lean + (grain.xy - 0.5) * 2.6 * rough;
    const normal = std.normalize(d.vec3f(-slope.x, -slope.y - SLOPE, 1));
    const shade = 1 + (grain.z - 0.5) * 1.5 * (1 - state.w * 0.35);
    const albedo = std.mix(DRY, WET, wet) * shade * (1 - state.w * 0.2 * (1 - wet));
    // Damp sand scatters, so a slope that faces the low sun never burns out
    const straight = std.saturate(std.dot(normal, evening.uniform.$.sun));
    const facing = (1.14 * straight) / (1 + 0.5 * straight);
    const spark = grain.w * sun * (1 - wet) * 1.6;
    // Light the lit sand throws back up warms the shade beside it
    const bounced =
      evening.uniform.$.sunlight * d.vec3f(0.05, 0.034, 0.02) * (0.24 + 2.6 * (1 - sky));
    return (
      albedo *
      (evening.uniform.$.sunlight * facing * sun +
        evening.uniform.$.skylight * sky +
        bounced +
        spark)
    );
  };

  const pixelOf = (corner: { uv: d.v2f }) => {
    'use gpu';
    const ray = beach.rayAt(corner.uv);
    const toEye = std.normalize(ray * -1);
    const level = beach.hit(ray);
    const aside = toEye.xy / toEye.z;
    let p = level + aside * sandAt(level).x;
    p = level + aside * sandAt(p).x;

    const uv = beach.uvAt(p);
    const state = sandAt(p);
    const relief = std.textureSampleLevel(sand.relief.$, bakes.smooth.$, uv, 0);
    const water = smoothWater(uv);
    const sunk = beach.sunk(p);
    const depth = water.x + sunk - state.x;
    const soft = std.fwidth(depth);
    const cover = std.smoothstep(0.00015, 0.00035 + soft, depth);

    // Dry and drying sand, with the sky in what water still stands on it
    let color = sandColor(p, state, relief.zw, relief.x, relief.y, state.y);
    const filmed = std.normalize(d.vec3f(relief.zw * -0.7 - d.vec2f(0, SLOPE), 1));
    // Its grains spread the mirror toward the open sky overhead
    const film = evening.sky(std.reflect(toEye * -1, filmed) + d.vec3f(0, -0.45, 0.2), 1.6);
    const grazing = 1 - std.saturate(std.dot(filmed, toEye));
    const sheen =
      state.z *
      (0.08 + 0.26 * state.z * state.z + 0.8 * grazing ** 3) *
      (0.35 + 0.65 * relief.y) *
      filmed.z ** 6;
    color = std.mix(color, film, sheen);

    const time = evening.uniform.$.time;
    const phase = std.fract(time / DRIFT);
    const second = std.abs(phase * 2 - 1);
    const drift = std.textureSampleLevel(floating.$.drift, bakes.smooth.$, uv, 0);
    // Where the water has squeezed the pattern together it blurs into plain froth
    const packed = std.max(
      std.length(std.fwidth(p + drift.xy)),
      std.length(std.fwidth(p + drift.zw)),
    );
    // And where a wave has pulled it into streaks it fades
    const up = d.vec2f(0, 4 / beach.uniform.$.size);
    const upper = std.textureSampleLevel(floating.$.drift, bakes.smooth.$, uv + up, 0);
    const lower = std.textureSampleLevel(floating.$.drift, bakes.smooth.$, uv - up, 0);
    const change = (upper - lower) / (8 * beach.uniform.$.cell) + d.vec4f(0, 1, 0, 1);
    const pulled = d.vec2f(std.length(change.xy), std.length(change.zw));
    const whole = std.smoothstep(d.vec2f(0.2), d.vec2f(0.7), pulled);
    const foam = std.textureSampleLevel(floating.$.foam, bakes.smooth.$, uv, 0);

    // Letters and moats, which hold still water and stay clear of foam
    const dent = std.max(
      std.smoothstep(-0.0005, -0.004, state.x),
      std.smoothstep(0.985, 0.9, relief.y),
    );
    const hollow = dent * std.saturate(beach.bed(p) * 160);

    if (cover > 0.001) {
      const step = 1 / beach.uniform.$.size;
      const right = smoothWater(uv + d.vec2f(step, 0)).x;
      const left = smoothWater(uv - d.vec2f(step, 0)).x;
      const above = smoothWater(uv + d.vec2f(0, step)).x;
      const below = smoothWater(uv - d.vec2f(0, step)).x;
      const wide = beach.uniform.$.cell;
      const fall = d.vec2f(right - left, above - below) / (2 * wide);
      const slope = fall / (1 + std.length(fall) * 1.2);
      const speed = std.length(water.zw);

      const first = perlin2d.sampleWithGradient((p + drift.xy * 0.3) * RIPPLES + time * 0.9);
      const next = perlin2d.sampleWithGradient((p + drift.zw * 0.3) * RIPPLES + 40 + time * 0.9);
      const ripple = std.mix(first.yz, next.yz, second);
      const lively = std.smoothstep(0.03, 0.6, speed) * 0.05 + std.saturate(depth * 22) * 0.035;

      // The water's edge rounds over where it meets the sand
      const inward = slope - relief.zw;
      const steep = std.length(inward);
      const lip = 0.5 * std.exp(-depth / 0.0008) * std.smoothstep(0.03, 0.3, steep);
      const rounded = (inward / std.max(steep, 1e-4)) * lip;
      // The level counts from the still sea past the shore, and from the sloping bed above it
      const land = beach.landed(p);
      const tilt = slope + ripple * lively + rounded + d.vec2f(0, SLOPE * land);
      const normal = std.normalize(d.vec3f(-tilt.x, -tilt.y, 1));

      // What lies under it, bent, lit through it and tinted by it
      const under = p - normal.xy * std.min(depth, 0.03) * 1.6;
      const floorAt = beach.uvAt(under);
      const floorState = sandAt(under);
      const floorLight = std.textureSampleLevel(sand.relief.$, bakes.smooth.$, floorAt, 0);
      const bend = (right + left + above + below - 4 * water.x) / (wide * wide);
      const focus = std.clamp(1 - bend * std.min(depth, 0.02) * 2.2, 0.45, 2.6);
      const sun = std.mix(floorLight.x, 0.7, std.saturate(depth * 45)) * focus;
      let seen = sandColor(
        under,
        floorState,
        floorLight.zw * 0.6,
        sun,
        0.4 + 0.6 * floorLight.y,
        // Running water is full of light, and only a still film lets its sand look dark
        std.mix(d.f32(0.97), d.f32(0.74), std.smoothstep(0.004, 0.02, depth)),
      );
      // The ripples gather sunlight into threads on the sand
      // Two sizes across each other hide that each repeats
      const along = under * 36 + ripple * 0.3;
      const crossed =
        d.vec2f(under.x * 18 - under.y * 16, under.x * 16 + under.y * 18) + ripple * 0.2;
      const caustic =
        std.min(threads(along, time), threads(crossed, time * 0.8)) *
        std.saturate(depth * 60 - 0.2);
      seen *= 1 + caustic * std.exp(-depth * 22) * 5 * (0.2 + 0.8 * floorLight.x);
      const light = evening.uniform.$.sunlight * 0.12 + evening.uniform.$.skylight;
      seen *= std.exp(ABSORB * -depth);
      seen += evening.uniform.$.deep * light * (1 - std.exp(-depth * 24));
      // The low sun shines through the face that a wave turns away from it
      const face = std.dot(slope + d.vec2f(0, SLOPE * land), evening.uniform.$.sun.xy);
      const away = std.saturate((face - 0.034) * 3.4);
      seen += GLASS * evening.uniform.$.sunlight * away * std.saturate(depth * 50);
      const murky = foam.y * (1 - std.exp(-depth * 90)) * 0.05;
      seen = std.mix(seen, SILT * light * 1.3, murky);

      // A thin film over open sand mirrors no less than the wet sand it leaves
      const thin = 1 - std.smoothstep(0.006, 0.032, depth);
      seen = std.mix(seen, film, sheen * thin * (1 - hollow));
      const facing = std.saturate(std.dot(normal, toEye));
      // Only water that stands still in a hollow turns into a mirror; a film shows its sand
      const still = 1 - std.smoothstep(0.03 + 0.07 * hollow, 0.3 + 0.35 * hollow, speed);
      const pooled =
        std.smoothstep(0.0012, 0.0042, depth) * (1 - std.smoothstep(0.014, 0.03, depth));
      const mirror =
        0.05 +
        still * pooled * (0.08 + 0.66 * hollow) +
        0.95 * std.saturate(depth * 160) * (1 - facing) ** 4;
      // The words lean their mirror to the bright low sky, wherever they lie in the picture
      const lowered = d.vec3f(0, hollow * 0.55, 0);
      const reflected = evening.sky(std.reflect(toEye * -1, normal) + lowered, d.f32(0));
      let surface = std.mix(seen, reflected, std.saturate(mirror));
      const halfway = std.normalize(toEye + evening.uniform.$.sun);
      const glint = std.pow(std.saturate(std.dot(normal, halfway)), 90);
      surface += evening.uniform.$.sunlight * glint * 1.4 * (0.3 + 0.7 * relief.x);
      // A gust tilts the water in the letters into the sun, one after another
      const passing = (p.x * 0.92 + p.y * 0.3 - evening.uniform.$.glint) / 0.06;
      const caught = std.exp(-passing * passing) * hollow * still * std.saturate(depth * 500);
      surface += evening.uniform.$.sunlight * caught * 0.7;
      color = std.mix(color, surface, cover);
    }

    // Foam opens into lace as it thins, on the water and left on the sand
    // The still sea keeps a thin line of it, which breathes
    const resting = std.saturate((depth - 0.008) / 0.004);
    const rim =
      std.exp(-resting * resting * 3) *
      std.smoothstep(0.001, 0.004, depth) *
      std.smoothstep(0.012, 0.004, std.abs(beach.bed(p))) *
      (0.5 + 0.12 * std.sin(evening.uniform.$.time * 1.3 + p.x * 4));
    const torn = laceAt(p * 0.31 + drift.xy * 0.31, d.f32(4.5)).x;
    // A running edge is all froth, and slow water over smoothed sand has let go of its foam
    const run = std.smoothstep(0.12, 0.45, water.w) * std.smoothstep(0.02, 0.004, depth);
    const calm = state.w * std.smoothstep(0.55, 0.15, std.length(water.zw));
    const amount =
      std.max(
        std.max(foam.x, run) * (0.5 + 1.1 * torn) * (1 - std.smoothstep(0.03, 0.055, sunk)),
        rim,
      ) *
      std.max(cover, state.z * 0.8) *
      (1 - 0.7 * std.smoothstep(0.001, -0.005, state.x)) *
      (1 - 0.8 * calm);
    if (amount > 0.02) {
      const texels = std.max(
        d.f32(0),
        std.log2((std.max(beach.uniform.$.pixel, packed * 0.8) * 512) / LACE_METRES),
      );
      const first = laceAt(p + drift.xy, texels);
      const next = laceAt(p + drift.zw + 0.23, texels);
      const thin = 1 - amount * 0.8;
      const web = std.mix(
        std.smoothstep(thin, thin + 0.3, first.x) * whole.x,
        std.smoothstep(thin, thin + 0.3, next.x) * whole.y,
        second,
      );
      const froth = std.mix(first.y, next.y, second);
      // Each thread stands up from the water, bright toward the sun and dim behind
      const across = evening.uniform.$.sun.xy * 0.0035;
      const behind = std.mix(
        laceAt(p + drift.xy + across, texels).x,
        laceAt(p + drift.zw + 0.23 + across, texels).x,
        second,
      );
      const raised = std.mix(first.x, next.x, second) - behind;
      const lit =
        evening.uniform.$.sunlight * std.saturate(0.42 + raised * 0.8) * (0.3 + 0.7 * relief.x) +
        evening.uniform.$.skylight * 0.8;
      const body = 0.5 + 0.5 * froth;
      color = std.mix(color, FOAM * lit * (0.7 + 0.3 * body), web * (0.3 + 0.65 * amount * body));
    }
    return d.vec4f(color, 1);
  };

  let sandGroup: TgpuBindGroup<typeof standing.entries> | undefined;
  let foamGroup: TgpuBindGroup<typeof floating.entries> | undefined;
  return {
    drawing: passes.drawing({
      ...passes.fullScreen,
      label: 'beach',
      pixelOf,
      draw: (pass) => {
        pass.setBindGroup(standing, sandGroup!);
        pass.setBindGroup(floating, foamGroup!);
        pass.draw(3);
      },
    }),
    /** Draws the newest sand and foam. */
    update() {
      sandGroup = sand.standing;
      foamGroup = sea.floating;
    },
  };
}

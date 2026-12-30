import { passes } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuBindGroup } from 'typegpu';
import { GRAIN_METRES, LACE_METRES, type Bakes } from './bakes.ts';
import { SLOPE, type BeachParts } from './beach.ts';
import type { EveningParts } from './evening.ts';
import { standing } from './sand.ts';
import { DRIFT, floating, type Sea } from './sea.ts';
import type { Sand } from './sand.ts';

const DRY = d.vec3f(0.66, 0.43, 0.27);
const WET = d.vec3f(0.078, 0.047, 0.04);
const FOAM = d.vec3f(0.92, 0.88, 0.84);
const SILT = d.vec3f(0.34, 0.22, 0.14);
/** How fast water takes red, green and blue from light, per metre, exaggerated for its depth. */
const ABSORB = d.vec3f(42, 10, 8);

/** Ripples per metre, along the shore and up it. */
const RIPPLES = d.vec2f(24, 58);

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
    return std.textureSampleLevel(bakes.lace.$, bakes.tiled.$, p / LACE_METRES, level).xyz;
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
  const sandColor = (p: d.v2f, state: d.v4f, lean: d.v2f, sun: number, sky: number, wet: number) => {
    'use gpu';
    const level = std.max(d.f32(0), std.log2((beach.uniform.$.pixel * 1024) / GRAIN_METRES));
    const grain = std.textureSampleLevel(bakes.grain.$, bakes.smooth.$, p / GRAIN_METRES, level);
    const rough = (1 - state.w * 0.3) * (1 - wet * 0.4);
    const slope = lean + (grain.xy - 0.5) * 2.6 * rough;
    const normal = std.normalize(d.vec3f(-slope.x, -slope.y - SLOPE, 1));
    const shade = 1 + (grain.z - 0.5) * 1.5 * (1 - state.w * 0.35);
    const albedo = std.mix(DRY, WET, wet) * shade * (1 + state.w * 0.08);
    const facing = std.saturate(std.dot(normal, evening.uniform.$.sun));
    const spark = grain.w * sun * (1 - wet) * 1.6;
    // Light the lit sand throws back up warms the shade beside it
    const bounced = evening.uniform.$.sunlight * d.vec3f(0.05, 0.036, 0.026) * (1.2 - sky);
    return (
      albedo *
      (evening.uniform.$.sunlight * facing * sun + evening.uniform.$.skylight * sky + bounced + spark)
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
    const film = evening.sky(std.reflect(toEye * -1, filmed), 2.6);
    const grazing = 1 - std.saturate(std.dot(filmed, toEye));
    const sheen = state.z * (0.11 + 0.8 * grazing ** 3) * (0.35 + 0.65 * relief.y);
    color = std.mix(color, film, sheen);

    const time = evening.uniform.$.time;
    const phase = std.fract(time / DRIFT);
    const second = std.abs(phase * 2 - 1);
    const drift = std.textureSampleLevel(floating.$.drift, bakes.smooth.$, uv, 0);
    const foam = std.textureSampleLevel(floating.$.foam, bakes.smooth.$, uv, 0);

    if (cover > 0.001) {
      const step = 1 / beach.uniform.$.size;
      const right = smoothWater(uv + d.vec2f(step, 0)).x;
      const left = smoothWater(uv - d.vec2f(step, 0)).x;
      const above = smoothWater(uv + d.vec2f(0, step)).x;
      const below = smoothWater(uv - d.vec2f(0, step)).x;
      const wide = beach.uniform.$.cell;
      const slope = d.vec2f(right - left, above - below) / (2 * wide);
      const speed = std.length(water.zw);

      const first = perlin2d.sampleWithGradient((p + drift.xy * 0.3) * RIPPLES + time * 0.9);
      const next = perlin2d.sampleWithGradient((p + drift.zw * 0.3) * RIPPLES + 40 + time * 0.9);
      const ripple = std.mix(first.yz, next.yz, second);
      const lively = std.smoothstep(0.03, 0.6, speed) * 0.05 + std.saturate(depth * 22) * 0.035;

      // The water's edge rounds over where it meets the sand
      const inward = slope - relief.zw;
      const steep = std.length(inward);
      const lip = 0.7 * std.exp(-depth / 0.0011) * std.smoothstep(0.03, 0.3, steep);
      const rounded = (inward / std.max(steep, 1e-4)) * lip;
      // The level counts from the still sea past the shore, and from the sloping bed above it
      const land = std.saturate(0.5 + beach.bed(p) / (SLOPE * wide * 2));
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
      let seen = sandColor(under, floorState, floorLight.zw * 0.6, sun, 0.4 + 0.6 * floorLight.y, d.f32(1));
      // The ripples gather sunlight into threads on the sand
      const bent = under * 1.9 + ripple * 0.006;
      const threads = std.min(
        laceAt(bent + d.vec2f(time * 0.034, time * 0.021), d.f32(0)).z,
        laceAt(bent * 1.23 + d.vec2f(0.3 - time * 0.029, time * 0.026), d.f32(0)).z,
      );
      const caustic = threads ** 2 * std.saturate(depth * 130 - 0.12) * std.exp(-depth * 24);
      seen *= 1 + caustic * 9 * (0.2 + 0.8 * floorLight.x);
      const light = evening.uniform.$.sunlight * 0.12 + evening.uniform.$.skylight;
      seen *= std.exp(ABSORB * -depth);
      seen += evening.uniform.$.deep * light * (1 - std.exp(-depth * 24));
      const murky = foam.y * (1 - std.exp(-depth * 90)) * 0.09;
      seen = std.mix(seen, SILT * light * 1.3, murky);

      const facing = std.saturate(std.dot(normal, toEye));
      // Only water that stands still in a hollow turns into a mirror; a film shows its sand
      const still = 1 - std.smoothstep(0.03, 0.3, speed);
      const pooled = std.smoothstep(0.0012, 0.0042, depth) * (1 - std.smoothstep(0.014, 0.03, depth));
      const dent = std.max(std.smoothstep(0.002, -0.004, state.x), std.smoothstep(0.985, 0.9, relief.y));
      const hollow = dent * std.saturate(beach.bed(p) * 160);
      const mirror = 0.05 + still * pooled * (0.08 + 0.66 * hollow) + 0.95 * (1 - facing) ** 4;
      const reflected = evening.sky(std.reflect(toEye * -1, normal), d.f32(0));
      let surface = std.mix(seen, reflected, std.saturate(mirror));
      const halfway = std.normalize(toEye + evening.uniform.$.sun);
      const glint = std.pow(std.saturate(std.dot(normal, halfway)), 90);
      surface += evening.uniform.$.sunlight * glint * 1.4 * (0.3 + 0.7 * relief.x);
      color = std.mix(color, surface, cover);
    }

    // Foam opens into lace as it thins, on the water and left on the sand
    const amount = foam.x * std.max(cover, state.z * 0.8);
    if (amount > 0.02) {
      const texels = std.max(d.f32(0), std.log2((beach.uniform.$.pixel * 512) / LACE_METRES));
      const first = laceAt(p + drift.xy, texels);
      const next = laceAt(p + drift.zw + 0.23, texels);
      const thin = 1 - amount * 0.8;
      const web = std.mix(
        std.smoothstep(thin, thin + 0.3, first.x),
        std.smoothstep(thin, thin + 0.3, next.x),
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
        evening.uniform.$.sunlight * std.saturate(0.26 + raised * 0.8) * (0.3 + 0.7 * relief.x) +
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

import { randf } from '@typegpu/noise';
import { passes, skies, tone } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import { heightOf, meet, RADIUS, upAt, Veil, type Atmosphere } from './air.ts';
import type { Noise } from './land.ts';

/** What a view of the planet reads: the eye, the sun and how the picture is exposed. */
export const Eye = d.struct({
  /** Kilometres from the bench by the sea, y up. */
  position: d.vec3f,
  /** Kilometres a pixel spans at one kilometre. */
  pixel: d.f32,
  /** The view's axes, `right` and `up` scaled to the picture's edges. */
  right: d.vec3f,
  exposure: d.f32,
  up: d.vec3f,
  /** Brightness of the stars, and of the sun's own disc. */
  stars: d.f32,
  forward: d.vec3f,
  glare: d.f32,
  sun: d.vec3f,
  /** Night air's own glow, which draws the spinner's track. */
  airglow: d.f32,
  /** How cloudy it is, how bright the cities are, and the seconds that move the sea. */
  clouds: d.f32,
  weather: d.f32,
  cities: d.f32,
  time: d.f32,
  /** The page's grey, which gives way to space, and how much colour shows in it. */
  page: d.f32,
  tint: d.f32,
  /** How far the eye has opened to the night on the ground, from 0 to 1. */
  night: d.f32,
});

/** Kilometres of cloud base. */
const CLOUD = 6;
/** Kilometres a tile of noise spans for land, clouds and fine relief. */
const LAND = 900;
const WEATHER = 620;
const SYSTEMS = 2100;
/** Steps through the air for a pixel, and for a reflection. */
const STEPS = 30;
const MIRROR_STEPS = 8;
/** Kilometres of the brightest airglow above the sea and its depth. */
const GLOW_HEIGHT = 30;
const GLOW_DEPTH = 17;
const AIRGLOW = d.vec3f(0.78, 0.95, 0.9);
/** The scene light a tone curve shows as a page's white. */
const WHITE = 5;
/** Light of the night sky on clouds, for an eye in space. */
const NIGHT = d.vec3f(0.55, 0.75, 1.1);
const CITY = d.vec3f(1, 0.56, 0.2);
/** Cosines of the sun's edge, as large as a sun at a small planet's sunrise should be. */
const SUN_EDGE = Math.cos(0.0165);
const SUN_RIM = Math.cos(0.0155);

/** The eye's ray through a picture point, x and y from -1 to 1 with y up. */
export const rayOf = (eye: d.Infer<typeof Eye>, at: d.v2f) => {
  'use gpu';
  return std.normalize(eye.forward + eye.right * at.x + eye.up * at.y);
};

/** A map of the planet around the bench: kilometres over the ground, east as x and south as z. */
const mapOf = (up: d.v3f) => {
  'use gpu';
  const flat = std.length(up.xz);
  const angle = std.atan2(flat, up.y);
  return up.xz * ((angle * RADIUS) / std.max(flat, 1e-7));
};

/** Lamps of towns, in cells that stay a few pixels wide however near the eye comes. */
const lamps = (map: d.v2f, wide: number, seed: number) => {
  'use gpu';
  const cell = map / wide;
  const id = std.floor(cell);
  randf.seed3(d.vec3f(id, seed));
  const spot = d.vec2f(randf.sample(), randf.sample()) * 0.76 + 0.12;
  const bright = std.pow(randf.sample(), 5);
  const apart = std.length(std.fract(cell) - spot);
  return std.smoothstep(0.22, 0.02, apart) * (0.06 + bright * 1.6);
};

/** Draws the planet, its air, its sea and its cities, and the sky behind them, for one eye. */
export function createPlanet(options: {
  eye: TgpuUniform<typeof Eye>;
  air: Atmosphere;
  noise: Noise;
  /** Whether something drawn over the planet hides it along a ray from the eye. */
  hidden: (origin: d.v3f, dir: d.v3f) => boolean;
}) {
  const { eye, air, noise, hidden } = options;
  const starAt = skies.stars({ cells: 90, chance: 0.2, size: 0.75 });

  /** How far above the sea the land stands at a map point: below 0 is water. */
  const shore = (map: d.v2f, wide: number) => {
    'use gpu';
    const level = std.log2(std.max(wide / LAND, 1e-9) * 1024);
    const far = noise.level(map / LAND + d.vec2f(0.31, 0.57), level).x + 0.02;
    const near = noise.level(map / 41, std.log2(std.max(wide / 41, 1e-9) * 1024)).y * 0.12;
    // Open sea around the islet with the bench, which is a speck of land
    const sea = std.exp(-std.dot(map, map) / (75 * 75)) * 0.55;
    const islet = std.smoothstep(0.034, 0.03, std.length(map - d.vec2f(0, 0.025)));
    return far + near - sea + islet;
  };

  const cities = (map: d.v2f, wide: number) => {
    'use gpu';
    const level = std.log2(std.max(wide / 260, 1e-9) * 1024);
    const web = noise.level(map / 260, level);
    const fine = noise.level(map / 47, std.log2(std.max(wide / 47, 1e-9) * 1024));
    const lands = noise.level(map / SYSTEMS, std.log2(std.max(wide / SYSTEMS, 1e-9) * 1024)).z;
    const towns = std.smoothstep(
      0.05,
      0.6,
      web.y * 0.8 + fine.x * 0.75 + (lands * 1.2 - 0.3) * std.smoothstep(0.2, 1.6, wide),
    );
    const roads = std.smoothstep(0.5, 0.62, web.z + fine.z * 0.12) * 0.7;
    const octave = std.max(std.log2(wide * 3.2), -7);
    const whole = std.floor(octave);
    const size = std.exp2(whole);
    const lit = std.mix(lamps(map, size, whole), lamps(map, size * 2, whole + 1), octave - whole);
    // Towns glow as a whole around their lamps
    return (towns * towns * 2.2 + roads) * lit + std.pow(towns, 4) * 0.05;
  };

  /** Clouds over a map point, 0 to 1. */
  const cover = (map: d.v2f, wide: number) => {
    'use gpu';
    const base = noise.level(
      map / WEATHER + d.vec2f(0.62, 0.17),
      std.log2(std.max(wide / WEATHER, 1e-9) * 1024),
    );
    const bend = map + base.xy * 16;
    const mid = noise.level(bend / 170, std.log2(std.max(wide / 170, 1e-9) * 1024));
    const fine = noise.level(bend / 23, std.log2(std.max(wide / 23, 1e-9) * 1024));
    // Weather gathers around the islet, which the eye falls through
    const gathers =
      0.03 * std.exp(-std.dot(map - d.vec2f(0, 30), map - d.vec2f(0, 30)) / (60 * 60));
    // From afar the large systems show
    const afar = std.smoothstep(0.2, 1.6, wide);
    const systems =
      noise.level(bend / SYSTEMS, std.log2(std.max(wide / SYSTEMS, 1e-9) * 1024)).y * 1.5 * afar;
    const thick =
      systems + base.y * 0.55 + mid.x * (1.05 - 0.55 * afar) + fine.z * 0.34 - 0.1 + gathers;
    const wisps = noise.level(bend / 6.1, std.log2(std.max(wide / 6.1, 1e-9) * 1024)).z * 0.2;
    return std.smoothstep(0.08, 0.6, thick + wisps + (eye.$.clouds - 0.5) * 0.8) * eye.$.weather;
  };

  /** The cloud layer where a ray crosses it, lit from above or from under by a low sun. */
  const veilAt = (origin: d.v3f, dir: d.v3f, sun: d.v3f, lead: number, sea: d.v2f) => {
    'use gpu';
    const shell = meet(origin, dir, CLOUD);
    const high = heightOf(origin) > CLOUD;
    let at = shell.y;
    if (high) {
      at = shell.x;
    }
    if (shell.x > shell.y || at < 0 || (sea.x < sea.y && sea.x > 0 && at > sea.x)) {
      return Veil({ at: 1e9, light: d.vec3f(), opacity: 0 });
    }
    const p = origin + dir * at;
    const up = upAt(p);
    const map = mapOf(up);
    const slant = std.max(std.abs(std.dot(up, dir)), 0.02);
    const wide = (eye.$.pixel * (at + lead)) / std.sqrt(slant);
    const thick = cover(map, wide);
    if (thick <= 0) {
      return Veil({ at: 1e9, light: d.vec3f(), opacity: 0 });
    }
    const mu = std.dot(up, sun);
    // The layer's own shade: what stands towards the sun
    const toward = std.normalize(d.vec3f(sun.x, 0, sun.z)).xz;
    const before = cover(map + toward * 3, wide + 1);
    const beyond = cover(map + toward * 13, wide + 4);
    const facing = std.saturate(0.62 + (thick - before) * 1.9 - beyond * 0.32);
    const ahead = std.saturate(std.dot(dir, sun));
    const silver = 0.1 + 0.5 * std.pow(ahead, 6) * (1 - thick * 0.6);
    const light =
      air.sunlight(CLOUD, mu) *
        ((0.2 + silver) * facing * (0.35 + std.sqrt(std.saturate(mu + 0.1)))) *
        0.55 +
      air.ambient(CLOUD, mu) * 1.3 +
      NIGHT * (0.004 * eye.$.cities * (0.4 + facing));
    // Seen edge-on, a thin layer closes up; near the eye it lets the view through
    const opacity = thick * std.saturate(0.94 - 0.2 * slant) * std.smoothstep(0, 3, at + lead);
    return Veil({ at, light, opacity });
  };

  /** The night sky over the sea, once the eye has opened to it. */
  const dark = (rise: number) => {
    'use gpu';
    return (
      std.mix(
        d.vec3f(0.035, 0.07, 0.13),
        d.vec3f(0.006, 0.013, 0.04),
        std.sqrt(std.saturate(rise)),
      ) *
      (eye.$.night / eye.$.exposure)
    );
  };

  /** Light leaving the sea or the land where a ray ends. */
  const ground = (origin: d.v3f, dir: d.v3f, at: number, sun: d.v3f, away: number) => {
    'use gpu';
    const p = origin + dir * at;
    const up = upAt(p);
    const map = mapOf(up);
    const slant = std.max(-std.dot(up, dir), 0.004);
    const wide = (eye.$.pixel * away) / std.sqrt(slant);
    const mu = std.dot(up, sun);
    const direct = air.sunlight(0, mu);
    const around = air.ambient(0, mu);
    const land = std.smoothstep(-0.004, 0.004, shore(map, wide));
    if (land >= 1) {
      return soil(up, map, wide, sun);
    }

    // The sea: a mirror broken by waves, which the pixel blurs with distance
    const near = noise.level(
      map / 0.09 + eye.$.time * d.vec2f(0.004, 0.011),
      std.log2(std.max(wide / 0.09, 1e-9) * 1024),
    );
    const swell = noise.level(
      map / 0.9 - eye.$.time * d.vec2f(0.0016, -0.002),
      std.log2(std.max(wide / 0.9, 1e-9) * 1024),
    );
    const tilt = (near.xy * 0.1 + swell.xy * 0.03) * std.saturate(slant * 9 + 0.12);
    const wave = std.normalize(up + d.vec3f(tilt.x, 0, tilt.y));
    const mirror = std.reflect(dir, wave);
    const lifted = std.normalize(mirror + up * std.max(0.01 - std.dot(mirror, up), 0));
    const fresnel = 0.02 + 0.98 * std.pow(1 - std.saturate(-std.dot(wave, dir)), 5);
    const start = p + up * 0.002;
    const sky = air.along(
      start,
      lifted,
      0,
      air.span(start, lifted).y,
      sun,
      Veil({ at: 1e9, light: d.vec3f(), opacity: 0 }),
      MIRROR_STEPS,
    );
    const half = std.normalize(sun - dir);
    const facet = std.max(std.dot(half, up), 1e-3);
    const rough = 0.016;
    const spread = (1 - facet * facet) / (facet * facet * rough);
    const glint =
      std.exp(-spread) / (Math.PI * rough * std.pow(facet, 4) * 4 * std.max(slant, 0.06));
    const broken = std.mix(
      std.saturate(1 + near.x * 2.4 + swell.x * 2),
      1,
      std.saturate(wide * 12),
    );
    const water =
      (sky.light + dark(std.dot(lifted, up))) * fresnel +
      direct * glint * std.min(fresnel, 0.6) * broken * 0.35 +
      around * d.vec3f(0.01, 0.03, 0.045);
    if (land <= 0) {
      return water;
    }
    return std.mix(water, soil(up, map, wide, sun), land);
  };

  /** The land: soil and forest, shaped by the slope of the noise, and its cities. */
  const soil = (up: d.v3f, map: d.v2f, wide: number, sun: d.v3f) => {
    'use gpu';
    const mu = std.dot(up, sun);
    const relief = noise.level(map / 160, std.log2(std.max(wide / 160, 1e-9) * 1024));
    const beside = noise.level(
      map / 160 + d.vec2f(0.004, 0),
      std.log2(std.max(wide / 160, 1e-9) * 1024),
    );
    const behind = noise.level(
      map / 160 + d.vec2f(0, 0.004),
      std.log2(std.max(wide / 160, 1e-9) * 1024),
    );
    const normal = std.normalize(up - d.vec3f(beside.z - relief.z, 0, behind.z - relief.z) * 1.4);
    const albedo = std.mix(
      d.vec3f(0.035, 0.05, 0.022),
      d.vec3f(0.17, 0.12, 0.07),
      std.saturate(relief.y + 0.4),
    );
    const light =
      air.sunlight(0, mu) * (std.saturate(std.dot(normal, sun)) / Math.PI) +
      air.ambient(0, mu) * 0.9;
    const night = std.smoothstep(0.05, -0.1, mu);
    return albedo * light + CITY * (cities(map, wide) * night * eye.$.cities);
  };

  const drawing = passes.drawing({
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      const dir = rayOf(eye.$, d.vec2f(uv.x, 1 - uv.y) * 2 - 1);
      const star = starAt(dir);
      if (hidden(eye.$.position, dir)) {
        return d.vec4f(0, 0, 0, 1);
      }
      const sun = eye.$.sun;
      // From far away, start near the planet, where single precision still tells metres apart
      const middle = -(std.dot(eye.$.position, dir) + RADIUS * dir.y);
      const lead = std.max(middle - RADIUS * 2, 0);
      const origin = eye.$.position + dir * lead;
      const ends = air.span(origin, dir);
      const sea = meet(origin, dir, 0);
      const solid = sea.x < sea.y && sea.x > 0;

      let color = d.vec3f();
      if (!solid) {
        const tint = std.mix(d.vec3f(1, 0.75, 0.52), d.vec3f(0.6, 0.76, 1), star.seed.y);
        color = tint * (std.pow(star.seed.x, 7) * star.disc * eye.$.stars);
        const disc = std.smoothstep(SUN_EDGE, SUN_RIM, std.dot(dir, sun));
        color += d.vec3f(1, 0.93, 0.84) * (disc * eye.$.glare);
      }
      if (ends.x < ends.y) {
        let to = ends.y;
        if (solid) {
          to = sea.x;
          color = ground(origin, dir, sea.x, sun, sea.x + lead);
        }
        const veil = veilAt(origin, dir, sun, lead, sea);
        const sight = air.along(origin, dir, ends.x, to, sun, veil, STEPS);
        color = color * sight.through + sight.light;

        // Air that glows by itself, thickest where the ray grazes its shell
        const low = heightOf(origin + dir * std.clamp(middle - lead, ends.x, to));
        const off = (low - GLOW_HEIGHT) / GLOW_DEPTH;
        const shell = std.exp(off * off * -1);
        if (!solid) {
          color += AIRGLOW * (shell * eye.$.airglow) + dark(std.dot(upAt(origin), dir));
        }
      }
      const lit = color * eye.$.exposure;
      // A page prints the limb flat, as the white stroke of a spinner
      const stroke = std.smoothstep(0.12, 1.3, tone.luminance(lit)) * WHITE;
      return d.vec4f(std.mix(d.vec3f(stroke), lit, eye.$.tint) + eye.$.page, 1);
    },
    label: 'planet',
  });

  return { drawing };
}

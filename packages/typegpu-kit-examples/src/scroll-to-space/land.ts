import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import type { Air } from './air.ts';
import { GROUND } from './medium.ts';
import type { Weather } from './weather.ts';

/** Metres from the street to the bay, and to the edge of town. */
const SHORE = 6400;
const TOWN = 4200;
/** Metres within which the coast is the one drawn for the town, before the continents' own. */
const LOCAL = 90_000;
const FIELD = 260;

/** What the ground looks like where the sun and the sky shine on it. */
const Cover = d.struct({ color: d.vec3f, wet: d.f32 });

/** Ground from the pavement to the continents: fields, woods, seas and sand from tiling noise. */
export function createLand(air: Air, weather: Weather) {
  /** Colour `metres` from the street, for a pixel that covers `footprint` metres. */
  const surfaceAt = (metres: d.v2f, footprint: number) => {
    'use gpu';
    const away = std.length(metres);
    const broad = weather.at(metres + d.vec2f(9.1e5, 3.4e5), d.f32(5.2e6), footprint);
    const middle = weather.at(metres, d.f32(4.1e5), footprint);
    const near = weather.at(metres, d.f32(23_000), footprint);
    const close = weather.at(metres, d.f32(2100), footprint);

    const local = std.smoothstep(LOCAL, LOCAL * 0.3, away);
    const bay = (metres.y + SHORE + (near.x - 0.5) * 5200 + (middle.x - 0.5) * 26_000) / 900;
    // The bay opens on an ocean before the page
    const ocean = 0.4 * std.saturate(metres.y / -2e4) * std.exp(-std.dot(metres, metres) / 4.9e11);
    const coast = (broad.x - 0.47 + (middle.x - 0.5) * 0.22 + (near.x - 0.5) * 0.02 - ocean) * 60;
    const dry = std.saturate(std.mix(coast, bay, local) + 0.5);

    // A patchwork of fields, which melts into its mean where a field is under a pixel
    const turned = d.vec2f(metres.x * 0.92 + metres.y * 0.39, metres.y * 0.92 - metres.x * 0.39);
    const field = std.floor(turned / d.vec2f(FIELD, FIELD * 0.62));
    randf.seed2(field);
    const kind = d.vec3f(randf.sample(), randf.sample(), randf.sample());
    const told = std.smoothstep(FIELD * 0.7, FIELD * 0.1, footprint);
    const crop = std.mix(d.vec3f(0.5), kind, told);
    let color = std.mix(d.vec3f(0.12, 0.19, 0.045), d.vec3f(0.36, 0.33, 0.1), crop.x * crop.x);
    color *= std.mix(0.6, 1, local) * (0.75 + crop.y * 0.5);
    const woods = std.smoothstep(0.5, 0.6, near.x * 0.6 + close.x * 0.25 + 0.09);
    color = std.mix(color, d.vec3f(0.03, 0.075, 0.025) * (0.7 + close.w * 0.6), woods);
    // Sand and rock over the dry half of a continent
    const arid = std.smoothstep(0.52, 0.66, broad.w * 0.5 + middle.z * 0.3 + 0.14);
    color = std.mix(color, d.vec3f(0.23, 0.17, 0.07) * (0.55 + middle.x * 0.6), arid * (1 - local));

    const town = std.smoothstep(TOWN * 1.15, TOWN * 0.7, away + (close.x - 0.5) * 1900);
    const roofs = std.mix(d.vec3f(0.24, 0.14, 0.1), d.vec3f(0.33, 0.27, 0.23), close.y);
    color = std.mix(color, roofs, town);

    const beach = std.smoothstep(0.999, 0.6, dry) * local;
    color = std.mix(color, d.vec3f(0.55, 0.47, 0.33), beach);
    const shallows = std.smoothstep(0, 0.5, dry);
    const sea = std.mix(d.vec3f(0.006, 0.022, 0.05), d.vec3f(0.02, 0.13, 0.15), shallows);
    const wet = 1 - std.smoothstep(0.45, 0.55, dry);
    return Cover({ color: std.mix(color, sea, wet), wet });
  };

  return {
    /** The lit ground that a ray meets after `t` kilometres, before the air between. */
    seen: (direction: d.v3f, t: number, pixel: number) => {
      'use gpu';
      // The point's angle round the planet, so that the map wraps the ball
      const flat = std.max(std.length(direction.xz), 1e-6);
      const angle = std.asin(std.saturate((t * flat) / GROUND));
      const metres = (direction.xz / flat) * (angle * GROUND * 1000);
      const normal = std.normalize(
        d.vec3f((direction.xz / flat) * std.sin(angle), std.cos(angle)).xzy,
      );
      const slant = std.max(-std.dot(direction, normal), 0.03);
      const footprint = (t * 1000 * pixel) / std.sqrt(slant);
      const surface = surfaceAt(metres, footprint);
      const light = air.lightAt(d.f32(0));
      const sunny = std.saturate(std.dot(normal, air.sun()));
      let color = surface.color * (light.sun * (sunny / Math.PI) + light.up);
      const mirrored = std.reflect(direction, normal);
      const fresnel = 0.02 + 0.98 * std.pow(1 - slant, 5) * 0.55;
      const glint = std.pow(std.saturate(std.dot(mirrored, air.sun())), 180) * 2.2;
      color +=
        surface.wet *
        (light.side * fresnel +
          light.sun * glint * std.smoothstep(0.03, 0.07, slant) * std.sqrt(fresnel));
      // Streets and windows by night
      const night = std.smoothstep(0.02, 0.0015, light.up.y + light.sun.y * sunny * 0.3);
      const lamps = weather.at(metres, d.f32(61_000), footprint);
      const crowd =
        std.smoothstep(0.66, 0.9, lamps.x) + std.smoothstep(TOWN, 0, std.length(metres));
      color += d.vec3f(1, 0.55, 0.2) * (night * (1 - surface.wet) * crowd * 0.0025);
      return color;
    },
  };
}

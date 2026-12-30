// Where the sun stands over a place at an hour, to about a fifth of a degree: the equation of time and the
// declination from the Astronomical Almanac's low-precision series. Runs on the CPU and the GPU

import { d, std } from 'typegpu';
import { DEGREE } from './palette.ts';

/** The sun for a day: its declination in degrees, and how many hours a sundial runs ahead. */
export interface Season {
  readonly declination: number;
  readonly ahead: number;
}

/** The season at noon UTC on a day of 2026, from 1. */
export function seasonOf(day: number): Season {
  // Days since noon UTC on 1 January 2000
  const n = 9497 + (day - 1);
  const mean = (280.46 + 0.9856474 * n) % 360;
  const anomaly = ((357.528 + 0.9856003 * n) % 360) * DEGREE;
  const longitude = (mean + 1.915 * Math.sin(anomaly) + 0.02 * Math.sin(2 * anomaly)) * DEGREE;
  const tilt = 23.439 * DEGREE;
  const right = Math.atan2(Math.cos(tilt) * Math.sin(longitude), Math.cos(longitude)) / DEGREE;
  const apart = ((((mean - right) % 360) + 540) % 360) - 180;
  return {
    declination: Math.asin(Math.sin(tilt) * Math.sin(longitude)) / DEGREE,
    ahead: apart / 15,
  };
}

/**
 * The sun's height above the horizon and its bearing clockwise from north, in degrees, over a
 * latitude and longitude at an hour UTC. The height includes refraction near the horizon.
 */
export const sunOver = (place: d.v2f, hour: number, season: d.v2f) => {
  'use gpu';
  const turned = (15 * (hour + season.y - 12) + place.y) * DEGREE;
  const north = place.x * DEGREE;
  const tilt = season.x * DEGREE;
  const east = -std.cos(tilt) * std.sin(turned);
  const up = std.sin(north) * std.sin(tilt) + std.cos(north) * std.cos(tilt) * std.cos(turned);
  const ahead = std.cos(north) * std.sin(tilt) - std.sin(north) * std.cos(tilt) * std.cos(turned);
  const height = std.asin(std.clamp(up, -1, 1)) / DEGREE;
  // Saemundsson's refraction, in degrees, faded out below the horizon
  const seen = std.max(height, -1);
  const lift = 0.017 / std.tan((seen + 10.3 / (seen + 5.11)) * DEGREE);
  const refracted = height + lift * std.smoothstep(-3, -1, height);
  return d.vec2f(refracted, std.atan2(east, ahead) / DEGREE);
};

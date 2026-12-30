import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import type { AirTables } from './air.ts';
import { CLOSER, flatOf, HORIZON, LOW, ramp, riseOf, turnOf } from './layout.ts';
import { develop, GREEN, type Mix } from './mix.ts';
import type { Sheet } from './sheet.ts';
import { SPLIT } from './story.ts';

/** The square: the sky, its sun as the handle, the sea, and the loupe over the last rim. */
export function createField(tables: AirTables, mix: Mix, sheet: TgpuUniform<typeof Sheet>) {
  const mixed = mix.mixed;

  /** The sun's disc, a sheet for each colour, the green one bent up the most. `d` is in radii. */
  const discAt = (at: d.v2f, soft: number) => {
    'use gpu';
    // Refraction lifts the lower edge more than the upper, which flattens a low sun
    const low = ramp(0.22, 0, sheet.$.rise);
    const flat = flatOf(sheet.$.rise) + low * ramp(0.2, 1, at.y) * 0.22;
    const near = std.length(d.vec2f(at.x, at.y * flat));
    const parted = SPLIT * sheet.$.loupe;
    const bent = std.length(d.vec2f(at.x, (at.y - parted) * flat));
    const red = ramp(1 + soft, 1 - soft, bent);
    const green = ramp(1 + soft, 1 - soft, near);
    return d.vec3f(red, green, bent);
  };

  /** The sky over the horizon with the sun in it, developed. */
  const above = tgpu.fn(
    [d.vec2f, d.f32],
    d.vec3f,
  )((at, closer) => {
    'use gpu';
    const field = d.vec2f(sheet.$.panel.z, sheet.$.field);
    const away = turnOf(at.x) - turnOf(sheet.$.sun.x);
    let light = tables.sky(away, riseOf(std.min(at.y, HORIZON - 1e-4)));

    // Glare in the eye, from the light the disc still sends
    const offset = ((at - sheet.$.sun) * field) / sheet.$.disc;
    const far = std.length(offset);
    const up = std.saturate(sheet.$.rim * 0.5);
    const hot = tables.sunSeen();
    light += (hot * up * 0.7) / (1 + far * far * 0.55) / std.max(mixed.$.exposure * 0.32, 1);

    let color = develop(light, mixed.$.exposure);
    const night = ramp(-0.07, -0.16, sheet.$.rise) * ramp(HORIZON, 0.3, at.y);
    const high = ramp(9, 30, sheet.$.height) * ramp(0.7, 0.1, at.y);
    const dark = std.max(night, high);
    if (dark > 0.001) {
      const place = at * field * 0.15;
      randf.seed2(std.floor(place));
      const star = d.vec2f(randf.sample(), randf.sample()) * 0.6 + 0.2;
      const size = randf.sample();
      const near = std.length(std.fract(place) - star) / 0.15;
      const seen = ramp(0.3 + size * 0.7, 0, near) * std.step(0.91, size);
      color += seen * dark * (size - 0.86) * 7;
    }

    const soft = 0.9 / (sheet.$.disc * sheet.$.unit * closer);
    const disc = discAt(offset, soft);
    // Red and green part at the rim; the blue was scattered away long before
    const split = d.vec3f(disc.x, std.max(disc.x, disc.y), disc.x);
    // The limb is dimmer and redder than the middle
    const limb =
      1 - ramp(0.2, 1.05, far) * d.vec3f(0, 0.3, 0.75) * std.saturate(1 - sheet.$.rise * 4);
    const body = std.mix(color, mixed.$.sun * limb, split);
    const sliver = std.saturate(disc.y - disc.x);
    // Yellow stands between the red's edge and the green
    const yellow = std.mix(mixed.$.sun, GREEN, 0.4);
    // Hottest where it meets the sea, as light is and a flat ink is not
    const sea = ((HORIZON - sheet.$.sun.y) * field.y) / sheet.$.disc;
    const heat = std.length(d.vec2f(offset.x * 2.6, (offset.y - sea) * 5));
    const core = std.mix(GREEN, d.vec3f(0.45, 1, 0.5), std.exp(heat * heat * -1.6) * 0.5);
    const parting = std.mix(yellow, core, ramp(1.01, 1.07, disc.z));
    return std.mix(body, parting, sliver);
  });

  const sea = (at: d.v2f, closer: number) => {
    'use gpu';
    const field = d.vec2f(sheet.$.panel.z, sheet.$.field);
    const deep = (at.y - HORIZON) / (1 - HORIZON);
    const away = turnOf(at.x) - turnOf(sheet.$.sun.x);
    const near = deep * 0.92 + 0.045;
    // Long calm bands in the loupe, where the waves would be a hatching
    const calm = ramp(1, 6, closer);
    const place = (d.vec2f((at.x - 0.5) * 9, 4.4) / near) * d.vec2f(1, std.mix(1, 0.2, calm));
    const t = sheet.$.time;
    const swell = perlin2d.sample(d.vec2f(place.x * 0.55 + t * 0.1, place.y * 1.5 - t * 0.35));
    const chop = perlin2d.sample(d.vec2f(place.x * 1.7 - t * 0.22, place.y * 4.1 + t * 0.55));
    const slope = (swell + chop * 0.75) * std.mix(d.f32(0.7), 1, ramp(0, 0.14, deep));
    const back = std.max(0.012 + deep * 0.16 + slope * (0.07 + 0.12 * deep), 0.004);
    const mirror = std.mix(d.f32(0.8), 0.3, std.sqrt(std.saturate(deep)));
    let light = tables.sky(away + slope * 0.12, back) * mirror;
    light += tables.sky(d.f32(1.2), d.f32(1.1)) * d.vec3f(0.012, 0.035, 0.05);

    // The sun's path: facets that happen to face it, more scattered nearer the eye
    const spread =
      8 * std.saturate(sheet.$.rim * 1.4 + 0.25) + deep * field.x * (0.1 + sheet.$.rise * 0.22);
    const off = ((at.x - sheet.$.sun.x) * field.x) / std.max(spread, 0.01);
    const facing = std.exp(off * off * -0.8);
    const lit = ramp(0.4, 0.62, facing * 0.62 + slope * 0.85);
    const up = std.saturate(sheet.$.rim * 0.7);
    const fade = std.mix(1, 0.75, deep);
    let color = develop(light, mixed.$.exposure);
    // A low sun's path is redder than its middle
    const path =
      mixed.$.sun * std.mix(d.vec3f(1), d.vec3f(1, 0.72, 0.42), ramp(0.3, 0.02, sheet.$.rise));
    color = std.mix(color, path, lit * up * fade);
    color = std.mix(
      color,
      GREEN,
      lit * sheet.$.green * 0.8 * ramp(0.55, 0.9, facing) * ramp(0.9, 0, deep),
    );

    // From high up the sea is a floor under haze
    const aloft = ramp(0.4, 5, sheet.$.height);
    const floor = develop(tables.sky(away, riseOf(at.y)), mixed.$.exposure);
    return std.mix(color, floor, aloft);
  };

  const seen = tgpu.fn(
    [d.vec2f, d.f32],
    d.vec3f,
  )((at, closer) => {
    'use gpu';
    const edge = 1 / (sheet.$.field * sheet.$.unit * closer);
    if (at.y < HORIZON - edge) {
      return above(at, closer);
    }
    if (at.y > HORIZON + edge) {
      return sea(at, closer);
    }
    const t = (at.y - HORIZON + edge) / (2 * edge);
    return std.mix(above(at, closer), sea(at, closer), t);
  });

  /** The field's colour at `p`, in units from its corner, under its handles. */
  const fieldAt = (p: d.v2f) => {
    'use gpu';
    const field = d.vec2f(sheet.$.panel.z, sheet.$.field);
    const at = p / field;
    let color = seen(at, d.f32(1));

    // The handle's ring, as every picker draws it
    const sun = sheet.$.sun * field;
    const ring = std.length(p - sun) - sheet.$.disc - 4.5;
    const px = 0.6 / sheet.$.unit;
    const calm = (1 - sheet.$.loupe) * std.mix(0.4, 1, std.saturate(sheet.$.rim + 1));
    color *= 1 - ramp(5, 0, std.abs(ring)) * 0.16 * calm;
    color = std.mix(color, d.vec3f(1), ramp(1.25 + px, 1.25 - px, std.abs(ring)) * calm);

    // The dropper's own small ring
    const drop = std.length(p - sheet.$.dropper * field);
    const small = std.abs(drop - 5.5);
    const free =
      ramp(18, 30, std.length((sheet.$.dropper - sheet.$.sun) * field)) * (1 - sheet.$.loupe);
    color = std.mix(color, d.vec3f(0), ramp(2.2, 0.8, small) * 0.22 * free);
    color = std.mix(color, d.vec3f(1), ramp(0.75 + px, 0.75 - px, small) * free);

    if (sheet.$.loupe > 0.01) {
      const shown = ramp(0.05, 0.5, sheet.$.loupe);
      const glass = sheet.$.glass;
      const from = p - glass.xy;
      const edge = std.length(from) - glass.z;
      color *= 1 - ramp(16, 0, edge) * 0.35 * sheet.$.loupe;
      if (edge < 1) {
        const horizon = d.vec2f(sun.x, field.y * HORIZON);
        let closeUp = seen(
          (horizon + (from - d.vec2f(0, glass.w * LOW)) / CLOSER) / field,
          d.f32(CLOSER),
        );
        // Glass is darker towards its rim
        closeUp *= 1 - ramp(0.45, 1.05, std.length(from) / glass.w) * d.vec3f(0.3, 0.42, 0.3);
        color = std.mix(color, closeUp, ramp(px, -px, edge) * shown);
      }
      const rim = std.abs(edge + 1.5);
      // The rim runs out with the green, from the top round
      const round = std.atan2(from.x, from.y) / (2 * Math.PI) + 0.5;
      const lit = std.mix(0.3, 1, std.step(1 - sheet.$.left, round));
      color = std.mix(color, d.vec3f(1), ramp(2 + px, 2 - px, rim) * shown * lit);
    }
    return color;
  };

  return { fieldAt, seen };
}

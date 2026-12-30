// What every drawing of the city shares: the moment's numbers, the air, and the ground, where the
// editor's page is the land

import { cameras } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import { AVENUE, LINE } from './city.ts';
import type { Palette } from './palette.ts';

/**
 * The world is the minimap: x counts columns and z lines of `LINE`, both from its top left, and y
 * is up. The page lies at y = 0.
 */
export const World = d.struct({
  /** Seconds. */
  time: d.f32,
  /** How far the city has risen, 0 flat to 1, and how far the view has gone from page to city. */
  rise: d.f32,
  city: d.f32,
  /** 1 while the city is seen whole, when it stands taller and in plainer light. */
  whole: d.f32,
  /** How far the lights of the city and the sun are down, each 0 to 1, for a word to be read. */
  hush: d.vec2f,
  /** Lines of source. */
  lines: d.f32,
  /** Where the city was grabbed, so it rises from there outwards: x and z. */
  grab: d.vec2f,
  /** Where the pointer hovers over the map, x and z, and how strongly the roofs swell to it. */
  swell: d.vec3f,
  /** Where something heavy landed, x and z, and the seconds since. */
  quake: d.vec3f,
  /** The sun on the picture: its middle in pixels, and its radius. */
  sun: d.vec3f,
  /** The picture's size in pixels. */
  size: d.vec2f,
  /** Half the width of a drawn outline, in pixels of the picture. */
  pen: d.f32,
  /** Page pixels to a column of the map, and the map's top left on the page. */
  scale: d.f32,
  origin: d.vec2f,
  /** The window's left, top, right and bottom, in world units. */
  page: d.vec4f,
});

/** Towards the sun, as shadows and lit walls see it. */
export const LIGHT = std.normalize(d.vec3f(0.62, 0.62, -0.5));
/** How far a shadow falls for each unit of height, along x and z. */
export const SHADE = d.vec2f(-LIGHT.x / LIGHT.y, -LIGHT.z / LIGHT.y);
/** Depth of haze in world units: a thing this far keeps 1/e of its colour. */
const HAZE = 105;

export function createAir(world: TgpuUniform<typeof World>, palette: TgpuUniform<typeof Palette>) {
  /** Colour of the air along a ray, and how much ink it takes, in `w`. */
  const skyAt = (direction: d.v3f, pixel: d.v2f) => {
    'use gpu';
    const p = palette.$;
    const w = world.$;
    const up = direction.y;
    // How near the sun, sideways, as the glow spreads along the horizon
    const near = std.exp(-std.abs(direction.x) * 2.2) * std.saturate(-direction.z * 2);
    const low = std.exp(-std.abs(up) * 7);
    let color = std.mix(p.zenith, p.horizon, low * (0.35 + 0.65 * near));
    color = std.mix(color, p.glow, std.exp(-std.abs(up) * 14) * near * 0.8);
    // Bands of cloud, long and flat, thinner towards the horizon
    const bank = std.sin(up * 46 + std.sin(direction.x * 5 + w.time * 0.03) * 1.6);
    const cloud = std.smoothstep(0.35, 0.95, bank) * std.smoothstep(0.55, 0.05, up);
    let tone = low * (0.16 + 0.3 * near) + cloud * (0.08 + 0.2 * near);

    if (up < 0) {
      // The sea, with the sun's path on it
      const depth = std.saturate(-up * 3);
      const ripple = 0.5 + 0.5 * std.sin((up * 900) / (1 + 40 * -up) + w.time * 2.2);
      const path = std.exp(-std.abs(direction.x / (0.05 - up * 0.5)) * 1.4) * near;
      color = std.mix(color, p.deep, std.sqrt(depth));
      color = std.mix(color, p.glow, path * ripple * (1 - depth));
      tone = (0.05 + 0.75 * path * ripple) * (1 - depth) + 0.1 * low * ripple;
    }
    const sun = std.length(pixel - w.sun.xy) - w.sun.z;
    const halo = std.exp(-std.max(sun, 0) / (w.sun.z * 0.9)) * 0.4;
    return d.vec4f(std.mix(color, p.glow, halo), tone * w.city + halo * 0.5 * w.city);
  };

  /** Lays the haze between the eye and a surface over its colour and ink. */
  const hazed = (shade: d.v4f, position: d.v3f) => {
    'use gpu';
    const away = position - cameras.current.$.position;
    const distance = std.length(away);
    const ahead = std.saturate(-away.z / distance);
    const haze =
      (1 - std.exp(-distance / HAZE)) *
      world.$.city *
      (0.4 + 0.5 * ahead) *
      (1 - 0.75 * world.$.whole);
    const air = std.mix(palette.$.horizon, palette.$.glow, 0.25 * ahead);
    return std.mix(shade, d.vec4f(air, 0.3), haze);
  };

  /** Ink on the ground between the buildings: the avenue's lines, and the sun lying along it. */
  const groundAt = (position: d.v3f, shadow: number) => {
    'use gpu';
    const w = world.$;
    const p = palette.$;
    const across = position.x - AVENUE.x;
    const dash = std.step(std.fract(position.z / 3.6), 0.5);
    const width = std.fwidth(across);
    const middle = std.smoothstep(0.09 + width, 0.09, std.abs(across)) * dash;
    const kerb = std.smoothstep(0.07 + width, 0.07, std.abs(std.abs(across) - AVENUE.half + 0.35));
    const inside =
      std.step(std.abs(across), AVENUE.half) *
      std.step(0, position.z) *
      std.step(position.z, w.lines * LINE);
    const away = std.saturate((cameras.current.$.position.z - position.z) / 60);
    const wet = std.exp(-std.abs(across + 0.4) * 0.8) * away * (1 - shadow * 0.75);
    const ink = std.max(middle * 0.9, kerb * 0.45) * (1 - shadow * 0.5) + wet * 0.55 + 0.06;
    const color = std.mix(p.inks[0], p.glow, std.saturate(wet * 1.6 + 0.15));
    const distance = std.length(position - cameras.current.$.position);
    return d.vec4f(color, ink * inside * w.city * std.exp(-distance / HAZE));
  };

  /** Whether a point of the ground lies off the editor's page. */
  const offPage = (p: d.v2f) => {
    'use gpu';
    const page = world.$.page;
    return p.x < page.x || p.y < page.y || p.x > page.z || p.y > page.w;
  };

  return { skyAt, hazed, groundAt, offPage };
}

export type Air = ReturnType<typeof createAir>;

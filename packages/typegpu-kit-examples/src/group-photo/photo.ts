import { passes } from '@typegpu/kit';
import { sdDisk } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { WAVES } from './crowd.ts';
import { apart, fold, INRADIUS, lifted, seenFrom, View } from './disk.ts';
import { memberOf, portrait } from './face.ts';
import { between } from './moods.ts';
import { cover, ellipse } from './shapes.ts';

const PAPER = d.vec3f(0.965, 0.945, 0.915);
const INK = d.vec3f(0.13, 0.1, 0.14);
const ONLINE = d.vec3f(0.16, 0.76, 0.42);
/** Half the gap between tiles, as a hyperbolic distance. */
const GAP = 0.022;
/** Seconds a face takes to change, and how long each mood lasts on it, plus up to a third more. */
const CHANGE = 0.22;
const LASTS = 2.7;
/** Seconds by which neighbours in the same distance may differ. */
const STAGGER = 0.34;
/** Pixel widths, in tile inradii, over which a portrait fades into one colour. */
const COARSE = { from: 0.16, to: 0.42 };

export const Wave = d.struct({
  /** Its source on the hyperboloid. */
  source: d.vec3f,
  age: d.f32,
  mood: d.u32,
});

export const Photo = d.struct({
  view: View,
  /** The disk's middle and radius, and a point, in pixels from the top left with y down. */
  middle: d.vec2f,
  radius: d.f32,
  point: d.f32,
  /** Where everyone looks, on the disk. */
  gaze: d.vec2f,
  time: d.f32,
  /** Hyperbolic distance a mood travels in a second. */
  speed: d.f32,
  /** The middle of the infinity sign, in pixels, and its size in points. */
  endless: d.vec2f,
  sign: d.f32,
  waves: d.arrayOf(Wave, WAVES),
});

/** What a face is doing: a mood, how far into it, and the seconds since it caught it. */
const Feeling = d.struct({ mood: d.u32, part: d.f32, since: d.f32 });

/** An infinity sign, a stroke round two rings that cross in the middle. */
const endless = (p: d.v2f, size: number) => {
  'use gpu';
  const q = d.vec2f(std.abs(p.x), std.abs(p.y)) / size;
  const ring = 0.21;
  const aside = 0.29;
  // Where the line through the middle touches the ring
  const touch = d.vec2f(aside - (ring * ring) / aside, 0);
  const along = std.normalize(
    d.vec2f(touch.x, (ring * std.sqrt(aside * aside - ring * ring)) / aside),
  );
  const crossing = std.abs(q.x * along.y - q.y * along.x);
  const round = std.abs(sdDisk(q - d.vec2f(aside, 0), ring));
  return (std.select(round, crossing, q.x < touch.x) - 0.045) * size;
};

/** The page and the round photo, one fold and at most one portrait a pixel. */
export function createPhoto(root: TgpuRoot) {
  const photo = root.createUniform(Photo);

  /** The last mood to have reached `spot`, whose own `beat` staggers it. */
  const feelingAt = (spot: d.v3f, beat: number) => {
    'use gpu';
    let mood = d.u32(0);
    let since = d.f32(99);
    for (const i of std.range(WAVES)) {
      const wave = photo.$.waves[i];
      const caught = wave.age - apart(spot, wave.source) / photo.$.speed - beat * STAGGER;
      if (caught > 0 && wave.age > 0) {
        mood = wave.mood;
        since = caught;
      }
    }
    const lasts = LASTS * (1 + beat * 0.33);
    const part = std.smoothstep(0, CHANGE, since) * std.smoothstep(lasts + 0.5, lasts, since);
    return Feeling({ mood, part, since });
  };

  /** The disk at `z`, where a pixel is `pixel` wide. */
  const crowdAt = (z: d.v2f, pixel: number) => {
    'use gpu';
    const tile = fold(photo.$.view, z);
    const who = memberOf(tile.member);
    const own = seenFrom(z, tile.middle);
    const stretch = 1 / std.max(1 - std.dot(z, z), 1e-5);
    const wide = (pixel * stretch * (1 - std.dot(own, own))) / INRADIUS;
    const feeling = feelingAt(lifted(tile.middle), who.beat);
    const mood = between(0, feeling.mood, feeling.part);

    const flat = who.backdrop + (mood.tint - who.backdrop) * mood.tinted;
    const far = std.smoothstep(COARSE.from, COARSE.to, wide);
    let color = flat * 0.68 + who.skin * 0.2 + who.hair * 0.12;
    if (far < 1) {
      // Along the geodesic from the face to what it looks at
      const ahead = seenFrom(photo.$.gaze, tile.middle);
      const away = std.length(ahead);
      const look = (ahead / std.max(away, 1e-4)) * std.min(away * 2.6, 1);

      // Catching a mood makes a face jump
      const jump = std.exp(-5.5 * feeling.since) * std.sin(15 * feeling.since);
      const giggle = std.sin(feeling.since * 34) * std.exp(-1.1 * feeling.since);
      const laughing = mood.lids * std.max(mood.cheer, 0);
      let at = own / INRADIUS;
      at = (at - d.vec2f(0, 0.03 * giggle * laughing)) / (1 + 0.16 * jump);
      const blink = std.fract(photo.$.time * (0.19 + 0.13 * who.beat) + who.beat * 7);
      const shut = std.saturate(1 - std.abs(blink - 0.02) * 60);
      color += (portrait(who, mood, at, look, shut, wide) - color) * (1 - far);
    }
    // Seams of paper, as long as they are wider than a pixel or so
    const line = pixel * 2 * stretch;
    const seam = std.saturate(0.5 + (tile.edge + GAP) / line) * std.saturate((GAP * 3) / line);
    return color + (PAPER - color) * seam;
  };

  const drawing = passes.drawing({
    label: 'group photo',
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      const at = uv * passes.viewport.$.size;
      const from = at - photo.$.middle;
      const radius = photo.$.radius;
      const z = d.vec2f(from.x, -from.y) / radius;
      const pixel = 1 / radius;
      const edge = std.length(from) - radius;

      let color = PAPER * (1.02 - 0.05 * std.length(uv - d.vec2f(0.5, 0.35)));
      // The photo's shadow on the page
      const below = std.length(from - d.vec2f(0, radius * 0.045)) - radius;
      color *= 1 - 0.2 * std.exp(-std.max(below, 0) / (radius * 0.055));
      if (edge < 1) {
        let crowd = crowdAt(
          z * std.min(1, (1 - 0.5 * pixel) / std.max(std.length(z), 1e-4)),
          pixel,
        );
        // A slight dome, darker toward the rim
        const far = std.dot(z, z);
        crowd *= 1 - 0.12 * far * far * far * far * far * far;
        color += (crowd - color) * std.saturate(0.5 - edge);
      }

      // Who everyone looks at: a bee
      const bee = photo.$.middle + photo.$.gaze * d.vec2f(1, -1) * radius;
      const hover = std.sin(photo.$.time * 5) * 0.09;
      const size = radius * 0.062;
      const b = (at - bee) / size + d.vec2f(0, hover);
      const soft = 1 / size;
      color *=
        1 - 0.3 * std.exp(-3 * std.max(ellipse(b - d.vec2f(0.12, 1.15), d.vec2f(0.7, 0.32)), 0));
      const flap = 0.55 + 0.35 * std.sin(photo.$.time * 70);
      const wing = ellipse(
        d.vec2f(std.abs(b.x + 0.05) - 0.42, b.y + 0.72),
        d.vec2f(0.38, 0.52 * flap),
      );
      color += (d.vec3f(1) - color) * cover(wing, soft) * 0.8;
      color += (INK - color) * cover(std.abs(wing) - 0.035, soft) * 0.7;
      const body = ellipse(b, d.vec2f(0.86, 0.62));
      color += (INK - color) * cover(body - 0.09, soft);
      const stripe = std.smoothstep(
        -0.5 * soft,
        0.5 * soft,
        std.abs(std.fract(b.x * 1.35 + 0.42) - 0.5) - 0.2,
      );
      const fuzz = d.vec3f(1, 0.77, 0.16) * (1.05 - 0.22 * b.y);
      color += (INK + (fuzz - INK) * stripe - color) * cover(body, soft);

      // Online
      const dot = std.length(from - d.vec2f(Math.SQRT1_2) * radius);
      const badge = radius * 0.062;
      color += (PAPER - color) * std.saturate(0.5 - (dot - badge * 1.36));
      color += (ONLINE - color) * std.saturate(0.5 - (dot - badge));

      const sign = endless(at - photo.$.endless, photo.$.sign * photo.$.point);
      color += (INK - color) * std.saturate(0.5 - sign) * 0.62;
      return d.vec4f(color, 1);
    },
  });

  return { drawing, photo };
}

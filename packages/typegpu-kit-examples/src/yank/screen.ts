// What the phone shows once the wallpaper is off it: how many still stand, how fast the hand was,
// and a gauge along the bottom

import { passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { PHONE, PLAYERS } from './stage.ts';

/** The glass inside the frame, in metres, and texels a metre. */
export const GLASS = {
  half: [PHONE.half[0] - PHONE.rim, PHONE.half[1] - PHONE.rim],
  corner: 0.144,
} as const;
export const GLASS_HALF = d.vec2f(...GLASS.half);
const TEXELS = 760;
/** The gauge: its place, half its length, and the speed at its end, in metres per second. */
const GAUGE = { z: 0.825, half: 0.36, top: 10 } as const;
/** Ticks along it. */
const TICKS = 40;

/** Speeds the gauge marks: under the first everything rides along, over the second it holds. */
export const PACE = { rides: 2, holds: 4.5 } as const;

const amber = d.vec3f(1, 0.5, 0.1);
const green = d.vec3f(0.12, 0.9, 0.42);
const red = d.vec3f(1, 0.12, 0.06);

const Reading = d.struct({
  /** The speed the needle shows, and how lit the screen is. */
  speed: d.f32,
  lit: d.f32,
  /** Share of the things that stand. */
  standing: d.f32,
});

export function createScreen(root: TgpuRoot, font: Font) {
  const sheet = targets.create(
    root,
    {
      width: Math.round(GLASS.half[0] * 2 * TEXELS),
      height: Math.round(GLASS.half[1] * 2 * TEXELS),
    },
    { ink: { format: 'rgba8unorm', sampled: true } },
  );
  const paint = passes.create(root, { color: sheet.ink, label: 'score' });
  const words = text.create(root, font, { capacity: 4, length: 16, place: text.screen });
  paint.add(words.drawing);
  const reading = root.createUniform(Reading);
  const smooth = root.createSampler({ minFilter: 'linear', magFilter: 'linear' });

  const spot = (x: number, z: number): [number, number, number] => [
    (x + GLASS.half[0]) * TEXELS,
    (z + GLASS.half[1]) * TEXELS,
    0.5,
  ];
  words.labels.patch({
    0: { position: spot(-0.44, 0.685), color: [1, 1, 1, 1] },
    1: { position: spot(-0.435, 0.766), color: [1, 1, 1, 0.55] },
    2: { position: spot(0.44, 0.685), color: [1, 1, 1, 1] },
    3: { position: spot(0.435, 0.766), color: [1, 1, 1, 0.55] },
  });
  let shown = '';

  return {
    sheet: sheet.ink,
    reading,

    /** The light of the screen at a point of the glass, in metres right and towards the viewer. */
    lightAt: (at: d.v2f) => {
      'use gpu';
      const now = reading.$;
      const uv = at / (GLASS_HALF * 2) + 0.5;
      const ink = std.textureSampleLevel(sheet.ink.$, smooth.$, uv, 0);
      let light = ink.xyz * d.vec3f(1, 0.93, 0.82);

      // The gauge lights tick by tick up to the speed
      const along = (at.x / GAUGE.half) * 0.5 + 0.5;
      const tick = std.floor(along * TICKS);
      const middle = ((tick + 0.5) / TICKS - 0.5) * 2 * GAUGE.half;
      const speed = ((tick + 0.5) / TICKS) * GAUGE.top;
      const tall = std.select(d.f32(0.016), 0.026, d.i32(tick) % 8 === 0);
      const mark = sdRoundedBox2d(at - d.vec2f(middle, GAUGE.z), d.vec2f(0.0042, tall), 0.004);
      const inside = tick >= 0 && tick < TICKS;
      const seen = std.select(d.f32(0), std.smoothstep(0.0014, -0.0014, mark), inside);
      const heat = std.select(
        std.select(green, amber, speed < PACE.holds),
        red,
        speed < PACE.rides,
      );
      light += std.mix(d.vec3f(0.07), heat * 1.5, d.f32(speed < now.speed)) * seen;

      // A little of the panel's own glow, so its black is a lit screen's
      const far = std.length(at / GLASS_HALF);
      const ground = d.vec3f(0.006, 0.006, 0.011) + d.vec3f(0.02, 0.012, 0.03) * std.exp(-far * 2);
      return (light + ground) * now.lit;
    },

    /** Rewrites the words when they change. */
    write(frame: Frame, standing: number, speed: number, word: string) {
      const next = `${standing} ${speed.toFixed(1)} ${word}`;
      if (next === shown) return;
      shown = next;
      words.write(0, `${standing}/${PLAYERS}`, { em: 0.145 * TEXELS, align: 'left' });
      words.write(1, word, { em: 0.042 * TEXELS, align: 'left' });
      words.write(2, speed.toFixed(1), { em: 0.145 * TEXELS, align: 'right' });
      words.write(3, 'metres a second', { em: 0.042 * TEXELS, align: 'right' });
      paint.record(frame);
    },
  };
}

export type ScreenUi = ReturnType<typeof createScreen>;

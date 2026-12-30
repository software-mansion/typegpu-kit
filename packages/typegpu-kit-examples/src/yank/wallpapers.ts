// The wallpapers woven into the cloth, each with the studio's backdrop to go with it, and what is
// printed on every one of them: the status bar, the labels and the page dots

import { mipmaps, passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { PHONE, THINGS } from './stage.ts';

/** The print covers this much of the cloth, in metres, at this many texels a metre. */
const PRINT = { size: [1.2, 1.9], texels: 1080 } as const;

const PRINT_SIZE = d.vec2f(...PRINT.size);

export const WALLPAPERS = ['swell', 'gingham', 'moons'] as const;
export type Wallpaper = (typeof WALLPAPERS)[number];

/** Linear colours of the backdrop, low and high in the picture, of the print and of the letters. */
export const SETS: Readonly<
  Record<Wallpaper, { low: d.v3f; high: d.v3f; print: d.v3f; reverse: d.v3f; letters: d.v3f }>
> = {
  swell: {
    low: d.vec3f(1, 0.55, 0.31),
    high: d.vec3f(0.74, 0.25, 0.13),
    print: d.vec3f(1, 0.93, 0.8),
    reverse: d.vec3f(0.3, 0.42, 0.5),
    letters: d.vec3f(0.1, 0.03, 0.012),
  },
  gingham: {
    low: d.vec3f(0.2, 0.44, 0.42),
    high: d.vec3f(0.07, 0.23, 0.24),
    print: d.vec3f(1, 0.95, 0.88),
    reverse: d.vec3f(0.6, 0.3, 0.24),
    letters: d.vec3f(1.15, 1.1, 0.98),
  },
  moons: {
    low: d.vec3f(0.6, 0.47, 0.66),
    high: d.vec3f(0.3, 0.2, 0.42),
    print: d.vec3f(1, 0.9, 0.7),
    reverse: d.vec3f(0.12, 0.09, 0.3),
    letters: d.vec3f(0.035, 0.015, 0.075),
  },
};

const soft = (edge: number, distance: number) => {
  'use gpu';
  return std.smoothstep(edge, -edge, distance);
};

/** Wide bands of dye, rolling across the cloth. `at` is metres right and towards the viewer. */
const swell = (at: d.v2f, edge: number) => {
  'use gpu';
  const across = at.x * 0.62 + at.y;
  const roll =
    across +
    0.2 * std.sin(at.x * 2.3 - at.y * 0.8 + 0.5) +
    0.09 * std.sin(at.x * 4.1 + at.y * 2.2 + 2);
  let dye = d.vec3f(0.012, 0.05, 0.115);
  dye = std.mix(d.vec3f(0.015, 0.17, 0.215), dye, soft(edge, roll + 0.62));
  dye = std.mix(d.vec3f(0.045, 0.36, 0.36), dye, soft(edge, roll + 0.3));
  dye = std.mix(d.vec3f(0.8, 0.6, 0.35), dye, soft(edge, roll + 0.03));
  dye = std.mix(d.vec3f(0.9, 0.3, 0.06), dye, soft(edge, roll - 0.2));
  dye = std.mix(d.vec3f(0.78, 0.085, 0.05), dye, soft(edge, roll - 0.46));
  dye = std.mix(d.vec3f(0.3, 0.018, 0.045), dye, soft(edge, roll - 0.82));
  return dye;
};

const gingham = (at: d.v2f, edge: number) => {
  'use gpu';
  const check = 0.074;
  const wave = std.abs(std.fract(at / (check * 2)) - 0.5) * 2 * check - check * 0.5;
  const threads = d.vec2f(soft(edge, wave.x), soft(edge, wave.y));
  const amount = (threads.x + threads.y) * 0.5;
  return std.mix(d.vec3f(0.74, 0.64, 0.5), d.vec3f(0.66, 0.018, 0.014), amount);
};

const moons = (at: d.v2f, edge: number) => {
  'use gpu';
  const cell = d.vec2f(0.3, 0.26);
  const row = std.floor(at.y / cell.y);
  const x = at.x + std.fract(row * 0.5) * cell.x;
  const column = std.floor(x / cell.x);
  const p = d.vec2f(x, at.y) - (d.vec2f(column, row) + 0.5) * cell;
  const phase = std.sin(column * 2.1 + row * 1.3);
  const disc = std.length(p) - 0.082;
  const bite = 0.074 - std.length(p - d.vec2f(phase * 0.12, -0.012));
  let dye = d.vec3f(0.028, 0.02, 0.12);
  dye = std.mix(dye, d.vec3f(0.055, 0.045, 0.24), soft(edge, disc));
  dye = std.mix(dye, d.vec3f(0.95, 0.72, 0.36), soft(edge, std.max(disc, bite)));
  return dye;
};

/** The dye of wallpaper `which`, an index in `WALLPAPERS`, with edges `edge` metres soft. */
export const dyeAt = (which: number, at: d.v2f, edge: number) => {
  'use gpu';
  if (which < 0.5) return swell(at, edge);
  if (which < 1.5) return gingham(at, edge);
  return moons(at, edge);
};

/** The status bar's battery and signal, and the dots of the pages, at a point of the cloth. */
const signs = (at: d.v2f) => {
  'use gpu';
  const battery = at - d.vec2f(0.4, -0.83);
  const shell = std.abs(sdRoundedBox2d(battery, d.vec2f(0.026, 0.0125), 0.005)) - 0.0016;
  const charge = sdRoundedBox2d(battery + d.vec2f(0.005, 0), d.vec2f(0.017, 0.0082), 0.002);
  let ink = std.min(shell, charge);
  for (let k = 0; k < 4; k++) {
    const tall = 0.004 + 0.003 * d.f32(k);
    const bar = at - d.vec2f(0.3 + 0.0135 * d.f32(k), -0.8175 - tall);
    ink = std.min(ink, sdRoundedBox2d(bar, d.vec2f(0.0042, tall), 0.002));
  }
  for (let k = -1; k <= 1; k++) {
    const dot = std.length(at - d.vec2f(0.034 * d.f32(k), 0.285)) - 0.0085;
    ink = std.min(ink, std.select(std.abs(dot) - 0.0013, dot, k === -1));
  }
  return ink;
};

/** Prints the words into a texture in the first frame. */
export function createPrint(root: TgpuRoot, font: Font) {
  const [wide, long] = PRINT.size;
  const size = { width: wide * PRINT.texels, height: long * PRINT.texels };
  const sheet = targets.create(root, size, {
    ink: { format: 'rgba8unorm', sampled: true, storage: true, mips: 6 },
  });
  const paint = passes.create(root, { color: sheet.ink, label: 'print' });
  paint.add(
    passes.drawing({
      ...passes.fullScreen,
      pixelOf: (corner) => {
        'use gpu';
        const at = (corner.uv - 0.5) * PRINT_SIZE;
        return d.vec4f(soft(0.7 / PRINT.texels, signs(at)));
      },
    }),
  );
  const labelled = THINGS.filter(({ label, half }) => label && half[0] < 0.2);
  const words = text.create(root, font, {
    capacity: labelled.length + 1,
    length: 8,
    place: text.screen,
  });
  paint.add(words.drawing);
  const put = (slot: number, word: string, em: number, x: number, z: number) => {
    words.write(slot, word, { em: em * PRINT.texels, baseline: 'middle' });
    const place: [number, number, number] = [
      (x + wide / 2) * PRINT.texels,
      (z + long / 2) * PRINT.texels,
      0.5,
    ];
    words.labels.patch({ [slot]: { position: place, color: [1, 1, 1, 1] } });
  };
  labelled.forEach(({ label = '', at, half }, k) => {
    put(k, label, 0.037, at[0], at[1] + half[2] + 0.047);
  });
  put(labelled.length, '10:09', 0.04, -PHONE.half[0] + 0.19, -0.83);
  const smaller = mipmaps.create(root, sheet.ink, { combine: mipmaps.mean });
  const smooth = root.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 8,
  });
  let printed = false;

  return {
    /** The part to share with the pass that draws the cloth. */
    sheet: sheet.ink,
    /** The ink at a point of the cloth, in metres from its middle, and in `y` how near ink is. */
    inkAt: (at: d.v2f) => {
      'use gpu';
      const uv = at / PRINT_SIZE + 0.5;
      const ink = std.textureSample(sheet.ink.$, smooth.$, uv).x;
      const near = std.textureSampleLevel(sheet.ink.$, smooth.$, uv, 4.2).x;
      const inside = std.abs(uv.x - 0.5) < 0.499 && std.abs(uv.y - 0.5) < 0.499;
      return std.select(d.vec2f(), d.vec2f(ink, std.saturate(near * 2.6)), inside);
    },
    print(frame: Frame) {
      if (printed) return;
      printed = true;
      paint.record(frame);
      const pass = frame.encoder.beginComputePass();
      smaller.record(pass);
      pass.end();
    },
  };
}

export type Print = ReturnType<typeof createPrint>;

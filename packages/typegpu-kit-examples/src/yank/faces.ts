// The icons' faces, drawn once into an atlas: colour, and in alpha how far the glaze stands out

import { mipmaps, passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import { sdBox2d, sdDisk, sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { THINGS, type Kind } from './stage.ts';

/** Cells along each side of the atlas, and texels along a cell. */
export const CELLS = 4;
const TEXELS = 320;
const SIZE = CELLS * TEXELS;

/** Each face's first cell, along and down. The widgets take two. */
const PLACES: Readonly<Record<Exclude<Kind, 'dock'>, readonly [number, number]>> = {
  clock: [0, 0],
  weather: [2, 0],
  camera: [0, 1],
  maps: [1, 1],
  photos: [2, 1],
  folder: [3, 1],
  notes: [0, 2],
  coin: [1, 2],
  music: [2, 2],
  games: [3, 2],
  phone: [0, 3],
  browser: [1, 3],
  chat: [2, 3],
  mail: [3, 3],
};

/** Each thing's cell and how many it spans across, by row; the dock has none. */
export const cells = THINGS.map(({ kind }) => {
  if (kind === 'dock') return d.vec4f(0, 0, 0, 0);
  const [x, y] = PLACES[kind];
  return d.vec4f(x, y, kind === 'clock' || kind === 'weather' ? 2 : 1, 1);
});

/** Linear colours of the glazes. */
const ink = d.vec3f(0.022, 0.02, 0.035);
const cream = d.vec3f(0.93, 0.82, 0.62);
const tomato = d.vec3f(0.86, 0.075, 0.03);
const mustard = d.vec3f(0.95, 0.43, 0.02);
const mint = d.vec3f(0.03, 0.42, 0.21);
const sky = d.vec3f(0.06, 0.32, 0.84);
const lilac = d.vec3f(0.35, 0.18, 0.86);
const blush = d.vec3f(0.95, 0.36, 0.38);
const gold = d.vec3f(1, 0.7, 0.27);
export const GLAZES = { ink, cream, tomato, mustard, mint, sky, lilac, blush, gold };

/** Lays a shape over what is there, with `color`, standing `height` out of the face. */
const laid = tgpu.fn(
  [d.vec4f, d.f32, d.vec3f, d.f32],
  d.vec4f,
)((under, distance, color, height) => {
  'use gpu';
  const edge = 2.6 / TEXELS;
  const inside = 1 - std.smoothstep(-edge, edge, distance);
  // The glaze runs thin at the rim of a shape, so its edge is round
  const round = std.smoothstep(0, 0.07, -distance);
  return d.vec4f(
    std.mix(under.xyz, color, inside),
    std.mix(under.w, height * (0.35 + 0.65 * round), inside),
  );
});

const box = (p: d.v2f, x: number, y: number, w: number, h: number, r: number) => {
  'use gpu';
  return sdRoundedBox2d(p - d.vec2f(x, y), d.vec2f(w, h), r);
};
const dot = (p: d.v2f, x: number, y: number, r: number) => {
  'use gpu';
  return sdDisk(p - d.vec2f(x, y), r);
};
const bar = (p: d.v2f, ax: number, ay: number, bx: number, by: number, r: number) => {
  'use gpu';
  return sdLine(p, d.vec2f(ax, ay), d.vec2f(bx, by)) - r;
};

const clockFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(ink, 0);
  const side = d.vec2f(std.abs(p.x) - 0.88, p.y);
  face = laid(face, box(side, 0, 0, 0.78, 0.74, 0.16), ink * 2.6 + 0.012, 0.6);
  return laid(face, sdBox2d(p, d.vec2f(1.7, 0.012)), ink * 0.4, 0);
};

const weatherFace = (p: d.v2f) => {
  'use gpu';
  const dusk = std.mix(d.vec3f(0.3, 0.62, 0.95), sky, std.smoothstep(-0.9, 0.9, p.y));
  let face = d.vec4f(dusk, 0);
  face = laid(face, dot(p, -1.0, 0.2, 0.46), mustard, 1);
  const puff = std.min(dot(p, -0.86, -0.3, 0.3), dot(p, -0.46, -0.16, 0.36));
  const cloud = std.min(
    std.min(puff, dot(p, -0.12, -0.34, 0.24)),
    box(p, -0.5, -0.44, 0.62, 0.15, 0.14),
  );
  face = laid(face, cloud, d.vec3f(0.95, 0.92, 0.86), 1);
  // The degree sign, which the font lacks
  return laid(face, std.abs(dot(p, 1.36, 0.24, 0.075)) - 0.028, d.vec3f(0.95, 0.92, 0.86), 1);
};

const cameraFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(cream, 0);
  face = laid(face, dot(p, 0, -0.04, 0.62), ink, 1);
  face = laid(face, dot(p, 0, -0.04, 0.45), d.vec3f(0.07, 0.08, 0.13), 0.6);
  face = laid(face, dot(p, 0, -0.04, 0.33), d.vec3f(0.02, 0.1, 0.32), 0.3);
  face = laid(face, dot(p, 0, -0.04, 0.17), ink, 0.1);
  face = laid(face, dot(p, -0.15, 0.13, 0.075), d.vec3f(0.6, 0.8, 1), 0.3);
  return laid(face, dot(p, 0.66, 0.66, 0.1), tomato, 0.8);
};

const mapsFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(mint, 0);
  face = laid(face, bar(p, -1.2, -0.95, 1.2, 0.05, 0.17), cream, 0.3);
  face = laid(face, bar(p, -0.75, 1.2, -0.25, -1.2, 0.09), cream, 0.3);
  face = laid(face, box(p, 0.95, -1.0, 0.75, 0.42, 0.1), d.vec3f(0.12, 0.5, 0.86), 0.2);
  const head = dot(p, 0.18, 0.3, 0.36);
  const tail = std.max(
    std.dot(std.abs(p - d.vec2f(0.18, -0.52)) * d.vec2f(1, -1), d.vec2f(0.86, 0.51)) +
      std.min(p.y + 0.52, 0) * 1.02,
    p.y - 0.12,
  );
  face = laid(face, std.min(head, tail), tomato, 1);
  return laid(face, dot(p, 0.18, 0.32, 0.14), cream, 0.5);
};

const photosFace = (p: d.v2f) => {
  'use gpu';
  const glow = std.mix(d.vec3f(0.98, 0.5, 0.2), blush, std.smoothstep(-0.4, 0.9, p.y));
  let face = d.vec4f(glow, 0);
  face = laid(face, dot(p, 0.34, 0.24, 0.32), cream, 0.8);
  const far = p.y + 0.14 + 0.2 * std.cos(p.x * 2.6 + 0.6);
  face = laid(face, far, lilac, 0.5);
  const near = p.y + 0.56 - 0.26 * std.sin(p.x * 2.1 + 0.9);
  return laid(face, near, d.vec3f(0.07, 0.03, 0.26), 1);
};

const folderFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(d.vec3f(0.46, 0.6, 0.72), 0);
  const q = std.abs(p) - 0.38;
  const tile = sdRoundedBox2d(q, d.vec2f(0.29), 0.1);
  const top = std.select(cream, mustard, p.x > 0);
  const low = std.select(tomato, lilac, p.x > 0);
  return laid(face, tile, std.select(low, top, p.y > 0), 1);
};

const gamesFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(d.vec3f(0.72, 0.5, 0.46), 0);
  const cell = std.clamp(std.round(p / 0.52), d.vec2f(-1), d.vec2f(1));
  const tile = sdRoundedBox2d(p - cell * 0.52, d.vec2f(0.2), 0.075);
  const pick = std.fract((cell.x + 1 + (cell.y + 1) * 3) * 0.4 + 0.05);
  const warm = std.select(mustard, cream, pick > 0.35);
  const cool = std.select(sky, mint, pick > 0.75);
  return laid(face, tile, std.select(warm, cool, pick > 0.55), 1);
};

const notesFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(cream, 0);
  face = laid(face, 0.42 - p.y, mustard, 0.8);
  const line = std.clamp(std.round((p.y + 0.18) / 0.32), -1, 1) * 0.32 - 0.18;
  const long = std.select(d.f32(0.62), 0.2, p.y < -0.36);
  return laid(face, bar(p, -0.62, line, long, line, 0.045), ink, 0.4);
};

const coinFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(gold, 0);
  const far = std.length(p);
  face = laid(face, std.abs(far - 0.86) - 0.05, gold, 1);
  // A round-pointed star
  const turn = std.atan2(p.x, p.y);
  const star = far * (1 + 0.24 * std.cos(turn * 5 + Math.PI)) - 0.5;
  return laid(face, star * 0.8, gold, 1);
};

const musicFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(tomato, 0);
  let note = std.min(dot(p, -0.36, -0.46, 0.21), dot(p, 0.36, -0.34, 0.21));
  note = std.min(note, bar(p, -0.21, -0.44, -0.21, 0.4, 0.062));
  note = std.min(note, bar(p, 0.51, -0.32, 0.51, 0.52, 0.062));
  note = std.min(note, bar(p, -0.18, 0.4, 0.48, 0.52, 0.11));
  return laid(face, note, cream, 1);
};

const phoneFace = (p: d.v2f) => {
  'use gpu';
  // A handset: a bowl between two cups, leaning
  const q = d.vec2f(p.x - p.y, p.x + p.y) * Math.SQRT1_2 + d.vec2f(0, 0.1);
  const far = d.vec2f(std.abs(q.x), q.y);
  let set = std.max(
    std.abs(std.length(q - d.vec2f(0, 0.5)) - 0.78) - 0.12,
    std.max(far.x - 0.52, q.y - 0.1),
  );
  set = std.min(set, box(far, 0.5, 0.03, 0.18, 0.2, 0.09));
  return laid(d.vec4f(mint, 0), set, cream, 1);
};

const browserFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(sky, 0);
  face = laid(face, dot(p, 0, 0, 0.72), cream, 0.5);
  const q = d.vec2f(p.x + p.y, p.y - p.x) * Math.SQRT1_2;
  const needle = std.abs(q.y) * 3.1 + std.abs(q.x) - 0.6;
  face = laid(face, needle * 0.32, std.select(ink, tomato, q.x > 0), 1);
  return laid(face, dot(p, 0, 0, 0.07), cream, 1);
};

const chatFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(lilac, 0);
  const bubble = std.min(box(p, 0, 0.1, 0.66, 0.46, 0.3), bar(p, -0.3, -0.3, -0.52, -0.58, 0.075));
  face = laid(face, bubble, cream, 1);
  const dots = d.vec2f(p.x - std.clamp(std.round(p.x / 0.32), -1, 1) * 0.32, p.y - 0.1);
  return laid(face, sdDisk(dots, 0.085), lilac, 0.4);
};

const mailFace = (p: d.v2f) => {
  'use gpu';
  let face = d.vec4f(ink * 1.6 + d.vec3f(0, 0.004, 0.03), 0);
  face = laid(face, box(p, 0, 0, 0.7, 0.48, 0.1), cream, 1);
  const flap = d.vec2f(std.abs(p.x), p.y);
  face = laid(face, bar(flap, 0, -0.1, 0.66, 0.42, 0.035), d.vec3f(0.42, 0.33, 0.24), 0.2);
  return laid(face, dot(p, 0.6, 0.48, 0.2), tomato, 1);
};

/** The face in a cell of the atlas, at a point from -1 to 1 up and across one cell. */
const faceIn = (cell: d.v2i, p: d.v2f) => {
  'use gpu';
  const wide = p + d.vec2f(std.select(d.f32(-1), 1, (cell.x & 1) === 1), 0);
  switch (cell.y * CELLS + cell.x) {
    case 0:
    case 1:
      return clockFace(wide);
    case 2:
    case 3:
      return weatherFace(wide);
    case 4:
      return cameraFace(p);
    case 5:
      return mapsFace(p);
    case 6:
      return photosFace(p);
    case 7:
      return folderFace(p);
    case 8:
      return notesFace(p);
    case 9:
      return coinFace(p);
    case 10:
      return musicFace(p);
    case 11:
      return gamesFace(p);
    case 12:
      return phoneFace(p);
    case 13:
      return browserFace(p);
    case 14:
      return chatFace(p);
    default:
      return mailFace(p);
  }
};

/** Bakes the faces into one atlas in the first frame. */
export function createFaces(root: TgpuRoot, font: Font) {
  const sheet = targets.create(
    root,
    { width: SIZE, height: SIZE },
    { faces: { format: 'rgba16float', sampled: true, storage: true, mips: 5 } },
  );
  const paint = passes.create(root, { color: sheet.faces, label: 'faces' });
  paint.add(
    passes.drawing({
      ...passes.fullScreen,
      pixelOf: (corner) => {
        'use gpu';
        const grid = corner.uv * CELLS;
        const p = (std.fract(grid) * 2 - 1) * d.vec2f(1, -1);
        return faceIn(d.vec2i(grid), p);
      },
    }),
  );
  const words = text.create(root, font, { capacity: 3, length: 5, place: text.screen });
  paint.add(words.drawing);
  words.write(0, '10', { em: TEXELS * 0.72, baseline: 'middle' });
  words.write(1, '09', { em: TEXELS * 0.72, baseline: 'middle' });
  words.write(2, '21', { em: TEXELS * 0.4, baseline: 'middle' });
  words.labels.patch({
    0: { position: [TEXELS * 0.56, TEXELS * 0.5, 0.5], color: [0.93, 0.82, 0.62, 1] },
    1: { position: [TEXELS * 1.44, TEXELS * 0.5, 0.5], color: [0.93, 0.82, 0.62, 1] },
    2: { position: [TEXELS * 3.4, TEXELS * 0.5, 0.5], color: [0.95, 0.92, 0.86, 1] },
  });
  const smaller = mipmaps.create(root, sheet.faces, { combine: mipmaps.mean });
  let baked = false;

  return {
    sheet: sheet.faces,
    bake(frame: Frame) {
      if (baked) return;
      baked = true;
      paint.record(frame);
      const pass = frame.encoder.beginComputePass();
      smaller.record(pass);
      pass.end();
    },
  };
}

export type Faces = ReturnType<typeof createFaces>;

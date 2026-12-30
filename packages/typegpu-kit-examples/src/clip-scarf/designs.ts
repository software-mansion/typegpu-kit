// What has been copied, as prints on silk. Each is drawn once into a layer of one texture, its
// type set with the kit's text, so a card and the silk that comes out of it show the same thing

import { mipmaps, passes, targets, text, type Font, type Frame, type Scope } from '@typegpu/kit';
import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { opSmoothUnion, sdBezier, sdDisk, sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import { WIDTH } from './silk.ts';

export const [COLOUR, MESSAGE, STICKER, PHOTO, TABLE, PASSWORD, OBJECT, DRAFT, CHECKER, BOXERS] = [
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
] as const;
const COUNT = 10;
/** The cards on the desk, newest first, which is the order they come out in. */
export const CARDS = [COLOUR, MESSAGE, STICKER, PHOTO, TABLE, PASSWORD];
/** The whole history: the cards, then what should have been cleared long ago. */
export const PAST: readonly number[] = [...CARDS, DRAFT, OBJECT, BOXERS, CHECKER];

const SIZE = 1024;
/** A linear colour, on the CPU or as a constant in a shader. */
export const hex = tgpu.comptime((value: string) => srgbToLinear(hexToRgb(value)));

/** Each print's ground, its hem and the thread that shows as the silk turns away. */
const INKS = {
  ground: [
    '#ee2a1f',
    '#1c3fe6',
    '#ffc21a',
    '#ffb28a',
    '#0b8f62',
    '#f0398b',
    '#2a1048',
    '#f7efe0',
    '#f4f1ec',
    '#fff6f2',
  ],
  hem: [
    '#ffb9a0',
    '#f7efe0',
    '#f0398b',
    '#17406b',
    '#f7efe0',
    '#ffd21f',
    '#7cf2c4',
    '#ee2a1f',
    '#1c3fe6',
    '#e3122d',
  ],
  weft: [
    '#ff7a3c',
    '#35b6ff',
    '#ff7e1d',
    '#ff6fae',
    '#b8e04a',
    '#ff9a5a',
    '#7a3df0',
    '#ffd9a8',
    '#a9c6ff',
    '#ffc4d2',
  ],
};
const table = (values: readonly string[]) =>
  tgpu.const(
    d.arrayOf(d.vec3f, COUNT),
    values.map((value) => hex(value)),
  );
const grounds = table(INKS.ground);
const hems = table(INKS.hem);
/** The colour a print's silk turns to at a grazing angle. */
export const wefts = table(INKS.weft);

const WHITE = hex('#fffaf2');
const INK = hex('#171430');

/** From the cloth, 0 to 1 across, to its picture: x along the rope, y up, in world units. */
const pictureOf = (uv: d.v2f) => {
  'use gpu';
  return d.vec2f(1 - uv.x - uv.y, uv.y - uv.x) * (WIDTH * Math.SQRT1_2);
};
/** And back, for a card that shows the picture's middle. */
export const clothOf = (picture: d.v2f) => {
  'use gpu';
  const p = picture / (WIDTH * Math.SQRT1_2);
  return d.vec2f(1 - p.x - p.y, 1 - p.x + p.y) * 0.5;
};

const cover = (distance: number) => {
  'use gpu';
  // A texel is `WIDTH / SIZE` world units wide
  return std.saturate(0.5 - distance * (SIZE / WIDTH));
};
const heart = (point: d.v2f, size: number) => {
  'use gpu';
  const p = d.vec2f(std.abs(point.x), point.y + size * 0.55) / size;
  if (p.x + p.y > 1) return (std.length(p - d.vec2f(0.25, 0.75)) - 0.3535) * size;
  const a = p - d.vec2f(0, 1);
  const b = p - 0.5 * std.max(p.x + p.y, 0);
  return std.sqrt(std.min(std.dot(a, a), std.dot(b, b))) * std.sign(p.x - p.y) * size;
};

const photo = (p: d.v2f) => {
  'use gpu';
  let color = std.mix(hex('#ffd7a0'), hex('#ff8f7c'), std.smoothstep(0.2, 1.7, p.y));
  color = std.mix(color, hex('#fff3cf'), cover(sdDisk(p - d.vec2f(0.45, 0.42), 0.46)));
  const far = std.sin(p.x * 1.7 + 0.6) * 0.22 + std.sin(p.x * 3.7) * 0.07 + 0.1;
  color = std.mix(color, hex('#e2607f'), cover(p.y - far));
  const middle = std.sin(p.x * 1.3 - 1.4) * 0.3 - 0.28;
  color = std.mix(color, hex('#7b3a86'), cover(p.y - middle));
  const close = std.sin(p.x * 1.9 + 2.2) * 0.2 - 0.78;
  return std.mix(color, hex('#17406b'), cover(p.y - close));
};

/** A smile that has begun to melt. */
const sticker = (p: d.v2f, ground: d.v3f) => {
  'use gpu';
  let face = sdDisk(p - d.vec2f(0, 0.16), 0.98);
  face = opSmoothUnion(
    face,
    sdRoundedBox2d(p - d.vec2f(0.12, -0.82), d.vec2f(1.32, 0.1), 0.1),
    0.34,
  );
  face = opSmoothUnion(face, sdDisk(p - d.vec2f(-1.36, -0.98), 0.1), 0.2);
  let color = std.mix(ground, WHITE, cover(face - 0.11));
  color = std.mix(color, hex('#ff5a2c'), cover(face));
  const left = sdDisk((p - d.vec2f(-0.36, 0.42)) * d.vec2f(1.35, 1), 0.17);
  const right = sdDisk((p - d.vec2f(0.4, 0.3)) * d.vec2f(1.35, 0.9), 0.18);
  color = std.mix(color, INK, cover(std.min(left, right)));
  const glint = sdDisk(p - d.vec2f(-0.33, 0.49), 0.05);
  color = std.mix(color, WHITE, cover(std.min(glint, sdDisk(p - d.vec2f(0.44, 0.38), 0.05))));
  const mouth = sdBezier(p, d.vec2f(-0.52, -0.06), d.vec2f(0.06, -0.72), d.vec2f(0.68, -0.2));
  return std.mix(color, INK, cover(mouth - 0.06));
};

/** The outline of a pair of boxers in the square it is cut from, below 0 inside. */
export const cutBoxers = (uv: d.v2f) => {
  'use gpu';
  const p = d.vec2f(std.abs(uv.x - 0.5), uv.y);
  // Two short legs, their hems cut on a slant, and the gap between them
  const side = p.x - (0.46 + 0.07 * uv.y);
  const gap = std.min(0.012 + (uv.y - 0.4) * 0.5 - p.x, uv.y - 0.4);
  return std.max(std.max(side, gap), uv.y - 0.74 + p.x * 0.14);
};

const boxers = (uv: d.v2f) => {
  'use gpu';
  const p = uv * WIDTH;
  // Rows of hearts, every other one shifted and turned a little
  const cell = d.vec2f(0.68, 0.6);
  const row = std.floor(p.y / cell.y);
  const x = p.x / cell.x + std.fract(row * 0.5);
  const q = d.vec2f(std.fract(x) - 0.5, 0.5 - std.fract(p.y / cell.y)) * cell;
  let color = std.mix(d.vec3f(grounds.$[BOXERS]), hex('#e3122d'), cover(heart(q, 0.36)));
  // The seam down the front, and the band
  const seam = std.abs(p.x - WIDTH / 2) - 0.02;
  color = std.mix(color, color * 0.72, cover(seam));
  const hem = std.abs(cutBoxers(uv) * WIDTH + 0.12) - 0.045;
  color = std.mix(color, hex('#e3122d'), cover(hem));
  const band = 0.74;
  const elastic = hex('#e3122d') * (0.82 + 0.18 * std.sin(p.x * 60));
  color = std.mix(color, elastic, cover(p.y - band));
  return std.mix(color, WHITE, cover(std.abs(std.abs(p.y - band * 0.5) - 0.31) - 0.018));
};

const paint = (uv: d.v2f, design: number) => {
  'use gpu';
  const p = pictureOf(uv);
  const ground = d.vec3f(grounds.$[design]);
  let color = d.vec3f(ground);
  switch (design) {
    case COLOUR: {
      // A swatch with its dropper ring
      const ring = std.abs(sdDisk(p - d.vec2f(0, 0.62), 0.42)) - 0.07;
      color = std.mix(color, WHITE, cover(ring));
      color = std.mix(color, hex('#ff8a5c'), cover(sdDisk(p - d.vec2f(0, 0.62), 0.24)));
      break;
    }
    case MESSAGE: {
      const bubble = sdRoundedBox2d(p - d.vec2f(0, 0.1), d.vec2f(1.42, 0.74), 0.34);
      const tail = std.max(
        sdRoundedBox2d(p - d.vec2f(0.98, -0.62), d.vec2f(0.34, 0.32), 0.04),
        (p.x - 1.2) * 0.8 - (p.y + 0.7) * 0.6,
      );
      color = std.mix(color, WHITE, cover(std.min(bubble, tail)));
      break;
    }
    case STICKER: {
      color = sticker(p, ground);
      break;
    }
    case PHOTO: {
      color = photo(p);
      break;
    }
    case TABLE: {
      const sheet = sdRoundedBox2d(p, d.vec2f(1.36, 0.98), 0.1);
      color = std.mix(color, WHITE, cover(sheet));
      const head = std.max(sheet, 0.5 - p.y);
      color = std.mix(color, hex('#b8e04a'), cover(head));
      const across = std.abs(std.fract(p.y / 0.49 + 0.98) - 0.5) * 0.49;
      const down = std.abs(p.x + 0.32);
      const rule = std.max(std.min(std.abs(0.245 - across), down) - 0.022, sheet);
      color = std.mix(color, ground, cover(rule));
      break;
    }
    case PASSWORD: {
      color = std.mix(color, WHITE, cover(sdRoundedBox2d(p, d.vec2f(1.62, 0.46), 0.46)));
      const at = d.vec2f(p.x - (std.clamp(std.round(p.x / 0.36 - 0.5), -4, 3) + 0.5) * 0.36, p.y);
      color = std.mix(color, INK, cover(sdDisk(at, 0.125)));
      break;
    }
    case CHECKER: {
      const cell = std.floor(p / 0.42);
      const odd = std.fract((cell.x + cell.y) * 0.5) * 2;
      color = std.mix(d.vec3f(ground), hex('#b9bccb'), odd);
      const frame = std.abs(sdRoundedBox2d(p, d.vec2f(1.26, 0.84), 0.01)) - 0.035;
      color = std.mix(color, hex('#1c3fe6'), cover(frame));
      const knob = std.abs(std.abs(p) - d.vec2f(1.26, 0.84)) - 0.12;
      color = std.mix(color, hex('#1c3fe6'), cover(std.max(knob.x, knob.y)));
      color = std.mix(color, WHITE, cover(std.max(knob.x, knob.y) + 0.045));
      break;
    }
    case BOXERS: {
      return boxers(uv);
    }
    default: {
      // A rule under the type
      const rule = sdLine(p, d.vec2f(-1.2, -0.66), d.vec2f(1.2, -0.66)) - 0.03;
      color = std.mix(color, hems.$[design], cover(rule));
    }
  }
  // A rolled hem in a second colour, with a thin line inside it
  const edge = (0.5 - std.max(std.abs(uv.x - 0.5), std.abs(uv.y - 0.5))) * WIDTH;
  color = std.mix(color, hems.$[design], cover(edge - 0.17));
  return std.mix(color, hems.$[design], cover(std.abs(edge - 0.27) - 0.016));
};

/** Type on the prints: which one, its size, colour and place in the picture. */
const TYPE: readonly [
  design: number,
  line: string,
  em: number,
  color: string,
  y: number,
  x?: number,
][] = [
  [COLOUR, '#EE2A1F', 0.62, '#fffaf2', -0.35],
  [MESSAGE, 'sorry,\nwrong chat', 0.5, '#1c3fe6', 0.1],
  [TABLE, 'Qty', 0.27, '#0b6f4c', 0.735, -0.78],
  [TABLE, 'Item', 0.27, '#0b6f4c', 0.735, 0.46],
  [TABLE, '12', 0.27, '#171430', 0.245, -0.78],
  [TABLE, 'doves', 0.27, '#171430', 0.245, 0.46],
  [TABLE, '1', 0.27, '#171430', -0.245, -0.78],
  [TABLE, 'rabbit', 0.27, '#171430', -0.245, 0.46],
  [TABLE, '0', 0.27, '#171430', -0.735, -0.78],
  [TABLE, 'clues', 0.27, '#171430', -0.735, 0.46],
  [OBJECT, '[object\nObject]', 0.72, '#7cf2c4', 0.12],
  [DRAFT, 'draft_final_\nFINAL_v7', 0.5, '#171430', 0.1],
  // Along the waistband, whose cloth is not turned
  [BOXERS, 'TA-DA!  TA-DA!', 0.5, '#fffaf2', 0],
];
const GLYPHS = 24;

/** Draws the prints once, in the first frame. */
export function createPrints(root: Scope, font: Font) {
  const { sheets } = targets.create(
    root,
    { width: SIZE, height: SIZE },
    {
      sheets: {
        format: 'rgba8unorm-srgb',
        layers: COUNT,
        mips: Math.log2(SIZE) + 1,
        sampled: true,
      },
    },
  );
  const press = passes.create(root, { color: sheets, label: 'prints' });
  const type = text.create(root, font, {
    capacity: TYPE.length,
    length: GLYPHS,
    // Set in the picture, and only on its own print's layer
    place: (position, offset) => {
      'use gpu';
      let uv = clothOf(position.xy + offset);
      if (position.z > d.f32(BOXERS) - 0.5 && position.z < d.f32(BOXERS) + 0.5) {
        uv = d.vec2f(0.5 + offset.x / WIDTH, (0.37 - offset.y) / WIDTH);
      }
      const shown = d.u32(position.z + 0.5) === passes.layer.$;
      return d.vec4f(uv.x * 2 - 1, 1 - uv.y * 2, 0, std.select(d.f32(-1), d.f32(1), shown));
    },
  });
  press.add(
    passes.drawing({
      ...passes.fullScreen,
      pixelOf: (corner) => {
        'use gpu';
        return d.vec4f(paint(corner.uv, passes.layer.$), 1);
      },
    }),
    type.drawing,
  );
  type.labels.write(
    TYPE.map(([design, , , color, y, x = 0]) => ({
      position: d.vec3f(x, y, design),
      color: d.vec4f(hex(color), 1),
    })),
  );
  TYPE.forEach(([, line, em], i) => type.write(i, line, { em, leading: 1.05 }));
  const levels = mipmaps.create(root, sheets, { combine: mipmaps.mean });
  let drawn = false;

  return {
    sheets,
    record(frame: Frame) {
      if (drawn) return;
      drawn = true;
      press.record(frame);
      levels.record(frame);
    },
  };
}
export type Prints = ReturnType<typeof createPrints>;

// The product page: where the photograph lies, and the words, swatches and sizes beside it, which
// sit on the page behind whoever walks out over them

import { passes, pipelines, quads, text, type Font, type Surface } from '@typegpu/kit';
import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { COLOURS, FABRICS, type FabricName } from './fabrics.ts';
import type { GarmentName } from './garments.ts';
import { createJolt, type Box } from './jolt.ts';

/** The sizes: how much wider and longer than an M, and what the page says of the fit. */
export const SIZES = {
  XS: { girth: 0.85, length: 0.94, note: 'Nobody can breathe in this one.' },
  S: { girth: 0.93, length: 0.97, note: 'A close fit on nobody.' },
  M: { girth: 1, length: 1, note: 'Nobody is 178 cm and wears a size M.' },
  L: { girth: 1.1, length: 1.03, note: 'A little room for nobody.' },
  XL: { girth: 1.24, length: 1.07, note: 'Nobody likes it loose.' },
  '3XL': { girth: 1.5, length: 1.14, note: 'Two nobodies would fit.' },
  '6XL': { girth: 1.9, length: 1.24, note: 'Nobody is lost in here somewhere.' },
} as const;
export type SizeName = keyof typeof SIZES;

/** What the page says of each garment. */
const STORY: Record<GarmentName, { title: string; price: string; tab: string }> = {
  dress: { title: 'The Circle\nDress', price: 'EUR 420', tab: 'Dress' },
  hoodie: { title: 'The Day Off\nHoodie', price: 'EUR 240', tab: 'Hoodie' },
  coat: { title: 'The Long\nCoat', price: 'EUR 890', tab: 'Coat' },
};

/** What the page says while nobody is up to something. */
const NEWS = {
  bare: 'Nobody is getting changed.',
  held: 'Nobody would like that back.',
  away: 'Nobody is out for a walk.',
} as const;
export type News = keyof typeof NEWS;

export interface Choice {
  garment: GarmentName;
  colour: number;
  size: SizeName;
  fabric: FabricName;
}
export type Tap =
  | { readonly kind: 'garment'; readonly value: GarmentName }
  | { readonly kind: 'colour'; readonly value: number }
  | { readonly kind: 'size'; readonly value: SizeName }
  | { readonly kind: 'fabric'; readonly value: FabricName }
  | { readonly kind: 'bag' };

const ink = (hex: string, alpha = 1) => {
  const { x, y, z } = srgbToLinear(hexToRgb(hex));
  return d.vec4f(x, y, z, alpha);
};
const INK = ink('#1b1a1d');
const SOFT = ink('#7d7a78');
const WHITE = ink('#f7f5f1');
const RULE = ink('#c9c5bf');
const NONE = d.vec4f();

type Setting = Parameters<text.TextSet['write']>[2];

const Plate = d
  .struct({
    /** Left and top, then width and height, in points. */
    at: d.vec2f,
    size: d.vec2f,
    fill: d.vec4f,
    line: d.vec4f,
    round: d.f32,
    stroke: d.f32,
  })
  .$name('Plate');
const PLATES = 48;
const LABELS = 40;
const GLYPHS = 48;

const keys = <K extends string>(of: Record<K, unknown>) => Object.keys(of) as K[];

export function createPage(root: TgpuRoot, font: Font, surface: Surface) {
  const plates = root.createBuffer(d.arrayOf(Plate, PLATES)).$usage('storage');
  const plate = plates.as('readonly');
  const words = text.create(root, font, {
    capacity: LABELS,
    length: GLYPHS,
    place: text.screen,
    label: 'page words',
  });

  let taps: { x: number; y: number; w: number; h: number; tap: Tap }[] = [];
  let drawn: (d.InferInput<typeof Plate> & { readonly at: d.v2f })[] = [];
  let said: string[] = [];
  let labels = 0;
  let unit = 1;
  let laid = '';
  const jolt = createJolt(PLATES + LABELS);
  /** Where each label belongs, in pixels, its colour, and how far off it was last drawn. */
  let homes: { x: number; y: number; color: d.v4f; dx: number; dy: number }[] = [];
  let [across, down] = [1, 1];

  const scaled = ([x, y, w, h]: Box): Box => [x * unit, y * unit, w * unit, h * unit];
  const settle = (i: number) => {
    const home = homes[i]!;
    const { x, y, color } = home;
    const ratio = surface.pixelRatio;
    home.dx = jolt.x(PLATES + i);
    home.dy = jolt.y(PLATES + i);
    const position = d.vec3f(x + home.dx * ratio, y + home.dy * ratio, 0);
    words.labels.patch({ [i]: { position, color } });
  };
  const place = () =>
    plates.write(
      drawn.map((each, i) => ({
        ...each,
        at: d.vec2f(each.at.x + jolt.x(i), each.at.y + jolt.y(i)),
      })),
    );
  const widthOf = (string: string, em: number) => {
    let wide = 0;
    for (const letter of string) wide += font.advance(font.glyphOf(letter.codePointAt(0)!)) ?? 0;
    return wide * em;
  };

  const block = (
    x: number,
    y: number,
    w: number,
    h: number,
    look: { fill?: d.v4f; line?: d.v4f; round?: number; stroke?: number; with?: Box },
  ) => {
    const { fill = NONE, line = NONE, round = 0, stroke = 1 } = look;
    jolt.place(drawn.length, scaled(look.with ?? [x, y, w, h]));
    drawn.push({
      at: d.vec2f(x * unit, y * unit),
      size: d.vec2f(w * unit, h * unit),
      fill,
      line,
      round: round * unit,
      stroke: Math.max(1, stroke * unit),
    });
  };
  const write = (
    string: string,
    x: number,
    y: number,
    em: number,
    color: d.v4f,
    { with: box, ...look }: Partial<Setting> & { with?: Box } = {},
  ) => {
    const i = labels++;
    const wide = widthOf(string, em);
    const left = look.align ? x - wide * (look.align === 'right' ? 1 : 0.5) : x;
    jolt.place(PLATES + i, scaled(box ?? [left, y, wide, em * 0.7]));
    const ratio = surface.pixelRatio;
    homes[i] = { x: x * unit * ratio, y: y * unit * ratio, color, dx: 0, dy: 0 };
    settle(i);
    const set = JSON.stringify([string, em, unit, look]);
    if (said[i] === set) return;
    said[i] = set;
    words.write(i, string, { em: em * unit, align: 'left', baseline: 'cap', ...look });
  };
  const tappable = (x: number, y: number, w: number, h: number, tap: Tap) =>
    taps.push({ x, y, w, h, tap });

  /** The rows of choices, from `x`, `y` down, `width` wide. */
  const controls = (
    choice: Choice,
    x: number,
    y: number,
    width: number,
    row: number,
    heading: boolean,
  ) => {
    const { garment, colour, size, fabric } = choice;
    const ways = COLOURS[garment];
    let at = y;
    const head = (label: string, value: string) => {
      if (!heading) return;
      write(label, x, at, 12.5, SOFT);
      write(value, x + width, at, 12.5, INK, { align: 'right' });
      at += 21;
    };
    head('Colour', ways[colour]!.name);
    ways.forEach((way, i) => {
      const left = x + i * 40;
      if (i === colour) {
        block(left - 4, at - 4, 36, 36, {
          line: INK,
          round: 18,
          stroke: 1.5,
          with: [left, at, 28, 28],
        });
      }
      const { x: r, y: g, z: b } = way.outer;
      block(left, at, 28, 28, { fill: d.vec4f(r, g, b, 1), round: 14 });
      tappable(left - 6, at - 6, 40, 40, { kind: 'colour', value: i });
    });
    at += 28 + row;

    head('Size', size);
    const sizes = keys(SIZES);
    const step = width / sizes.length;
    sizes.forEach((name, i) => {
      const chosen = name === size;
      const left = x + i * step;
      block(left, at, step - 5, 36, chosen ? { fill: INK, round: 3 } : { line: RULE, round: 3 });
      write(name, left + (step - 5) / 2, at + 18, 13, chosen ? WHITE : INK, {
        align: 'center',
        baseline: 'middle',
        with: [left, at, step - 5, 36],
      });
      tappable(left, at - 4, step, 44, { kind: 'size', value: name });
    });
    at += 36 + row;

    head('Fabric', '');
    const fabrics = keys(FABRICS);
    const span = width / fabrics.length;
    fabrics.forEach((name, i) => {
      const chosen = name === fabric;
      const left = x + i * span;
      const word = name[0]!.toUpperCase() + name.slice(1);
      const box = [left, at, widthOf(word, 17), 22] as const;
      write(word, left, at + 9, 17, chosen ? INK : SOFT, { baseline: 'middle', with: box });
      if (chosen) block(left, at + 22, box[2], 1.5, { fill: INK, with: box });
      tappable(left - 6, at - 10, span, 40, { kind: 'fabric', value: name });
    });
    return at + 24 + row;
  };

  const button = (
    x: number,
    y: number,
    width: number,
    bare: boolean,
    swell: number,
    mouth: readonly [number, number],
  ) => {
    const box = [x, y, width, 52] as const;
    // Gulps as a garment goes in
    const gulp = Math.sin(swell * Math.PI) * 5;
    page.button = [((x + mouth[0]) * unit) / across, ((y + mouth[1]) * unit) / down];
    block(x - gulp, y - gulp, width + gulp * 2, 52 + gulp * 2, {
      fill: INK,
      round: 3,
      with: box,
    });
    write(bare ? 'Taken off nobody' : 'Add to bag', x + width / 2, y + 26, 16, WHITE, {
      align: 'center',
      baseline: 'middle',
      with: box,
    });
    tappable(x, y, width, 52, { kind: 'bag' });
  };

  const tabs = (choice: Choice, right: number, y: number, gap: number, bag: number) => {
    let x = right;
    if (bag) {
      const holds = `Bag ${bag}`;
      write(holds, x, y, 16, INK, { align: 'right' });
      x -= widthOf(holds, 16) + gap;
    }
    const names = keys(STORY);
    for (let i = names.length - 1; i >= 0; i--) {
      const name = names[i]!;
      const chosen = name === choice.garment;
      const { tab } = STORY[name];
      const wide = widthOf(tab, 16);
      x -= wide;
      const box = [x, y, wide, 19] as const;
      write(tab, x, y, 16, chosen ? INK : SOFT, { with: box });
      if (chosen) block(x, y + 19, wide, 1.5, { fill: INK, with: box });
      tappable(x - 8, y - 14, wide + 14, 44, { kind: 'garment', value: name });
      x -= gap;
    }
  };

  const page = {
    /** The photograph, from 0 to 1 on the surface: left, top, right and bottom. */
    photo: d.vec4f(0, 0, 1, 1),
    /** Where the button takes garments in, from 0 to 1 on the surface. */
    button: [0.5, 0.5] as readonly [number, number],
    /** Whether the choices lie under the photograph. */
    tall: false,

    drawings: [
      passes.drawing({
        label: 'page plates',
        ...quads.each({ capacity: PLATES }, (row) => {
          'use gpu';
          const size = plate.$[row].size;
          const at = plate.$[row].at;
          return quads.moved(quads.anchored(d.vec2f(), size), d.vec2f(at.x, -at.y));
        }),
        blend: pipelines.blend.over,
        depthStencil: { depthWriteEnabled: false, depthCompare: 'always' },
        only: 'color',
        pixelOf: ({ local, size, row }) => {
          'use gpu';
          const look = Plate(plate.$[row]);
          const edge = sdRoundedBox2d(local, size / 2, std.min(look.round, size.y / 2));
          const line = std.saturate((edge + look.stroke) * passes.viewport.$.pixelRatio + 0.5);
          const color = std.mix(look.fill, look.line, line * std.sign(look.line.w));
          return d.vec4f(color.xyz * color.w, color.w) * quads.fill(edge);
        },
      }),
      words.drawing,
    ],

    /** Lays the page out for the surface's size and what is chosen. */
    lay(choice: Choice, bag: number, news: News | undefined, swell: number) {
      const ratio = surface.pixelRatio;
      const [w, h] = [surface.width / ratio, surface.height / ratio];
      const now = JSON.stringify([choice, bag, news, swell, w, h, ratio]);
      if (now === laid) return;
      laid = now;
      [across, down] = [w, h];
      taps = [];
      drawn = [];
      labels = 0;
      const { title, price } = STORY[choice.garment];
      const note = news ? NEWS[news] : SIZES[choice.size].note;
      const bare = news === 'bare';

      page.tall = w < h * 1.05;
      if (page.tall) {
        unit = Math.min(w / 390, h / 760);
        const [W, H] = [w / unit, h / unit];
        const m = 18;
        const foot = H - 292;
        page.photo = d.vec4f(m / W, 58 / H, 1 - m / W, foot / H);
        write('Maison Personne', m, 28, 17, INK, { tracking: -0.02 });
        tabs(choice, W - m, 29, 18, bag);
        write(title.replace('\n', ' '), m, foot + 20, 27, INK, { tracking: -0.03 });
        write(price, W - m, foot + 24, 17, INK, { align: 'right' });
        const next = controls(choice, m, foot + 58, W - m * 2, 16, false);
        button(m, next + 2, W - m * 2, bare, swell, [W / 2 - m, 3]);
        write(note, m, H - 18, 15, INK, { baseline: 'alphabetic' });
      } else {
        unit = Math.min(h / 800, w / 1060);
        const [W, H] = [w / unit, h / unit];
        const m = 40;
        const wide = Math.min(660, Math.max(470, W * 0.425));
        const left = W > 1500 ? (W - 1420) / 2 : m;
        const right = W - left;
        page.photo = d.vec4f(left / W, 76 / H, (left + wide) / W, 1 - m / H);
        write('Maison Personne', left, 34, 22, INK, { tracking: -0.025 });
        tabs(choice, right, 36, 30, bag);
        const column = Math.min(372, right - left - wide - 60);
        const x = right - column;
        title.split('\n').forEach((line, i) => {
          write(line, left + wide + 40, 88 + i * 88.3, 96, INK, { tracking: -0.045 });
        });
        write(price, x, 306, 24, INK, { tracking: -0.01 });
        write('Taxes included, model not.', x + column, 311, 12.5, SOFT, { align: 'right' });
        block(x, 344, column, 1, { fill: RULE });
        const next = controls(choice, x, 366, column, 27, true);
        button(x, next + 4, column, bare, swell, [3, 26]);
        write(note, x + column / 2, next + 82, 17, INK, { tracking: -0.01, align: 'center' });
      }
      for (let i = labels; i < said.length; i++) {
        words.write(i, '', { em: 1 });
        jolt.place(PLATES + i);
      }
      for (let i = drawn.length; i < PLATES; i++) jolt.place(i);
      said.length = labels;
      while (drawn.length < PLATES) {
        drawn.push({ at: NONE.xy, size: NONE.xy, fill: NONE, line: NONE, round: 0, stroke: 0 });
      }
      place();
    },

    /** A foot lands at `x`, `y`, in points. */
    land: jolt.land,
    /** The wearer goes by `x`, `y`, in points, at `vx` points a second. */
    pass: jolt.pass,
    /** Moves what was jolted on by `dt` seconds. */
    move(dt: number) {
      if (!jolt.move(dt)) return;
      place();
      for (let i = 0; i < labels; i++) {
        const { dx, dy } = homes[i]!;
        if (jolt.x(PLATES + i) !== dx || jolt.y(PLATES + i) !== dy) settle(i);
      }
    },

    /** What a point of the surface, from 0 to 1, would choose. */
    tapAt(x: number, y: number) {
      const px = (x * surface.width) / surface.pixelRatio / unit;
      const py = (y * surface.height) / surface.pixelRatio / unit;
      return taps.find((t) => px >= t.x && px <= t.x + t.w && py >= t.y && py <= t.y + t.h)?.tap;
    },
  };
  return page;
}

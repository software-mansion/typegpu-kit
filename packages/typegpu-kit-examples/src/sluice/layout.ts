// The settings page as a plan on the CPU: its rows, controls, labels and the channels between
// them, in page units from the slab's top left corner. Everything else is carved from this

import { text, type Font } from '@typegpu/kit';
import { d } from 'typegpu';

/** Cells the page is divided into, about, at any shape. */
const CELLS = 268_000;
/** Most cells a page takes, landscape or portrait. */
export const MOST = { columns: 656, rows: 784, cells: 276_000 };
/** Height between neighbouring rows, and of the lowest row above the table. */
export const DROP = 0.3;
/** How much of that drop a row makes on its own slope, so that rain runs off it. */
export const TILT = 0.06;
export const BASE = 0.95;
export const ROWS = 5;
/** Height of the header, over every row. */
export const TOP = BASE + DROP * ROWS;

export const TITLE = 'Settings';
/** Row kinds from top to bottom. */
export const LABELS = [
  'Background refresh',
  'Notifications',
  'Volume',
  'Appearance',
  'Airplane mode',
] as const;
/** The glaze of each row's tile and puck, in sRGB. */
export const GLAZES = [
  [0.12, 0.54, 0.87],
  [0.93, 0.27, 0.21],
  [0.93, 0.29, 0.52],
  [0.42, 0.32, 0.8],
  [0.05, 0.62, 0.46],
] as const;
export const [REFRESH, NOTIFICATIONS, VOLUME, APPEARANCE, AIRPLANE] = [0, 1, 2, 3, 4] as const;
const SIDES = ['Meadow', 'Orchard'] as const;
/** Openings along the volume trough, each a waterfall while the puck is past it. */
const NOTCHES = 8;

/** A carved channel, or with `hidden` a pipe under the stone. */
export const Channel = d.struct({
  a: d.vec2f,
  b: d.vec2f,
  half: d.f32,
  depth: d.f32,
  hidden: d.f32,
});
/** A carved trough or a raised plaque, with `depth` below 0. */
export const Trough = d.struct({ center: d.vec2f, half: d.vec2f, radius: d.f32, depth: d.f32 });
export const CHANNELS = 80;
/** Depths of the stream's bed, of its lips, of the channels to the words and of the pipes. */
const CHUTE = 0.22;
const LIP = 0.165;
const THIN = 0.25;
const PIPE = 0.27;
export const TROUGHS = 12;

/** Height of the terrace of row `k`, at its middle. */
export const terraceOf = (k: number) => BASE + DROP * (ROWS - 1 - k) + TILT / 2;

/** What the kernels and shaders read of the page. */
export const Page = d.struct({
  size: d.vec2f,
  grid: d.vec2u,
  /** Cells per page unit. */
  cells: d.f32,
  /** Where the first row starts, and the height of each. */
  header: d.f32,
  row: d.f32,
  /** The icon tiles: centre across, centre below their row's top, and half size. */
  icon: d.vec3f,
  /** Scale of the controls. */
  unit: d.f32,
  channels: d.u32,
  troughs: d.u32,
  /** The title's box, then each label's: left, right, top and bottom. */
  words: d.arrayOf(d.vec4f, ROWS + 1),
  /** Middle and half size of the button in the header. */
  plaque: d.vec4f,
  /** Where the stream comes over each row's lip. */
  lips: d.arrayOf(d.vec4f, ROWS),
  /** What each control takes of its row: left, right, middle and half height. */
  controls: d.arrayOf(d.vec4f, ROWS),
  /** Where the plane is parked. */
  stand: d.vec2f,
});

export type V2 = readonly [number, number];
type ChannelInput = d.InferInput<typeof Channel>;
type TroughInput = d.InferInput<typeof Trough>;

export interface Written {
  readonly text: string;
  readonly x: number;
  readonly y: number;
  readonly em: number;
  readonly align: 'left' | 'center';
  /** Cut into the stone, or standing on it. */
  readonly raised: boolean;
}

/** A paddle that shuts a toggle's lip: its middle and half its width. */
export interface Paddle {
  readonly at: V2;
  readonly half: number;
}

/** Where a control's puck travels. */
export interface Track {
  readonly from: V2;
  readonly to: V2;
  readonly radius: number;
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x));

/** Plans the page for a picture `aspect` wide by high. */
export function plan(aspect: number, font: Font) {
  // A wide page on a landscape screen, a tall one on a phone
  const wide = clamp((aspect - 0.5) / 1, 0, 1);
  const height = mix(13.5, 10, wide);
  const width = clamp(aspect * height * mix(0.96, 0.94, wide), 6.2, 15.4);
  const unit = Math.sqrt(width / 15);
  const em = clamp(width * 0.049, 0.34, 0.74);
  const header = mix(1.95, 2.1, wide);
  const row = (height - header - 0.32) / ROWS;

  /** A phone's page is longer, so its stream is wider for its size. */
  const stream = mix(1.25, 1, wide) * unit;
  const spine = 0.29 * stream;
  const thin = 0.16 * stream;
  /** Narrow sills at the lips hold the water back, so that a row fills before it spills. */
  const sill = 0.34 * stream;
  const channels: ChannelInput[] = [];
  const troughs: TroughInput[] = [];
  const texts: Written[] = [];
  const dig = (half: number, depth: number, ...points: V2[]) => {
    for (let i = 1; i < points.length; i++) {
      const [a, b] = [points[i - 1]!, points[i]!];
      channels.push({ a: d.vec2f(...a), b: d.vec2f(...b), half, depth, hidden: 0 });
    }
  };
  /** A pipe under the stone, which fills the letters it passes. */
  const pipe = (half: number, a: V2, b: V2) => {
    channels.push({ a: d.vec2f(...a), b: d.vec2f(...b), half, depth: PIPE, hidden: 1 });
  };

  const setter = text.typesetter(32);
  /** Cuts a label, with a pipe along its foot and one to each dot. Returns where it ends. */
  const carve = (label: string, x: number, y: number, size: number, tracking = 0) => {
    texts.push({ text: label, x, y, em: size, align: 'left', raised: false });
    const set = setter.set(font, label, {
      em: size,
      align: 'left',
      baseline: 'alphabetic',
      tracking,
    });
    const dotted = font.glyphOf('i'.codePointAt(0)!);
    for (let i = 0; i < set.count; i++) {
      if (set.glyphs[i] !== dotted) continue;
      const at = x + set.pens[i * 2]! + (font.advance(dotted) * size) / 2;
      pipe(0.045 * size, [at, y - 0.3 * size], [at, y - 0.68 * size]);
    }
    pipe(0.19 * size, [x + 0.1 * size, y - 0.1 * size], [x + set.width + thin, y - 0.1 * size]);
    boxes.push(
      d.vec4f(boxes.length > 0 ? left : x, x + set.width, y - 0.76 * size, y + 0.23 * size),
    );
    return x + set.width;
  };

  const tile = 0.62 * em;
  const left = 0.42 * unit + 0.1;
  const words = left + tile * 2 + 0.36 * em;
  const middle = row * 0.42;
  const toggle = { half: 0.96 * unit, radius: 0.44 * unit };
  const right = width - 0.5 * unit - toggle.half;
  const inlet = right - toggle.half + toggle.radius;
  const slide = { left: width - mix(3.55, 6.1, wide), right: width - 0.62 * unit };
  const segment = { half: mix(1.32, 2.3, wide), x: width - mix(1.95, 4.6, wide) };
  const drops = [inlet, inlet, slide.left + 0.2 * unit, segment.x, inlet];

  const topOf = (k: number) => header + k * row;
  const tracks: Track[] = [];
  const controls: d.v4f[] = [];
  const boxes: d.v4f[] = [];
  const paddles: Paddle[] = [];

  // The title is the reservoir
  const title = mix(1.08, 1.82, wide);
  const shore = header - 0.33 * title;
  const written = carve(TITLE, left - 0.02, shore, title);
  const gate = 0.29 * stream;
  const canal = shore - 0.02;
  dig(gate, 0.29, [written - 0.1, canal], [drops[0]!, canal], [drops[0]!, header - 0.08 - gate]);
  dig(gate, 0.19, [drops[0]!, header - 0.3], [drops[0]!, header + 0.05]);
  dig(gate, CHUTE, [drops[0]!, header + 0.05 + gate], [drops[0]!, header + middle]);

  // Short rows have no room for the whole label, nor for the plane beside its own
  const roomy = wide > 0.7;
  const plaque = {
    label: roomy ? 'Reset all settings' : 'Reset',
    x: width - mix(0.78, 2.35, wide),
    y: shore - mix(0.62, 0.44, wide) * title,
    half: [mix(0.5, roomy ? 1.85 : 1, wide), mix(0.21, 0.36, wide)] as V2,
  };
  troughs.push({
    center: d.vec2f(plaque.x, plaque.y),
    half: d.vec2f(...plaque.half),
    radius: plaque.half[1],
    depth: -0.075,
  });
  const small = mix(0.26, 0.39, wide);
  texts.push({
    text: plaque.label,
    x: plaque.x,
    y: plaque.y + 0.35 * small,
    em: small,
    align: 'center',
    raised: false,
  });

  for (let k = 0; k < ROWS; k++) {
    const top = topOf(k);
    const y = top + middle;
    const base = y + 0.36 * em;
    const low = top + row - 0.44;
    const x = drops[k]!;
    const next = k + 1 < ROWS ? drops[k + 1]! : width * 0.6;
    /** Where the stream runs into the word. */
    const end: V2 = [carve(LABELS[k]!, words, base, em) + thin * 0.75, base - 0.1 * em];
    // From the row above, over the lip and into the control
    if (k > 0) dig(sill, k === APPEARANCE ? 0.215 : LIP, [x, top - 0.2], [x, top + 0.05]);
    if (k > 0)
      dig(sill, CHUTE, [x, top + 0.05 + sill], [x, k === VOLUME ? y + 0.2 * unit - sill : y]);

    if (k === VOLUME) {
      // A weir: the trough stands higher than the gutter its notches fall into
      const gutter = y + mix(0.64, 0.54, wide) * unit;
      const radius = 0.21 * unit;
      const [from, to] = [slide.left + radius, slide.right - radius];
      troughs.push({
        center: d.vec2f((slide.left + slide.right) / 2, y),
        half: d.vec2f((slide.right - slide.left) / 2, radius),
        radius,
        depth: 0.17,
      });
      for (let n = 0; n < NOTCHES; n++) {
        const at = mix(from + 0.42 * unit, to - 0.32 * unit, n / (NOTCHES - 1));
        dig(0.085 * unit, 0.15, [at, y], [at, gutter - 0.1]);
      }
      dig(0.19 * stream, 0.28, [slide.right - 0.2, gutter], [slide.left, gutter]);
      dig(thin, 0.28, [slide.left, gutter], end);
      dig(sill, 0.19, [next, gutter], [next, top + row]);
      tracks.push({ from: [from, y], to: [to, y], radius: 0.29 * unit });
      controls.push(d.vec4f(slide.left, slide.right, y + 0.2 * unit, 0.5 * unit));
    } else if (k === APPEARANCE) {
      const radius = 0.36 * unit;
      const gap = 0.34 * unit;
      for (const side of [-1, 1]) {
        troughs.push({
          center: d.vec2f(x + (side * (segment.half + gap)) / 2, y),
          half: d.vec2f((segment.half - gap) / 2, radius),
          radius,
          depth: CHUTE,
        });
        texts.push({
          text: SIDES[side < 0 ? 0 : 1],
          x: x + side * (segment.half + gap) * (side < 0 ? 0.53 : 0.57),
          y: y + 0.15 * unit,
          em: mix(0.235, 0.43, wide),
          align: 'center',
          raised: true,
        });
      }
      dig(spine, CHUTE, [x - 0.6 * unit, y], [x + 0.6 * unit, y]);
      dig(thin, THIN, [x - segment.half + 0.1, y], end);
      const [near, far] = [x - segment.half, x + segment.half];
      dig(0.19 * stream, CHUTE, [mix(near, x, 0.38), y], [mix(near, x, 0.45), low], [next, low]);
      dig(sill, LIP, [next, low], [next, top + row]);
      dig(0.19 * stream, CHUTE, [far - 0.1, y], [next + 0.25 * unit, y + 0.05], [next, low]);
      const swing = 0.24 * unit;
      tracks.push({ from: [x - swing, y], to: [x + swing, y], radius: 0.24 * unit });
      controls.push(d.vec4f(near, far, y, radius));
    } else {
      paddles[k] = { at: [x, top], half: (k === 0 ? gate : sill) + 0.1 };
      troughs.push({
        center: d.vec2f(right, y),
        half: d.vec2f(toggle.half, toggle.radius),
        radius: toggle.radius,
        depth: CHUTE,
      });
      dig(thin, THIN, [right - toggle.half + 0.1, y], end);
      if (next === x) {
        dig(spine, CHUTE, [x, y], [x, low]);
      } else {
        dig(spine, CHUTE, [x, y], [x - 0.1, low], [next, low]);
      }
      dig(sill, LIP, [next, low], [next, top + row]);
      const reach = toggle.half - toggle.radius;
      tracks.push({
        from: [right - reach, y],
        to: [right + reach, y],
        radius: toggle.radius,
      });
      controls.push(d.vec4f(right - toggle.half, right + toggle.half, y, toggle.radius));
    }
  }
  // Kerbs along the lips where a full row would run over beside its sill
  const kerb = (from: number, to: number, y: number, rise: number) => {
    troughs.push({
      center: d.vec2f((from + to) / 2, y),
      half: d.vec2f((to - from) / 2, 0.05),
      radius: 0.045,
      depth: -rise,
    });
  };
  kerb(drops[VOLUME]! + sill + 0.12, right + toggle.half, topOf(VOLUME) - 0.075, 0.12);
  kerb(segment.x - segment.half, inlet - sill - 0.12, topOf(AIRPLANE) - 0.075, 0.08);
  // The last pond, and the way off the page
  const pond = { x: width * 0.6 - 0.1, y: height - 0.62, half: [1.05 * unit, 0.27] as V2 };
  troughs.push({
    center: d.vec2f(pond.x, pond.y),
    half: d.vec2f(...pond.half),
    radius: 0.26,
    depth: CHUTE + 0.02,
  });
  dig(sill, 0.095, [pond.x + 0.1, pond.y + 0.1], [pond.x + 0.1, height + 0.4]);
  kerb(pond.x + 0.1 + sill + 0.12, right + toggle.half, height - 0.1, 0.06);

  /** Where the plane is parked: right of its label, or below it. */
  const stand: V2 = roomy
    ? [words + 8.6 * em, topOf(AIRPLANE) + middle]
    : [width * 0.3, height - 0.34];
  /** Where the frog waits for the water, by its plane. */
  const wait: V2 = roomy ? [pond.x - 1.75 * unit, height - 0.24] : [stand[0] - 0.95, height - 0.45];
  /** Columns and rows of cells. */
  const cells = Math.sqrt(CELLS / (width * height));
  const grid = [Math.ceil(width * cells), Math.ceil(height * cells)] as const;
  const page: d.InferInput<typeof Page> = {
    size: d.vec2f(width, height),
    grid: d.vec2u(...grid),
    cells,
    header,
    row,
    icon: d.vec3f(left + tile, middle, tile),
    unit,
    channels: channels.length,
    troughs: troughs.length,
    words: boxes,
    plaque: d.vec4f(plaque.x, plaque.y, ...plaque.half),
    lips: drops.map((x, k) => d.vec4f(x, topOf(k), 0, 0)),
    controls,
    stand: d.vec2f(...stand),
  };
  return {
    width,
    height,
    stand,
    wait,
    grid,
    cells,
    header,
    row,
    unit,
    em,
    page,
    channels,
    troughs,
    texts,
    tracks,
    controls,
    paddles,
    plaque,
    pond,
    topOf,
    middle,
    drops,
    wide,
  };
}

export type Plan = ReturnType<typeof plan>;

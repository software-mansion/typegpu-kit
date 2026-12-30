import * as sdf from '@typegpu/sdf';
import { mipmaps, passes, pipelines, targets, text, type Font, type Frame } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { COUNT, DAYS, FIRST, GRID, MEETINGS, PAGE, slotOf, timesOf } from './week.ts';

/** Pixels a day column is wide in print. */
const DENSITY = 320;
const SHEET = { width: PAGE.width * DENSITY, height: PAGE.depth * DENSITY };
/** The board behind the week, in day columns. */
export const BOARD = { width: 8.6, height: 1.3 } as const;
const BANNER = { width: BOARD.width * DENSITY, height: BOARD.height * DENSITY };
const LEVELS = 7;

/** What a meeting's print is set in: its size, margin and leading in day columns. */
const TITLE = { em: 0.128, small: 0.09, margin: 0.085, leading: 1.08 };

const DARK = [0.03, 0.035, 0.06, 1] as const;
const GREY = [0.2, 0.22, 0.3, 1] as const;
const FAINT = [0.42, 0.44, 0.52, 1] as const;
const WHITE = [1, 1, 1, 1] as const;

/** The week's moods, as the board's pill shows them, and the pill's colour. */
export const MOODS = {
  booked: { text: 'Fully booked', color: [0.75, 0.05, 0.03] },
  damp: { text: 'Light drizzle', color: [0.1, 0.16, 0.42] },
  afloat: { text: 'Everything is up in the air', color: [0.05, 0.22, 0.62] },
  check: { text: 'Rain check', color: [0.0, 0.42, 0.34] },
  cancelled: { text: 'Sync cancelled!', color: [0.36, 0.05, 0.52] },
  back: { text: 'Next week: fully booked', color: [0.75, 0.05, 0.03] },
} as const;
export type Mood = keyof typeof MOODS;

const MONTHS = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
] as const;

const PILL = { right: BOARD.width - 0.3, middle: 0.36, half: 0.19, em: 0.21, pad: 0.24 };

const px = (x: number, z: number) =>
  [(x + PAGE.width / 2) * DENSITY, (z + PAGE.depth / 2) * DENSITY, 0.5] as [number, number, number];

const Pill = d.struct({ color: d.vec3f, half: d.f32 });

/**
 * What is printed on the page, the meetings and the board. The sheet covers the page: red holds
 * the page's own print and green each meeting's, where it stands in the week.
 */
export function createPrint(root: TgpuRoot, font: Font) {
  const sheets = targets.create(root, SHEET, {
    ink: { format: 'rgba8unorm', sampled: true, mips: LEVELS },
  });
  const labels = text.create(root, font, {
    capacity: COUNT * 2 + GRID.hours + 1,
    length: 32,
    place: text.screen,
  });
  const sheet = passes.create(root, { color: sheets.ink });
  sheet.add(labels.drawing);
  const sheetMips = mipmaps.create(root, sheets.ink, { combine: mipmaps.mean });

  const measure = text.typesetter(32);
  MEETINGS.forEach((meeting, i) => {
    const { x, z, halfX, halfZ } = slotOf(meeting);
    const big = (meeting.days ?? 1) > 1 ? 1.75 : 1;
    const left = x - halfX + TITLE.margin * big;
    const top = z - halfZ + TITLE.margin * big;
    const lines = meeting.title.split('\n').length;
    const style = { leading: TITLE.leading, tracking: -0.01 };
    measure.set(font, meeting.title, { em: TITLE.em * big, ...style });
    // Set smaller where its block is narrower than its title
    const room = (halfX - TITLE.margin * big) * 2;
    const em = TITLE.em * big * Math.min(meeting.loud ? 1.4 : 1, room / measure.width);
    labels.write(i * 2, meeting.title, {
      em: em * DENSITY,
      align: 'left',
      baseline: 'cap',
      ...style,
    });
    labels.write(i * 2 + 1, meeting.loud ? '' : timesOf(meeting), {
      em: TITLE.small * DENSITY * big,
      align: 'left',
      baseline: 'cap',
    });
    const below = top + em * TITLE.leading * lines + 0.015 * big;
    labels.labels.patch({
      [i * 2]: { position: px(left, top), color: [0, 1, 0, 1] },
      [i * 2 + 1]: { position: px(left, below), color: [0, 0.82, 0, 1] },
    });
  });
  for (let hour = 0; hour < GRID.hours; hour++) {
    const row = COUNT * 2 + hour;
    labels.write(row, `${GRID.from + hour}:00`, { em: 0.14 * DENSITY, align: 'right' });
    labels.labels.patch({
      [row]: {
        position: px(GRID.left - 0.1, GRID.top + hour * GRID.hour + 0.012),
        color: [1, 0, 0, 1],
      },
    });
  }

  const banners = targets.create(root, BANNER, {
    ink: { format: 'rgba8unorm-srgb', sampled: true, mips: LEVELS },
  });
  const signs = text.create(root, font, {
    capacity: 4 + DAYS.length * 2,
    length: 32,
    place: text.screen,
  });
  const pill = root.createUniform(Pill);
  const banner = passes.create(root, { color: banners.ink, clearColor: [0.93, 0.93, 0.95, 1] });
  banner.add(
    passes.drawing({
      ...passes.fullScreen,
      label: 'status pill',
      blend: pipelines.blend.over,
      pixelOf: ({ uv }) => {
        'use gpu';
        const at = uv * d.vec2f(BOARD.width, BOARD.height);
        const middle = d.vec2f(PILL.right - pill.$.half, PILL.middle);
        const edge = sdf.sdRoundedBox2d(at - middle, d.vec2f(pill.$.half, PILL.half), PILL.half);
        const inside = std.saturate(0.5 - edge * DENSITY);
        return d.vec4f(pill.$.color * inside, inside);
      },
    }),
    signs.drawing,
  );
  const bannerMips = mipmaps.create(root, banners.ink, { combine: mipmaps.mean });

  const sign = (
    row: number,
    words: string,
    x: number,
    y: number,
    em: number,
    color: readonly [number, number, number, number],
    align: 'left' | 'center' | 'right' = 'left',
    baseline: 'middle' | 'alphabetic' = 'alphabetic',
  ) => {
    signs.write(row, words, { em: em * DENSITY, align, baseline, tracking: -0.01 });
    signs.labels.patch({
      [row]: { position: [x * DENSITY, y * DENSITY, 0.5], color: [...color] },
    });
  };
  const inset = (BOARD.width - PAGE.width) / 2 + PAGE.width / 2;
  const middleOf = (day: number) => inset + GRID.left + day + 0.5;
  DAYS.forEach((day, i) => {
    sign(2 + i * 2, day, middleOf(i) - 0.03, 1.1, 0.165, i > 4 ? FAINT : GREY, 'right');
  });

  /** Writes the month, the week's number and its dates, `later` weeks after the first. */
  const signWeek = (later: number) => {
    const dayOf = (i: number) => new Date(Date.UTC(2026, 2, FIRST.day + later * 7 + i));
    const month = MONTHS[dayOf(0).getUTCMonth()]!;
    measure.set(font, month, { em: 0.42 });
    sign(0, month, 0.3, 0.5, 0.42, DARK);
    sign(1, `week ${((FIRST.week + later - 1) % 52) + 1}`, 0.52 + measure.width, 0.5, 0.24, FAINT);
    DAYS.forEach((_, i) => {
      const date = String(dayOf(i).getUTCDate());
      sign(3 + i * 2, date, middleOf(i) + 0.04, 1.1, 0.27, i > 4 ? FAINT : DARK);
    });
  };
  let week = -1;
  let shown: Mood | undefined;
  let printed = false;
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 8,
  });

  return {
    sheet: sheets.ink,
    banner: banners.ink,
    smooth,
    /** Prints what has changed: everything at first, then the board as the mood or the week turns. */
    record(frame: Frame, mood: Mood, later: number) {
      if (!printed) {
        sheet.record(frame);
        sheetMips.record(frame);
        printed = true;
      }
      if (mood === shown && later === week) return;
      if (later !== week) signWeek(later);
      week = later;
      shown = mood;
      const { text: words, color } = MOODS[mood];
      measure.set(font, words, { em: PILL.em });
      const half = measure.width / 2 + PILL.pad;
      pill.write({ color: d.vec3f(color[0], color[1], color[2]), half });
      sign(
        2 + DAYS.length * 2,
        words,
        PILL.right - half,
        PILL.middle + 0.005,
        PILL.em,
        WHITE,
        'center',
        'middle',
      );
      banner.record(frame);
      bannerMips.record(frame);
    },
  };
}

export type Print = ReturnType<typeof createPrint>;

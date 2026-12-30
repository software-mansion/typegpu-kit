import type { Surface } from '@typegpu/kit';
import { d } from 'typegpu';

// The page is laid out in points, the same number of them in a picture of any shape

/** Points on a page at 100%, 880 by 550: a budget large enough to read on a phone. */
const AREA = 880 * 550;
/** The smallest page that shows a month, the totals and the fewest lines, whatever the zoom. */
const LEAST = { width: 372, height: 310 };

/** A character's slot in the sheet, in points: figures and the creature share these slots. */
export const PITCH = 8;
export const ROW = 18;
/** The row numbers' width, and the column letters' height. */
export const GUTTER = 40;
export const LETTERS = 20;
/** The heights of the menu, the formula bar and the tabs. */
export const MENU = 30;
export const FORMULA = 26;
export const TABS = 25;
/** Where the first cell's top left corner is. */
export const LEFT = GUTTER;
export const TOP = MENU + FORMULA + LETTERS;

/** Regions measured across and down in each character's slot. */
export const REGIONS = { x: 3, y: 4 };
/** Texels of the creature's picture across and down a slot, two by three to a region. */
export const TEXELS = { x: 6, y: 12 };
/** Most slots a page shows. */
export const SLOTS = 1 << 14;
/** Most slots across a page. */
export const ACROSS = 512;
/** Cells across and down that may have a fill. */
export const FILLED = 64;

/** The page as shaders read it. */
export const Page = d.struct({
  /** Width and height in points. */
  size: d.vec2f,
  /** Slots across and down. */
  slots: d.vec2u,
  seconds: d.f32,
  /** Seconds since the last frame. */
  gap: d.f32,
  /** How far the sheet bends, 1 as directed. */
  relief: d.f32,
  /** 1 to match by shape, 0 by brightness alone. */
  shape: d.f32,
  /** 1 to show the picture the glyphs are matched to. */
  source: d.f32,
});

/** The page's size in points for a surface: the same area in every shape, less as it zooms in. */
export function pageOf(surface: Pick<Surface, 'width' | 'height'>, zoom: number) {
  const { width, height } = surface;
  const pixels = Math.min(
    Math.sqrt((width * height) / AREA) * zoom,
    width / LEAST.width,
    height / LEAST.height,
  );
  const page = { width: width / pixels, height: height / pixels };
  const across = Math.ceil((page.width - LEFT) / PITCH);
  const down = Math.ceil((page.height - TOP - TABS) / ROW);
  return { ...page, across: Math.max(8, across), down: Math.max(4, down) };
}

export type PageSize = ReturnType<typeof pageOf>;

import type { Surface } from '@typegpu/kit';
import { d } from 'typegpu';

// The page is laid out in points, 1280 by 800 of them in a picture of that shape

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

/** Slots measured across and down in each character's slot. */
export const REGIONS = { x: 3, y: 4 };
/** Texels of the creature's picture across and down a slot, two by three to a region. */
export const TEXELS = { x: 6, y: 12 };
/** Most slots a page shows. */
export const SLOTS = 1 << 14;
/** Most columns that begin on a page, one a slot at worst. */
export const EDGES = 512;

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
  const pixels = Math.sqrt((width * height) / (1280 * 800)) * zoom;
  const page = { width: width / pixels, height: height / pixels };
  const across = Math.ceil((page.width - LEFT) / PITCH);
  const down = Math.ceil((page.height - TOP - TABS) / ROW);
  return { ...page, across: Math.max(8, across), down: Math.max(4, down) };
}

export type PageSize = ReturnType<typeof pageOf>;

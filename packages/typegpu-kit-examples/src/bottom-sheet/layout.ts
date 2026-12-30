// Where everything stands. A unit is about 90 points of a 1280 × 800 picture: x to the right, y up
// from the lower edge of the picture, z out of the phone's screen, which lies at z = 0.

import { srgbToLinear } from '@typegpu/color';
import { d } from 'typegpu';

export type Vec3 = [number, number, number];

const paint = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r / 255, g / 255, b / 255));

/** Linear colours. */
export const PAINT = {
  wall: paint(255, 176, 112),
  shell: paint(38, 30, 92),
  screen: paint(84, 104, 244),
  cotton: paint(250, 248, 243),
  thread: paint(214, 26, 34),
  butter: paint(255, 196, 48),
  ink: paint(30, 22, 78),
  coral: paint(240, 74, 62),
  cream: paint(255, 240, 220),
  grass: paint(72, 176, 96),
  pine: paint(24, 112, 84),
};

/** The phone's half width, corner radius and thickness, and the border round its screen. */
export const PHONE = { half: 3.72, corner: 0.85, thick: 0.8, border: 0.24 };
/** How far the wall stands behind the phone's screen. */
export const WALL = -1.25;

/**
 * The sheet's grid. Its material coordinates run across it, 0 at the middle, and up it, 0 at the
 * fold a bottom sheet hangs from: negative down its printed front, positive over the fold and down
 * the back, where nobody sees the eyes.
 */
export const SHEET = {
  columns: 160,
  rows: 184,
  /** Rest distance between neighbours. */
  gap: 0.0425,
  /** Material height of the lower hem of the front. */
  low: -2.95,
};
export const POINTS = SHEET.columns * SHEET.rows;
/** The grid the sheet is drawn with, a point between every two the solver moves. */
export const DRAWN = { columns: SHEET.columns * 2 - 1, rows: SHEET.rows * 2 - 1 };
/** Half the sheet's width. */
export const SIDE = ((SHEET.columns - 1) * SHEET.gap) / 2;
/** Material height of the hem at the back. */
export const HIGH = SHEET.low + (SHEET.rows - 1) * SHEET.gap;

/** Material places of the face: the handle that is its mouth, its eyes, and the top of its head. */
export const FACE = { mouth: -0.36, eyes: 0.24, apart: 0.37, crown: 1.36 };

/** Radius of the head under the sheet. */
export const HEAD = 0.92;

/** Heights of the fold: at rest, and where a bottom sheet should stop. */
export const RAIL = { rest: 2.5, stop: 3.4, z: 2.35 };

/** The lines embroidered on the front, by material height. */
export const MENU = [
  { text: 'Extra pillow', y: -1.02 },
  { text: 'Late checkout', y: -1.67 },
  { text: 'Breakfast in bed', y: -2.32 },
];

/** The little house, by its place's x and z, and half sizes in its own space, whose ground is y 0. */
export const HOUSE = {
  x: 2.2,
  z: 1.35,
  /** Half width and half depth of the walls, and their height. */
  walls: [0.92, 0.55, 1.15] as Vec3,
  /** The roof's half width and half depth at the eaves, its foot, and its rise. */
  roof: [1.16, 0.8, 1.08] as Vec3,
  rise: 0.95,
  /** Where its two windows are, off the middle and up. */
  pane: { x: 0.55, y: 0.62 },
  chimney: { x: 0.5, z: -0.05, half: 0.17, top: 2.28 },
};

/** The picture's height in units, and what follows from it. */
export interface Stage {
  readonly height: number;
  readonly width: number;
  /** Height of the phone's upper edge. */
  readonly top: number;
  /** Height of the ground under the house. */
  readonly ground: number;
}

/** Fits the phone to a picture's proportions: cropped by its lower edge, wholly in view across. */
export function stageOf(size: { readonly width: number; readonly height: number }): Stage {
  const aspect = size.width / Math.max(size.height, 1);
  const height = Math.max(8.3, 8.1 / aspect);
  const ground = Math.min(height * 0.5, 7.9);
  return { height, width: height * aspect, top: height - 0.45, ground };
}

/** The middle of the roof's ridge. */
export const roofOf = ({ ground }: Stage): Vec3 => [
  HOUSE.x,
  ground + HOUSE.roof[2] + HOUSE.rise,
  HOUSE.z,
];

import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

/**
 * The home screen's plan. The screen's area is 1 at any aspect ratio, so the dots stay as crowded
 * and as large on a phone as on a desktop. The middle is (0, 0), and y points down.
 */

/** An app, the badge it starts with, and its icon's two background colours in sRGB. */
export interface App {
  readonly name: string;
  readonly unread: number;
  readonly top: number;
  readonly bottom: number;
}

/** The apps in reading order. The middle one, `POST`, is the middle of the grid either way round. */
export const APPS: readonly App[] = [
  { name: 'Lens', unread: 0, top: 0x4a5661, bottom: 0x262e37 },
  { name: 'Days', unread: 0, top: 0xffffff, bottom: 0xe9e6df },
  { name: 'Sky', unread: 0, top: 0x9fc7d8, bottom: 0x5f98b2 },
  { name: 'Notes', unread: 1, top: 0xfffaf0, bottom: 0xf0e4cc },
  { name: 'Clock', unread: 0, top: 0x39434e, bottom: 0x1c232b },
  { name: 'Chats', unread: 3, top: 0x4f7f78, bottom: 0x2c5650 },
  { name: 'Atlas', unread: 0, top: 0xf2efe6, bottom: 0xd9dccf },
  { name: 'Post', unread: 4812, top: 0xffffff, bottom: 0xdfe6ea },
  { name: 'Purse', unread: 0, top: 0xe2b877, bottom: 0xb98440 },
  { name: 'Tunes', unread: 0, top: 0x5b5a72, bottom: 0x343349 },
  { name: 'Garden', unread: 0, top: 0xe9efe2, bottom: 0xc6d4bb },
  { name: 'Stuff', unread: 0, top: 0xffffff, bottom: 0xffffff },
  { name: 'Clips', unread: 0, top: 0x33404d, bottom: 0x18212b },
  { name: 'Talk', unread: 12, top: 0xf4f6f6, bottom: 0xd3dde0 },
  { name: 'Sums', unread: 0, top: 0xd9d3c8, bottom: 0xb4ab9c },
];
/** The app whose badge bursts, and the folder, which dots may enter. */
export const POST = 7;
export const FOLDER = 11;
/** Every unread thing on the phone, a dot each. */
export const DOTS = APPS.reduce((sum, { unread }) => sum + unread, 0);

/** A dot's radius. */
export const BEAD = 0.0039;
/** Half the room dots leave round a badge. */
const BADGE = d.vec2f(0.034, 0.019);
/** An icon's side as a share of its cell, and its corner radius as a share of its side. */
const ICON = 0.53;
const ROUND = 0.235;
/** Room above the icons for the status bar, and below for the button. */
const ABOVE = 0.052;
const BELOW = 0.098;
/** An icon's middle over its cell's, to leave room for the name. */
const LIFT = 0.012;
/** Half the button's size. */
const BUTTON = d.vec2f(0.135, 0.0255);

export const Board = d.struct({
  /** Half the screen's width and height. */
  half: d.vec2f,
  /** The size of a cell, and the first cell's corner. */
  cell: d.vec2f,
  corner: d.vec2f,
  columns: d.u32,
  rows: d.u32,
  /** Half an icon's side. */
  icon: d.f32,
  /** The button's middle. */
  button: d.vec2f,
});

/** Lays the board out for a screen of `width` by `height` pixels. */
export function planOf(width: number, height: number) {
  const aspect = width / height;
  const half = d.vec2f(Math.sqrt(aspect) / 2, 0.5 / Math.sqrt(aspect));
  const [columns, rows] = aspect > 1 ? [5, 3] : [3, 5];
  // Cells stay near square, so an ultrawide screen gathers its icons in the middle
  const tall = (2 * half.y - ABOVE - BELOW) / rows;
  const cell = d.vec2f(Math.min((2 * half.x) / columns, tall * 1.5), tall);
  const corner = d.vec2f((-columns * cell.x) / 2, -half.y + ABOVE);
  const icon = (Math.min(cell.x, cell.y) * ICON) / 2;
  const button = d.vec2f(0, half.y - BELOW * 0.48);
  return { half, cell, corner, columns, rows, icon, button };
}
export type BoardPlan = ReturnType<typeof planOf>;

/** The middle of an app's icon. */
export function iconOf(plan: BoardPlan, app: number) {
  const { cell, corner, columns } = plan;
  return d.vec2f(
    corner.x + ((app % columns) + 0.5) * cell.x,
    corner.y + (Math.floor(app / columns) + 0.5) * cell.y - LIFT,
  );
}

/** The middle of an app's badge, on its icon's upper right corner. */
export function badgeOf(plan: BoardPlan, app: number) {
  const at = iconOf(plan, app);
  return d.vec2f(at.x + plan.icon * 0.86, at.y - plan.icon * 0.86);
}

/** The board as shaders read it. */
export function createBoard(root: TgpuRoot, plan: BoardPlan) {
  const board = root.createUniform(Board, plan);

  /** The app whose land `point` is in: its cell, or the nearest one. */
  const appAt = (point: d.v2f) => {
    'use gpu';
    const last = d.vec2f(d.f32(board.$.columns), d.f32(board.$.rows)) - 1;
    const cell = std.clamp(std.floor((point - board.$.corner) / board.$.cell), d.vec2f(), last);
    return d.u32(cell.y) * board.$.columns + d.u32(cell.x);
  };

  const iconAt = tgpu.fn(
    [d.u32],
    d.vec2f,
  )((app) => {
    'use gpu';
    const column = d.f32(app % board.$.columns);
    const row = d.f32(std.intdiv(app, board.$.columns));
    const middle = (d.vec2f(column, row) + 0.5) * board.$.cell;
    return board.$.corner + middle - d.vec2f(0, LIFT);
  });

  const badgeAt = tgpu.fn(
    [d.u32],
    d.vec2f,
  )((app) => {
    'use gpu';
    return iconAt(app) + d.vec2f(0.86, -0.86) * board.$.icon;
  });

  /** Signed distance from `point`, seen from an icon's middle, to the icon's edge. */
  const iconEdge = (point: d.v2f) => {
    'use gpu';
    return sdRoundedBox2d(point, d.vec2f(board.$.icon), board.$.icon * 2 * ROUND);
  };

  /** Signed distance to the button's edge. */
  const buttonEdge = (point: d.v2f) => {
    'use gpu';
    return sdRoundedBox2d(point - board.$.button, BUTTON, BUTTON.y);
  };

  /** Signed distance to the nearest thing dots go round: an icon but the folder, or the button. */
  const solid = (point: d.v2f) => {
    'use gpu';
    const app = appAt(point);
    let edge = iconEdge(point - iconAt(app));
    if (app === FOLDER) edge = 1;
    edge = std.min(edge, sdRoundedBox2d(point - badgeAt(app), BADGE, BADGE.y));
    return std.min(edge, buttonEdge(point));
  };

  /** The clip position of a point on the board. */
  const toClip = (point: d.v2f) => {
    'use gpu';
    return d.vec4f((point / board.$.half) * d.vec2f(1, -1), 0, 1);
  };

  return { board, appAt, iconAt, badgeAt, iconEdge, buttonEdge, solid, toClip };
}
export type BoardGpu = ReturnType<typeof createBoard>;

/** Whether a tap at a point on the board hits the button, or the app whose icon it hits. */
export function hitOf(plan: BoardPlan, point: d.v2f): 'button' | number | undefined {
  const { button, icon } = plan;
  if (Math.abs(point.x - button.x) < BUTTON.x && Math.abs(point.y - button.y) < BUTTON.y * 1.3) {
    return 'button';
  }
  for (let app = 0; app < APPS.length; app++) {
    const at = iconOf(plan, app);
    if (Math.max(Math.abs(point.x - at.x), Math.abs(point.y - at.y)) < icon * 1.08) return app;
  }
  return undefined;
}

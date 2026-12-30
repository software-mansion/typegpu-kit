import { srgbToLinear } from '@typegpu/color';
import { cameras, passes } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { CELLS } from './files.ts';
import {
  BUTTON_TALL,
  BUTTON_Y,
  BUTTONS,
  cellAt,
  COLUMNS,
  FOOT,
  HEAD,
  PITCH,
  ROWS,
  WINDOW,
} from './layout.ts';
import { skyOf, SUN, SUNLIGHT } from './light.ts';
import { Corner, EDGE, FRONT, rounded, slab } from './shapes.ts';

const rgb = (code: number) =>
  srgbToLinear(d.vec3f((code >> 16) / 255, ((code >> 8) & 255) / 255, (code & 255) / 255));
const PAGE = rgb(0xfdf6ea);
const BAR = rgb(0xf1e4d0);
const LINE = rgb(0xd9c7ad);
const CHOSEN = rgb(0x9cc4f2);
const PLAIN = rgb(0xffffff);
const RED = rgb(0xf4401f);
const DUST = rgb(0xc9b89f);

/** What the window shows: buttons held down, a file over it, and each cell's file and choice. */
export const Shown = d.struct({
  /** Press of each button, 0 to 1, and how much the second one offers to undo. */
  all: d.f32,
  bin: d.f32,
  undo: d.f32,
  /** Glow along its edge, while a file is carried back. */
  welcome: d.f32,
  /** For each cell: how chosen it is, and how present its file. */
  cells: d.arrayOf(d.vec4f, CELLS),
});

const Panel = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  local: d.vec2f,
  face: d.u32,
});

const cover = (distance: number, blur: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / blur);
};

/** The window's frame and face; its files and words are drawn over it. */
export function createWindow(root: TgpuRoot) {
  const w = WINDOW.width / 2;
  const h = WINDOW.height / 2;
  const corners = slab(rounded(-w, -h, w, h, WINDOW.radius, 9), -0.4, 0);
  const mesh = root.createReadonly(d.arrayOf(Corner, corners.length), corners);
  const desk = root.createUniform(Shown);
  const first = cellAt(0);

  const drawing = passes.drawing({
    label: 'window',
    Vertex: Panel,
    interpolate: { face: 'flat' },
    draw: (pass) => pass.draw(corners.length),
    at: (vertexIndex) => {
      'use gpu';
      const corner = Corner(mesh.$[vertexIndex]);
      const world = corner.at + d.vec3f(WINDOW.x, WINDOW.y, WINDOW.z);
      return Panel({
        position: cameras.toClip(world),
        world,
        normal: corner.normal,
        local: corner.at.xy,
        face: corner.face,
      });
    },
    pixelOf: ({ world, normal, local, face }) => {
      'use gpu';
      const blur = std.max(std.length(std.fwidth(local)), 0.004);
      const eye = cameras.current.$.position;
      if (face !== FRONT) {
        const lit = std.saturate(std.dot(std.normalize(normal), SUN));
        const base = std.select(d.f32(0.5), 0.8, face === EDGE);
        return d.vec4f(BAR * base * (d.vec3f(0.55, 0.55, 0.65) + SUNLIGHT * lit * 0.6), 1);
      }
      let color = d.vec3f(PAGE);
      color = std.mix(color, BAR, cover(h - HEAD - local.y, blur));
      color = std.mix(color, BAR, cover(local.y + h - FOOT, blur));
      color = std.mix(color, LINE, cover(std.abs(local.y - h + HEAD) - 0.025, blur));
      color = std.mix(color, LINE, cover(std.abs(local.y + h - FOOT) - 0.025, blur));

      // Chosen cells, and the shadows files throw on the page behind them
      const grid = d.vec2f(
        (local.x - (first[0] - WINDOW.x)) / PITCH.x + 0.5,
        -(local.y - (first[1] - WINDOW.y)) / PITCH.y + 0.5,
      );
      const cell = std.floor(grid);
      if (cell.x >= 0 && cell.x < COLUMNS && cell.y >= 0 && cell.y < ROWS) {
        const state = desk.$.cells[d.u32(cell.y) * COLUMNS + d.u32(cell.x)];
        const p = (std.fract(grid) - 0.5) * d.vec2f(PITCH.x, -PITCH.y);
        const box = sdRoundedBox2d(p + d.vec2f(0, 0.22), d.vec2f(1.42, 1.02), 0.24);
        color = std.mix(color, CHOSEN, cover(box, blur) * state.x * 0.75);
        const shadow = sdRoundedBox2d(p + d.vec2f(0.1, 0.12), d.vec2f(0.5, 0.5), 0.2);
        color *= 1 - 0.3 * std.smoothstep(0.34, -0.12, shadow) * state.y;
        // An empty cell keeps the outline of what was in it
        const ghost = sdRoundedBox2d(p, d.vec2f(0.55, 0.6), 0.16);
        const dash = std.step(0.5, std.fract((p.x + p.y) * 2.6));
        color = std.mix(
          color,
          DUST,
          cover(std.abs(ghost) - 0.022, blur) * dash * (1 - state.y) * 0.75,
        );
      }

      // The list goes on below the cells
      const bar = sdRoundedBox2d(
        local - d.vec2f(w - 0.17, (FOOT - HEAD) / 2 + 2.1),
        d.vec2f(0.07, 2.3),
        0.07,
      );
      color = std.mix(color, DUST, cover(bar, blur) * 0.8);

      // Buttons, which sink as they are pressed
      const all = d.vec2f(
        local.x - (BUTTONS.all[0] + BUTTONS.all[1]) / 2,
        local.y - BUTTON_Y + desk.$.all * 0.05,
      );
      const allBox = sdRoundedBox2d(
        all,
        d.vec2f((BUTTONS.all[1] - BUTTONS.all[0]) / 2 - desk.$.all * 0.05, BUTTON_TALL / 2),
        0.3,
      );
      color *=
        1 -
        0.22 *
          std.smoothstep(
            0.16,
            -0.05,
            sdRoundedBox2d(
              all + d.vec2f(0, 0.07),
              d.vec2f((BUTTONS.all[1] - BUTTONS.all[0]) / 2, BUTTON_TALL / 2),
              0.3,
            ),
          ) *
          (1 - desk.$.all);
      color = std.mix(color, std.mix(PLAIN, CHOSEN, desk.$.all), cover(allBox, blur));
      const bin = d.vec2f(
        local.x - (BUTTONS.bin[0] + BUTTONS.bin[1]) / 2,
        local.y - BUTTON_Y + desk.$.bin * 0.05,
      );
      const binBox = sdRoundedBox2d(
        bin,
        d.vec2f((BUTTONS.bin[1] - BUTTONS.bin[0]) / 2 - desk.$.bin * 0.05, BUTTON_TALL / 2),
        0.3,
      );
      color *=
        1 -
        0.3 *
          std.smoothstep(
            0.16,
            -0.05,
            sdRoundedBox2d(
              bin + d.vec2f(0, 0.07),
              d.vec2f((BUTTONS.bin[1] - BUTTONS.bin[0]) / 2, BUTTON_TALL / 2),
              0.3,
            ),
          ) *
          (1 - desk.$.bin);
      const paint = std.mix(RED, d.vec3f(0.06, 0.2, 0.42), desk.$.undo) * (1 - 0.3 * desk.$.bin);
      color = std.mix(color, paint, cover(binBox, blur));

      const edge = sdRoundedBox2d(local, d.vec2f(w, h), WINDOW.radius);
      color += CHOSEN * std.smoothstep(-0.7, 0, edge) * desk.$.welcome;
      const toward = std.normalize(world - eye);
      const sheen = skyOf.$(std.reflect(toward, d.vec3f(0, 0, 1)) * d.vec3f(1, 1, -1)) * 0.03;
      return d.vec4f(color * 1.3 + sheen, 1);
    },
  });
  return { drawing, desk };
}

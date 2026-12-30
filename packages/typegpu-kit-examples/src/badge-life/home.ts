import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { passes } from '@typegpu/kit';
import { sdBox2d, sdDisk, sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { APPS, FOLDER, type BoardGpu } from './board.ts';

/** Converts an sRGB hex colour to linear light. */
export const hex = (rgb: number) => srgbToLinear(hexToRgb(rgb));

const INK = hex(0x1d2f3a);
const PAPER = hex(0xfdfdfb);
const OCHRE = hex(0xe3a63a);
const TEAL = hex(0x3b7f86);
const LEAF = hex(0x4f8a57);
const MIST = hex(0xb9d2d8);
const GLASS = hex(0x7fb4c4);
const SUN = hex(0xffd377);
const PENCIL = hex(0x9a9384);
const MEADOW = hex(0xb8d3b0);
const LEATHER = hex(0x9c6c30);
const CREAM = hex(0xf6e4c4);
const VEIN = hex(0xcfe0c3);
const PEARL = hex(0xdfe9ea);

const Fold = d.struct({
  crest: d.vec3f,
  foot: d.vec3f,
  at: d.f32,
  rise: d.f32,
  swell: d.f32,
  turn: d.f32,
});
/** The wallpaper's folds from back to front, each a light crest falling to a deeper foot. */
const FOLDS = tgpu.const(d.arrayOf(Fold, 4), [
  { crest: hex(0xe9f1ee), foot: hex(0xc4dcdc), at: -0.62, rise: -0.1, swell: 0.05, turn: 0.4 },
  { crest: hex(0xd3e6e4), foot: hex(0x9cc4c8), at: -0.2, rise: 0.16, swell: 0.07, turn: 2.1 },
  { crest: hex(0xb9d8d8), foot: hex(0x74a9b1), at: 0.12, rise: -0.2, swell: 0.06, turn: 4.4 },
  { crest: hex(0x9cc6c9), foot: hex(0x4c8894), at: 0.36, rise: 0.12, swell: 0.05, turn: 0.9 },
]);
const SKY = { top: hex(0xf6efe4), bottom: hex(0xdbe9e6) };

/** What the picture's shaders read: pixels per unit of the board. */
export const Sharp = d.struct({ pixels: d.f32 });

/** The home screen without its badges: wallpaper, icons, folder, button and status bar. */
export function createHome(root: TgpuRoot, gpu: BoardGpu, sharp: TgpuUniform<typeof Sharp>) {
  const { board, appAt, iconAt, iconEdge, buttonEdge } = gpu;
  const tops = root.createReadonly(
    d.arrayOf(d.vec3f, APPS.length),
    APPS.map(({ top }) => hex(top)),
  );
  const bottoms = root.createReadonly(
    d.arrayOf(d.vec3f, APPS.length),
    APPS.map(({ bottom }) => hex(bottom)),
  );

  /** How much of a pixel a shape covers, from its distance in units of the board. */
  const cover = (edge: number) => {
    'use gpu';
    return std.saturate(0.5 - edge * sharp.$.pixels);
  };

  const fold = (color: d.v3f, point: d.v2f, k: number) => {
    'use gpu';
    const it = Fold(FOLDS.$[k]);
    const line =
      it.at +
      point.x * it.rise +
      std.sin(point.x * 3.1 + it.turn) * it.swell +
      std.sin(point.x * 6.7 + it.turn * 2.3) * it.swell * 0.3;
    const below = point.y - line;
    const lit = std.mix(it.crest, it.foot, std.smoothstep(0, 0.42, below));
    // The fold behind sinks into the shade of the one in front
    const shade = color * (1 - 0.2 * std.exp(-std.max(-below, 0) * 16));
    const rim = std.exp(-std.max(below, 0) * 130) * 0.16;
    return std.mix(shade, lit + rim, cover(-below));
  };

  const wallpaper = (point: d.v2f) => {
    'use gpu';
    const down = std.saturate(point.y + 0.5);
    let color = std.mix(SKY.top, SKY.bottom, down);
    color = fold(color, point, 0);
    color = fold(color, point, 1);
    color = fold(color, point, 2);
    color = fold(color, point, 3);
    return color;
  };

  /** An app's sign over its icon's background. `p` runs from -1 to 1 across the icon. */
  const sign = (app: number, p: d.v2f, ground: d.v3f) => {
    'use gpu';
    let color = d.vec3f(ground);
    const unit = board.$.icon;
    switch (app) {
      case 0: {
        color = std.mix(color, PAPER, cover((std.abs(sdDisk(p, 0.47)) - 0.05) * unit));
        color = std.mix(color, GLASS, cover(sdDisk(p, 0.29) * unit));
        color = std.mix(color, INK, cover(sdDisk(p, 0.17) * unit));
        color = std.mix(color, PAPER, cover(sdDisk(p - d.vec2f(-0.1, -0.12), 0.065) * unit));
        color = std.mix(color, OCHRE, cover(sdDisk(p - d.vec2f(0.62, -0.62), 0.07) * unit));
        break;
      }
      case 1: {
        color = std.mix(color, TEAL, cover((p.y + 0.46) * unit));
        break;
      }
      case 2: {
        color = std.mix(color, SUN, cover(sdDisk(p - d.vec2f(0.24, -0.22), 0.3) * unit));
        let cloud = sdRoundedBox2d(p - d.vec2f(-0.02, 0.32), d.vec2f(0.54, 0.17), 0.17);
        cloud = std.min(cloud, sdDisk(p - d.vec2f(-0.18, 0.12), 0.26));
        cloud = std.min(cloud, sdDisk(p - d.vec2f(0.18, 0.18), 0.2));
        color = std.mix(color, PAPER, cover(cloud * unit));
        break;
      }
      case 3: {
        color = std.mix(color, OCHRE, cover((p.y + 0.52) * unit));
        for (let k = 0; k < 4; k++) {
          const half = std.select(d.f32(0.56), 0.3, k === 3);
          const at = p - d.vec2f(half - 0.56, d.f32(k) * 0.27 - 0.22);
          color = std.mix(
            color,
            PENCIL,
            cover(sdRoundedBox2d(at, d.vec2f(half, 0.035), 0.035) * unit),
          );
        }
        break;
      }
      case 4: {
        color = std.mix(color, PAPER, cover(sdDisk(p, 0.68) * unit));
        color = std.mix(
          color,
          INK,
          cover((sdLine(p, d.vec2f(), d.vec2f(-0.27, -0.2)) - 0.055) * unit),
        );
        color = std.mix(
          color,
          INK,
          cover((sdLine(p, d.vec2f(), d.vec2f(0.12, -0.5)) - 0.04) * unit),
        );
        color = std.mix(
          color,
          OCHRE,
          cover((sdLine(p, d.vec2f(-0.05, -0.12), d.vec2f(0.2, 0.46)) - 0.018) * unit),
        );
        color = std.mix(color, OCHRE, cover(sdDisk(p, 0.07) * unit));
        break;
      }
      case 5: {
        let bubble = sdRoundedBox2d(p - d.vec2f(0, -0.06), d.vec2f(0.6, 0.42), 0.36);
        bubble = std.min(bubble, sdLine(p, d.vec2f(-0.3, 0.2), d.vec2f(-0.44, 0.52)) - 0.09);
        color = std.mix(color, PAPER, cover(bubble * unit));
        for (let k = -1; k <= 1; k++) {
          color = std.mix(
            color,
            TEAL,
            cover(sdDisk(p - d.vec2f(d.f32(k) * 0.27, -0.06), 0.085) * unit),
          );
        }
        break;
      }
      case 6: {
        color = std.mix(color, MEADOW, cover(sdDisk(p - d.vec2f(-0.75, 0.7), 0.75) * unit));
        color = std.mix(color, MIST, cover(sdDisk(p - d.vec2f(0.95, -0.75), 0.62) * unit));
        color = std.mix(
          color,
          PAPER,
          cover((sdLine(p, d.vec2f(-1, -0.45), d.vec2f(1, 0.62)) - 0.09) * unit),
        );
        let pin = sdDisk(p - d.vec2f(0.02, -0.2), 0.32);
        pin = std.min(
          pin,
          sdLine(p, d.vec2f(0.02, 0), d.vec2f(0.02, 0.4)) -
            std.mix(0.21, 0.02, std.saturate(p.y / 0.4)),
        );
        color = std.mix(color, INK, cover(pin * unit));
        color = std.mix(color, PAPER, cover(sdDisk(p - d.vec2f(0.02, -0.2), 0.12) * unit));
        break;
      }
      case 7: {
        const letter = sdRoundedBox2d(p, d.vec2f(0.64, 0.45), 0.1) * unit;
        color = std.mix(color, INK, cover(letter));
        let flap = sdLine(p, d.vec2f(-0.6, -0.37), d.vec2f(0, 0.1));
        flap = std.min(flap, sdLine(p, d.vec2f(0.6, -0.37), d.vec2f(0, 0.1)));
        color = std.mix(color, PAPER, cover((flap - 0.04) * unit) * cover(letter));
        break;
      }
      case 8: {
        color = std.mix(
          color,
          PAPER,
          cover(sdRoundedBox2d(p - d.vec2f(0, 0.04), d.vec2f(0.62, 0.42), 0.13) * unit),
        );
        color = std.mix(
          color,
          LEATHER,
          cover(sdBox2d(p - d.vec2f(0, -0.1), d.vec2f(0.62, 0.07)) * unit),
        );
        color = std.mix(
          color,
          OCHRE,
          cover(sdRoundedBox2d(p - d.vec2f(0.33, 0.24), d.vec2f(0.15, 0.07), 0.05) * unit),
        );
        break;
      }
      case 9: {
        let note = sdDisk(p - d.vec2f(-0.3, 0.42), 0.2);
        note = std.min(note, sdDisk(p - d.vec2f(0.34, 0.3), 0.2));
        note = std.min(note, sdLine(p, d.vec2f(-0.15, 0.42), d.vec2f(-0.15, -0.42)) - 0.055);
        note = std.min(note, sdLine(p, d.vec2f(0.49, 0.3), d.vec2f(0.49, -0.54)) - 0.055);
        note = std.min(note, sdLine(p, d.vec2f(-0.15, -0.38), d.vec2f(0.49, -0.5)) - 0.1);
        color = std.mix(color, CREAM, cover(note * unit));
        break;
      }
      case 10: {
        const q = d.vec2f((p.x + p.y) * Math.SQRT1_2, (p.y - p.x) * Math.SQRT1_2);
        const leaf = std.max(
          sdDisk(q - d.vec2f(0.36, 0), 0.76),
          sdDisk(q + d.vec2f(0.36, 0), 0.76),
        );
        color = std.mix(color, LEAF, cover(leaf * unit));
        color = std.mix(
          color,
          VEIN,
          cover((sdLine(q, d.vec2f(0, -0.42), d.vec2f(0, 0.82)) - 0.03) * unit),
        );
        break;
      }
      case 12: {
        const q = p + d.vec2f(0.1, 0);
        const side = std.max(
          std.dot(d.vec2f(q.x, std.abs(q.y)), d.vec2f(0.5, 0.866)) - 0.24,
          -q.x - 0.24,
        );
        color = std.mix(color, CREAM, cover((side - 0.08) * unit));
        break;
      }
      case 13: {
        for (let k = -2; k <= 2; k++) {
          const tall = 0.16 + 0.36 * std.abs(std.cos(d.f32(k) * 1.15));
          const bar = sdRoundedBox2d(p - d.vec2f(d.f32(k) * 0.25, 0), d.vec2f(0.065, tall), 0.065);
          color = std.mix(color, std.mix(INK, TEAL, d.f32(std.abs(k)) * 0.5), cover(bar * unit));
        }
        break;
      }
      case 14: {
        const plus = p - d.vec2f(-0.34, -0.34);
        let mark = sdLine(plus, d.vec2f(-0.18, 0), d.vec2f(0.18, 0));
        mark = std.min(mark, sdLine(plus, d.vec2f(0, -0.18), d.vec2f(0, 0.18)));
        mark = std.min(mark, sdLine(p, d.vec2f(0.17, -0.34), d.vec2f(0.51, -0.34)));
        mark = std.min(mark, sdLine(p, d.vec2f(-0.47, 0.21), d.vec2f(-0.21, 0.47)));
        mark = std.min(mark, sdLine(p, d.vec2f(-0.47, 0.47), d.vec2f(-0.21, 0.21)));
        color = std.mix(color, INK, cover((mark - 0.05) * unit));
        let same = sdLine(p, d.vec2f(0.17, 0.26), d.vec2f(0.51, 0.26));
        same = std.min(same, sdLine(p, d.vec2f(0.17, 0.44), d.vec2f(0.51, 0.44)));
        color = std.mix(color, PAPER, cover((same - 0.05) * unit));
        break;
      }
      default: {
        break;
      }
    }
    return color;
  };

  const folder = (under: d.v3f, p: d.v2f) => {
    'use gpu';
    let color = std.mix(under, PAPER, 0.42);
    for (let k = 0; k < 9; k++) {
      const at = d.vec2f(d.f32(k % 3), d.f32(std.intdiv(k, 3))) - 1;
      const mini = sdRoundedBox2d(p - at * 0.54, d.vec2f(0.19), 0.09) * board.$.icon;
      const tone = std.mix(
        tops.$[(k * 4 + 1) % APPS.length],
        bottoms.$[(k * 5 + 2) % APPS.length],
        0.5,
      );
      color = std.mix(color, tone, cover(mini) * std.select(d.f32(0.75), 0, k === 8));
    }
    return color;
  };

  const drawing = passes.drawing({
    label: 'home screen',
    ...passes.fullScreen,
    pixelOf: ({ uv }) => {
      'use gpu';
      const point = (uv * 2 - 1) * board.$.half;
      let color = wallpaper(point);

      const app = appAt(point);
      const local = point - iconAt(app);
      const edge = iconEdge(local);
      const soft = iconEdge(local - d.vec2f(0.002, 0.009));
      const p = local / board.$.icon;
      const glass = app === FOLDER;
      // A wide soft shadow and a tight one where the icon meets the wallpaper
      let shade = 0.34 * std.exp(-std.max(soft, 0) * 85) + 0.2 * std.exp(-std.max(edge, 0) * 420);
      if (glass) shade *= 0.45;
      color *= 1 - shade * std.saturate(edge * sharp.$.pixels + 0.5);

      const ground = std.mix(tops.$[app], bottoms.$[app], std.saturate(p.y * 0.5 + 0.5));
      let icon = sign(app, p, ground);
      if (glass) icon = folder(color, p);
      // The rim catches the light above and loses it below
      const rim = std.smoothstep(-0.0032, 0, edge);
      icon += rim * std.saturate(-p.y) * 0.22;
      icon *= 1 - rim * std.saturate(p.y) * 0.16;
      color = std.mix(color, icon, cover(edge));

      // The button
      const press = buttonEdge(point);
      const cast = buttonEdge(point - d.vec2f(0.001, 0.006));
      color *=
        1 - 0.3 * std.exp(-std.max(cast, 0) * 110) * std.saturate(press * sharp.$.pixels + 0.5);
      const face = std.mix(PAPER, PEARL, std.saturate((point.y - board.$.button.y) * 20 + 0.5));
      color = std.mix(color, face, cover(press));

      // The battery at the right end of the status bar
      const cell = point - d.vec2f(board.$.half.x - 0.05, 0.026 - board.$.half.y);
      const shell = std.abs(sdRoundedBox2d(cell, d.vec2f(0.0135, 0.0065), 0.0028)) - 0.0007;
      let battery = std.min(shell, sdRoundedBox2d(cell, d.vec2f(0.0108, 0.0038), 0.0012));
      battery = std.min(
        battery,
        sdRoundedBox2d(cell - d.vec2f(0.0158, 0), d.vec2f(0.0009, 0.0024), 0.0008),
      );
      for (let k = 0; k < 4; k++) {
        const tall = 0.0018 + d.f32(k) * 0.0016;
        const bar = cell - d.vec2f(d.f32(k) * 0.0052 - 0.043, 0.0065 - tall);
        battery = std.min(battery, sdRoundedBox2d(bar, d.vec2f(0.0016, tall), 0.0007));
      }
      color = std.mix(color, INK, cover(battery) * 0.9);
      return d.vec4f(color, 1);
    },
  });

  return { drawing };
}

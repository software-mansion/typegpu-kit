// The last pass: the editor's page in the world, and the city's characters over it, each drawn
// from its strokes at the full size of the screen

import { cameras, passes } from '@typegpu/kit';
import type { Target } from '@typegpu/kit/targets';
import { sdBox2d, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { LINE } from './city.ts';
import { GUTTER } from './layout.ts';
import { PEN, type Face } from './glyphs.ts';
import type { Matcher } from './matcher.ts';
import { INK, type Palette } from './palette.ts';
import { SHOWS } from './towers.ts';
import { PANEL_COUNT, type Words } from './words.ts';
import type { World } from './world.ts';

export const Marks = d.struct({
  /** The window's parts on the page, each left, top, right and bottom, in pixels. */
  window: d.vec4f,
  code: d.vec4f,
  unit: d.f32,
  /** The tab's dot. */
  dot: d.vec2f,
  /** Lines the code is scrolled by, and how many show. */
  scroll: d.f32,
  showing: d.f32,
  /** Column and row of the caret, and how lit its line is after a landing. */
  caret: d.vec2f,
  landed: d.f32,
  /** How green the word at the squiggle's place is, as it has just been put right. */
  righted: d.f32,
  /** Column, row and length of the squiggle, and how much of it is drawn, 0 to 1. */
  squiggle: d.vec4f,
  /** How restless the squiggle is. */
  restless: d.f32,
  /** The shown cursor: its tip in pixels, whether it shows, and seconds since it pressed. */
  cursor: d.vec4f,
  /** How many times its size the cursor is, as it comes down on the bug. */
  heft: d.f32,
});

/** The arrow's corners, from its tip, in units of the design. */
const ARROW = tgpu.const(d.arrayOf(d.vec2f, 7), [
  d.vec2f(0, 0),
  d.vec2f(0, 17),
  d.vec2f(3.9, 13.4),
  d.vec2f(6.6, 19.4),
  d.vec2f(9.4, 18.2),
  d.vec2f(6.8, 12.4),
  d.vec2f(12, 12),
]);

/** Distance to a rectangle given by its left, top, right and bottom. */
const boxAt = (p: d.v2f, rect: d.v4f) => {
  'use gpu';
  return sdBox2d(p - (rect.xy + rect.zw) * 0.5, (rect.zw - rect.xy) * 0.5);
};

/** 1 inside a shape and 0 outside, softened over the pixels it is seen at. */
const within = (distance: number, blur: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / blur);
};

export function createPage(
  root: TgpuRoot,
  world: TgpuUniform<typeof World>,
  palette: TgpuUniform<typeof Palette>,
  options: {
    readonly color: Target<{ format: 'rgba16float'; sampled: true }>;
    readonly shows: Target<{ format: 'r32uint'; sampled: true }>;
    readonly matcher: Matcher;
    readonly words: Words;
    readonly face: Face;
  },
) {
  const { color, shows, matcher, words, face } = options;
  const marks = root.createUniform(Marks);
  const { grid, cells } = matcher;
  const { panels, characters } = words;

  /** Distance to the window, whose corners are round. */
  const windowAt = (p: d.v2f) => {
    'use gpu';
    const rect = marks.$.window;
    const half = (rect.zw - rect.xy) * 0.5;
    return sdRoundedBox2d(p - (rect.xy + rect.zw) * 0.5, half, marks.$.unit * 11);
  };

  /** Colour and ink of the page's words at a point of it, seen `blur` pixels wide. */
  const wordsAt = (p: d.v2f, blur: number) => {
    'use gpu';
    const out = d.vec4f(0);
    for (let i = d.u32(0); i < PANEL_COUNT; i++) {
      const panel = panels.$[i]!;
      if (p.x < panel.clip.x || p.y < panel.clip.y || p.x > panel.clip.z || p.y > panel.clip.w) {
        continue;
      }
      const at = (p - panel.origin) / panel.cell;
      if (at.x < 0 || at.y < 0 || at.x >= d.f32(panel.grid.x) || at.y >= d.f32(panel.grid.y)) {
        continue;
      }
      const place = d.vec2u(at);
      const character = characters.$[panel.first + place.x + place.y * panel.grid.x]!;
      const glyph = character & 0xff;
      if (glyph === 0) continue;
      const tall = panel.cell.x * 1.8;
      const y = 0.5 + ((std.fract(at.y) - 0.5) * panel.cell.y) / tall;
      if (y < 0 || y > 1) continue;
      const soft = (blur / panel.cell.x) * 10;
      const stroke = face.strokeAt(glyph, d.vec2f(std.fract(at.x), y));
      const crisp = std.saturate(0.5 + (PEN + 0.08 - stroke) / std.max(soft, 0.01));
      const ink = std.mix(crisp, 0.26, std.smoothstep(2.5, 7, soft));
      const kind = character >>> 8;
      return d.vec4f(palette.$.inks[kind]!, ink);
    }
    return out;
  };

  const pageAt = (p: d.v2f, blur: number) => {
    'use gpu';
    const m = marks.$;
    const look = palette.$;
    const w = world.$;
    const line = panels.$[0]!.cell.y;
    const advance = panels.$[0]!.cell.x;
    const first = panels.$[0]!.origin;

    let out = d.vec3f(look.panel);
    const sheet = within(boxAt(p, d.vec4f(m.code.xy, m.window.z, m.code.w)), blur);
    out = std.mix(out, look.sheet, sheet);
    const tab = d.vec4f(m.code.x, m.window.y, m.code.x + m.unit * 128, m.code.y);
    out = std.mix(out, look.sheet, within(boxAt(p, tab), blur));
    const inCode = within(boxAt(p, m.code), blur);

    // The caret's line, brighter just after landing on it
    const row = (p.y - first.y) / line - m.caret.y;
    const above = first.y + m.caret.y * line;
    const lit = within(boxAt(p, d.vec4f(m.code.x, above, m.code.z, above + line)), blur) * inCode;
    out = std.mix(out, look.lit, lit * 0.8);
    const glad = std.mix(look.inks[INK.sun]!, look.inks[INK.right]!, std.saturate(m.righted * 3));
    out = std.mix(out, glad, lit * m.landed * 0.12);

    // The part of the map the window shows
    const top = w.origin.y + m.scroll * LINE * w.scale;
    const seen = d.vec4f(m.code.z, top, m.window.z, top + m.showing * LINE * w.scale);
    out = std.mix(out, look.lit, within(boxAt(p, seen), blur) * 0.55);

    const text = wordsAt(p, blur);
    let ink = d.vec3f(text.xyz);
    const wordX = first.x + (GUTTER + m.squiggle.x) * advance;
    const wordY = first.y + m.squiggle.y * line;
    const word = d.vec4f(wordX, wordY, wordX + m.squiggle.z * advance, wordY + line);
    const right = within(boxAt(p, word) - m.unit * 2, blur) * inCode * m.righted;
    out = std.mix(out, look.inks[INK.right]!, right * 0.22);
    ink = std.mix(ink, look.inks[INK.right]!, right);
    const numbers = within(p.x - first.x - (GUTTER - 1) * advance, blur) * inCode;
    if (row >= 0 && row < 1 && numbers > 0.5) ink = d.vec3f(look.inks[INK.plain]!);
    out = std.mix(out, ink, text.w);

    const caretX = first.x + (GUTTER + m.caret.x) * advance;
    const caretBox = d.vec4f(
      caretX - m.unit,
      above + line * 0.1,
      caretX + m.unit,
      above + line * 0.9,
    );
    const blink = std.step(std.fract(w.time * 0.9), 0.55);
    const caret = within(boxAt(p, caretBox), blur);
    out = std.mix(out, look.inks[INK.sun]!, caret * blink * inCode);

    // The squiggle, wriggling before it gets up and leaves
    const along = (p.x - first.x) / advance - GUTTER - m.squiggle.x;
    const beat = along * 7 + w.time * 16 * std.min(m.restless, 1);
    const wave = std.sin(beat) * (0.075 + 0.1 * m.restless);
    const under = (p.y - first.y) / line - m.squiggle.y - 0.93 - wave;
    const wavy = std.abs(under) * line * 0.75 - m.unit * (0.95 + 0.5 * m.restless);
    const drawn =
      within(-along * advance, blur) *
      within((along - m.squiggle.z * m.squiggle.w) * advance, blur) *
      within(wavy, blur);
    out = std.mix(out, look.inks[INK.alarm]!, drawn * inCode);

    const dot = std.length(p - m.dot) - m.unit * 4.6;
    out = std.mix(out, look.inks[INK.sun]!, within(dot, blur) * std.saturate(1 - w.city * 6));
    return out;
  };

  const cursorAt = (pixel: d.v2f) => {
    'use gpu';
    const m = marks.$;
    const p = (pixel - m.cursor.xy) / (m.unit * 1.25 * m.heft);
    let near = d.f32(1e6);
    let inside = false;
    for (let i = d.u32(0); i < 7; i++) {
      const a = ARROW.$[i]!;
      const b = ARROW.$[(i + 1) % 7]!;
      const edge = b - a;
      const off = p - a;
      const t = std.saturate(std.dot(off, edge) / std.dot(edge, edge));
      near = std.min(near, std.length(off - edge * t));
      if (a.y > p.y !== b.y > p.y && p.x < (edge.x * (p.y - a.y)) / edge.y + a.x) {
        inside = !inside;
      }
    }
    return std.select(near, -near, inside);
  };

  const pixelOf = (corner: { readonly uv: d.v2f; readonly position: d.v4f }) => {
    'use gpu';
    const uv = corner.uv;
    const pixel = corner.position.xy;
    const w = world.$;
    const m = marks.$;
    const look = palette.$;
    const g = grid.$;
    const ray = cameras.rayOf(cameras.current.$, d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2));
    const t = -ray.origin.y / std.min(ray.direction.y, -0.00001);
    const p = w.origin + (ray.origin.xz + ray.direction.xz * t) * w.scale;
    const spread = std.fwidth(p);
    const blur = std.max(std.max(spread.x, spread.y), 0.0001);

    // What the city hides, and its light on what it doesn't
    const size = d.vec2f(std.textureDimensions(shows.$));
    const spot = std.clamp(uv * size - 0.5, d.vec2f(0), size - 1.001);
    const first = std.floor(spot);
    const part = spot - first;
    const walls = look.sheet * std.mix(0.45, 0.97, look.paper);
    let seen = d.vec4f(0);
    let shadow = d.f32(0);
    let solid = d.f32(0);
    let body = d.vec3f(0);
    for (let i = d.u32(0); i < 4; i++) {
      const next = d.vec2u(i & 1, i >>> 1);
      const texel = d.vec2u(first) + next;
      const share = std.mix(1 - part.x, part.x, d.f32(next.x));
      const weight = share * std.mix(1 - part.y, part.y, d.f32(next.y));
      const color4 = std.textureLoad(color.$, texel, 0);
      const shown = std.textureLoad(shows.$, texel, 0).x;
      seen += color4 * weight;
      if ((shown & SHOWS.shadow) !== 0) shadow += weight;
      if ((shown & SHOWS.solid) === 0) continue;
      // Buildings come up through the page as they rise
      let there = std.saturate(w.rise * 8);
      const tone = std.saturate(color4.w);
      const wash = std.mix(0.012 + 0.09 * tone * tone, 0.42 * tone, 0.3 + 0.7 * w.whole);
      let fill = std.mix(walls, color4.rgb, wash * (1 + look.paper * 1.2));
      // The bug is a thing in the world, more than the buildings are, and is seen from far off
      if ((shown & SHOWS.beast) !== 0) {
        fill = std.mix(walls * look.paper, color4.rgb, tone * std.mix(0.4, 0.75, w.whole));
        there = 1;
      }
      solid += weight * there;
      body += fill * weight * there;
    }
    let out = seen.rgb * 0.3;
    if (look.paper > 0.5) out = std.mix(look.sheet, seen.rgb, 0.35);

    const edge = windowAt(p);
    const outside = std.exp(-std.max(edge, 0) / (m.unit * 16)) * 0.45 * (1 - w.city);
    out *= 1 - outside;
    if (ray.direction.y < 0 && edge < blur) {
      const far = t / 200;
      let page = pageAt(p, blur);
      const shade = std.mix(d.vec3f(0.47, 0.5, 0.6), d.vec3f(0.74, 0.76, 0.8), look.paper);
      page *= std.mix(d.vec3f(1), shade, shadow);
      const air = std.mix(look.zenith, look.horizon, 0.3) * 0.22;
      const haze = (1 - std.exp(-far * 1.5)) * 0.6 * w.city * (1 - look.paper);
      page = std.mix(page, air, haze);
      const rim = within(std.abs(edge + m.unit * 0.6) - m.unit * 0.6, blur);
      page = std.mix(page, look.lit * 1.5, rim * 0.7);
      out = std.mix(out, page, within(edge, blur));
    }
    if (solid > 0) out = std.mix(out, body / solid, solid);

    const at = (pixel - g.origin) / g.cell;
    const cell = d.vec2u(std.max(at, d.vec2f(0)));
    if (cell.x < g.count.x && cell.y < g.count.y) {
      const set = cells.$[cell.x + cell.y * g.count.x]!;
      if (set.glyph > 0) {
        const stroke = face.strokeAt(set.glyph, std.fract(at));
        const soft = std.max(10 / g.cell.x, 0.01);
        const pen = std.mix(PEN * 0.86, PEN * 1.45, set.weight);
        const ink = std.saturate(0.5 + (pen - stroke) / soft);
        // Seen whole, the city needs its lit sides told from its dark ones more than its words
        const dim = std.mix(0.5, 0.25, w.whole);
        const bright = std.mix(dim, 1.35, set.weight * set.weight);
        out = std.mix(out, set.color * std.mix(bright, 1, look.paper), ink);
      }
    }

    if (m.cursor.z > 0) {
      const press = m.cursor.w;
      const ring = std.length(pixel - m.cursor.xy) / m.unit;
      const wide = 6 + 34 * (1 - std.exp(-press * 5));
      const pulse = std.saturate(1.6 - std.abs(ring - wide)) * std.saturate(1 - press * 1.8);
      out = std.mix(out, look.inks[INK.plain]!, pulse * m.cursor.z);
      const arrow = cursorAt(pixel);
      const soft = 1 / (m.unit * 1.25 * m.heft);
      out = std.mix(out, look.panel * (1 - look.paper), within(arrow - 1.5, soft) * m.cursor.z);
      out = std.mix(out, d.vec3f(1), within(arrow, soft) * m.cursor.z);
    }
    return d.vec4f(out, 1);
  };

  return {
    marks,
    /** The page and the city's characters, for a pass with the camera. */
    drawing: passes.drawing({ ...passes.fullScreen, pixelOf }),
  };
}

// The clipboard app itself: warm paper, cards with their prints, a lacquered button with a lined
// slot, the type on all of them, and the hand that pulls

import { materials, passes, shading, cameras, text, type Font, type Scope } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { sdDisk, sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { clothOf, hex, type Prints } from './designs.ts';
import { CARD, PASTE, type Desk } from './desk.ts';
import { SLOT } from './silk.ts';

const PAPER = hex('#efe6d8');
const CARD_PAPER = hex('#fffaf1');
const RECESS = hex('#e6dac8');
const LACQUER = hex('#0e0b12');
const LINING = hex('#c1121f');
const BRASS = hex('#e3b25a');
const INK = hex('#1d1826');
const BLUSH = hex('#ff7f86');
const TONES = {
  ink: d.vec4f(INK, 1),
  faint: d.vec4f(INK, 0.72),
  pale: d.vec4f(hex('#fff4e2'), 1),
  label: d.vec4f(INK, 0.36),
  wine: d.vec4f(hex('#891c32'), 1),
};

/** How much larger a print is than on its card, and the card's window onto it. */
const SCALE = 1.5;
const WINDOW = { half: d.vec2f(0.89, 0.82), radius: 0.12, up: 0.24 };

/** Points round a block's outline, and rows from its foot over its rounded edge. */
const ROUND = 64;
const CORNER = ROUND / 4;
const ROWS = 8;
const BEVEL = 0.07;
const LINES = 24;
const GLYPHS = 28;

const Cursor = d.struct({
  /** The fingertips in pixels, and pixels per point. */
  at: d.vec2f,
  scale: d.f32,
  shown: d.f32,
  /** 1 while it holds on, 0 while open. */
  closed: d.f32,
  /** From 0 to 1 as it takes in what it holds. */
  blush: d.f32,
});

const cover = (distance: number, width: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / std.max(width, 1e-5));
};

const capsule = (p: d.v2f, a: d.v2f, b: d.v2f, radius: number) => {
  'use gpu';
  return sdLine(p, a, b) - radius;
};

/** A gloved hand in points round its fingertips, open or closed on something. */
const gloveOf = (at: d.v2f, closed: number) => {
  'use gpu';
  const p = at + d.vec2f(0, std.mix(-3, 1, closed));
  const tip = std.mix(-9, 1, closed);
  let shape = sdRoundedBox2d(p - d.vec2f(1, 14), d.vec2f(10, 9), d.f32(6));
  shape = std.min(shape, capsule(p, d.vec2f(-6.5, 10), d.vec2f(-6.5, tip + 3), 3.4));
  shape = std.min(shape, capsule(p, d.vec2f(-0.8, 10), d.vec2f(-0.8, tip), 3.4));
  shape = std.min(shape, capsule(p, d.vec2f(5, 10), d.vec2f(5, tip + 1.5), 3.4));
  shape = std.min(shape, capsule(p, d.vec2f(10, 12), d.vec2f(10, tip + 5), 3.1));
  return std.min(
    shape,
    capsule(p, d.vec2f(-8, 17), d.vec2f(std.mix(-14, -10, closed), std.mix(8, 11, closed)), 3.2),
  );
};

export function createPage(root: Scope, desk: Desk, prints: Prints, font: Font) {
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
  });

  const Ground = d.struct({ position: d.vec4f, world: d.vec3f });
  const paper = passes.drawing({
    label: 'paper',
    Vertex: Ground,
    draw: (pass) => pass.draw(6),
    at: (vertexIndex) => {
      'use gpu';
      const right = vertexIndex === 1 || vertexIndex === 3 || vertexIndex === 4;
      const near = vertexIndex === 2 || vertexIndex === 4 || vertexIndex === 5;
      const world =
        d.vec3f(std.select(d.f32(-1), d.f32(1), right), 0, std.select(d.f32(-1), d.f32(1), near)) *
        40;
      return Ground({ position: cameras.toClip(world), world });
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const fibre =
        perlin2d.sample(world.xz * 9) * 0.5 + perlin2d.sample(world.xz * d.vec2f(31, 23)) * 0.5;
      const color = PAPER * (1 + fibre * 0.02);
      return d.vec4f(
        shading.shade(materials.matte(color), shading.pointAt(world, d.vec3f(0, 1, 0))),
        1,
      );
    },
  });

  const Solid = d.struct({
    position: d.vec4f,
    world: d.vec3f,
    normal: d.vec3f,
    local: d.vec2f,
    block: d.u32,
  });
  const blocks = passes.drawing({
    label: 'blocks',
    Vertex: Solid,
    draw: (pass) => pass.draw(ROUND * ROWS * 6, desk.count),
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const block = desk.blocks.$[instanceIndex];
      const quad = std.intdiv(vertexIndex, d.u32(6));
      const corner = vertexIndex % 6;
      const right = d.u32(std.select(0, 1, corner === 1 || corner === 3 || corner === 4));
      const up = d.u32(std.select(0, 1, corner === 2 || corner === 4 || corner === 5));
      const step = ((quad % ROUND) + right) % ROUND;
      const row = std.intdiv(quad, d.u32(ROUND)) + up;
      // Sixteen points to a corner, the straight sides between them
      const side = std.intdiv(step, d.u32(CORNER));
      const angle = (d.f32(side) + d.f32(step % CORNER) / (CORNER - 1)) * (Math.PI / 2);
      const way = d.vec2f(std.cos(angle), std.sin(angle));
      const sign = d.vec2f(
        std.select(d.f32(1), d.f32(-1), side === 1 || side === 2),
        std.select(d.f32(1), d.f32(-1), side >= 2),
      );
      const rounded = std.min(BEVEL * (0.5 + block.height), block.height * 0.6);
      const tilt = (std.saturate((d.f32(row) - 1) / (ROWS - 2)) * Math.PI) / 2;
      let inset = rounded * (1 - std.cos(tilt));
      let y = block.height - rounded * (1 - std.sin(tilt));
      let local = sign * (block.half - block.radius) + way * (block.radius - inset);
      if (row === 0) y = 0;
      if (row === ROWS) {
        inset = 0;
        y = block.height;
        local = d.vec2f();
      }
      let normal = d.vec3f(way.x * std.cos(tilt), std.sin(tilt), way.y * std.cos(tilt));
      if (row === ROWS) normal = d.vec3f(0, 1, 0);
      const world = d.vec3f(block.middle.x + local.x, y, block.middle.y + local.y);
      return Solid({ position: cameras.toClip(world), world, normal, local, block: instanceIndex });
    },
    pixelOf: (v) => {
      'use gpu';
      const block = desk.blocks.$[v.block];
      const pixel = std.length(std.fwidth(v.local)) * 0.7;
      const point = shading.pointAt(v.world, v.normal);
      let look = materials.matte(CARD_PAPER);
      let rim = d.f32(0);
      if (block.kind === CARD) {
        const at = d.vec2f(v.local.x, -v.local.y - WINDOW.up);
        const window = sdRoundedBox2d(at, WINDOW.half, WINDOW.radius);
        const uv = clothOf(at * SCALE);
        const print = std.textureSampleLevel(prints.sheets.$, smooth.$, uv, block.design, 1.2).rgb;
        // Out on the rope, it leaves its window empty: a recess with a shaded upper edge
        const shade = std.smoothstep(0.02, 0.22, WINDOW.half.y - at.y) * 0.16 + 0.84;
        const inside = std.mix(print, RECESS * shade, block.gone * 0.76);
        look = materials.matte(std.mix(CARD_PAPER, inside, cover(window, pixel)));
      } else if (block.kind === PASTE) {
        const at = d.vec2f(v.local.x, v.local.y - block.slot);
        const slot = sdRoundedBox2d(at, d.vec2f(SLOT + 0.14, 0.15), 0.15);
        rim = cover(std.abs(slot - 0.035) - 0.035, pixel);
        const hole = cover(slot, pixel);
        const deep = std.smoothstep(-0.16, 0.12, at.y);
        look = materials.glossy(
          std.mix(LACQUER, LINING * deep * 0.55, hole),
          std.mix(0.13, 0.7, hole),
        );
      } else {
        look = materials.glossy(CARD_PAPER, 0.4);
        // An arrow that turns back
        const at = (v.local - d.vec2f(-0.62, 0)) * d.vec2f(1, -1);
        const arc = std.abs(sdDisk(at, 0.13)) - 0.026;
        const tail = sdLine(at, d.vec2f(-0.2, 0.13), d.vec2f(0, 0.13)) - 0.026;
        const upper = sdLine(at, d.vec2f(-0.21, 0.13), d.vec2f(-0.11, 0.23)) - 0.026;
        const lower = sdLine(at, d.vec2f(-0.21, 0.13), d.vec2f(-0.11, 0.03)) - 0.026;
        const foot = sdLine(at, d.vec2f(-0.12, -0.13), d.vec2f(0, -0.13)) - 0.026;
        const right = std.max(arc, -at.x);
        const arrow = std.min(std.min(std.min(right, tail), std.min(upper, lower)), foot);
        look.color = std.mix(look.color, INK, cover(arrow, pixel));
      }
      let color = shading.shade(look, point);
      if (rim > 0) color = std.mix(color, shading.shade(materials.metal(BRASS, 0.24), point), rim);
      return d.vec4f(color, 1);
    },
  });

  const type = text.create(root, font, { capacity: LINES, length: GLYPHS, place: text.ground });
  /** How far the page has turned from its slogan to its remark. */
  let remarked = 0;
  /** Lays the labels where their lines stand, on tops that sink when pressed. */
  const place = () => {
    const { lines } = desk.layout;
    const labels = Array.from({ length: LINES }, (_, i) => {
      const line = lines[i];
      const shift = desk.shift(line?.on ?? 0);
      const top = line?.on === undefined ? (line?.y ?? 0) : desk.top(line.on);
      const tone = TONES[line?.tone ?? 'ink'];
      let shown = 1;
      if (line?.remark === true) shown = remarked;
      if (line?.remark === false) shown = 1 - remarked;
      return {
        position: d.vec3f((line?.x ?? 0) + shift[0], top + 0.008, (line?.z ?? 0) + shift[1]),
        color: d.vec4f(tone.xyz, tone.w * shown),
      };
    });
    type.labels.write(labels);
  };
  const set = () => {
    for (let i = 0; i < LINES; i++) {
      const line = desk.layout.lines[i];
      type.write(i, line?.text ?? '', {
        em: line?.em ?? 1,
        align: line?.align ?? 'center',
        leading: 1.02,
        tracking: line && line.em > 0.8 ? -0.03 : 0,
      });
    }
    place();
  };
  set();

  const hand = root.createUniform(Cursor);
  const Glove = d.struct({ position: d.vec4f, at: d.vec2f });
  const REACH = 46;
  const glove = passes.drawing({
    label: 'hand',
    Vertex: Glove,
    draw: (pass) => pass.draw(6),
    blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    },
    depthStencil: { depthCompare: 'always', depthWriteEnabled: false },
    at: (vertexIndex) => {
      'use gpu';
      const right = vertexIndex === 1 || vertexIndex === 3 || vertexIndex === 4;
      const low = vertexIndex === 2 || vertexIndex === 4 || vertexIndex === 5;
      const at =
        d.vec2f(std.select(d.f32(-1), d.f32(1), right), std.select(d.f32(-1), d.f32(1), low)) *
        REACH;
      const pixel = hand.$.at + at * hand.$.scale;
      const clip = (pixel / passes.viewport.$.size) * d.vec2f(2, -2) + d.vec2f(-1, 1);
      const shown = std.select(d.f32(-2), d.f32(0.5), hand.$.shown > 0.01);
      return Glove({
        position: d.vec4f(clip, std.saturate(shown), std.select(d.f32(-1), d.f32(1), shown > 0)),
        at,
      });
    },
    pixelOf: ({ at }) => {
      'use gpu';
      const closed = hand.$.closed;
      const glovedAt = gloveOf(at, closed);
      const shadow = gloveOf(at - d.vec2f(2, 4), closed);
      const width = 1 / hand.$.scale;
      const body = cover(glovedAt, width);
      const line = cover(std.abs(glovedAt) - 1.1, width);
      const dark = std.saturate(0.32 - shadow * 0.07) * 0.6;
      // Out of a black sleeve with a white shirt cuff
      const p = at - d.vec2f(1, std.mix(3, -1, closed));
      const cuff = sdRoundedBox2d(p - d.vec2f(0, 25), d.vec2f(9.5, 3), 1.6);
      const sleeve = sdRoundedBox2d(p - d.vec2f(0, 36), d.vec2f(11.5, 9), 3);
      const worn = std.min(cuff, sleeve);
      const white = std.mix(
        d.vec3f(1.5),
        BLUSH,
        hand.$.blush * (0.55 + 0.45 * std.smoothstep(4, 18, p.y)),
      );
      let color = std.mix(white, INK, line);
      // The glove lies over the cuff, and the cuff over the sleeve
      const under = std.saturate(1 - std.max(body, line));
      const lined = std.max(cover(std.abs(cuff) - 0.9, width), 1 - cover(cuff, width));
      color = std.mix(color, std.mix(d.vec3f(1.5), INK, lined), under);
      const solid = std.max(std.max(body, line), cover(worn, width));
      const alpha = std.max(solid, dark) * hand.$.shown;
      const ink = solid * hand.$.shown;
      return d.vec4f(color * ink, alpha);
    },
    only: 'color',
  });

  return {
    paper,
    blocks,
    type: type.drawing,
    glove,
    hand,
    /** Lays the type out again after the desk moved. */
    set,
    place,
    /** Turns by `share` from the slogan to how old the thing just pasted is. */
    remark(share: number) {
      if (share === remarked) return;
      remarked = share;
      place();
    },
  };
}
export type Page = ReturnType<typeof createPage>;

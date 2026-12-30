import { pipelines, type Inject } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Creature } from './creature.ts';
import {
  ACROSS,
  FILLED,
  FORMULA,
  LEFT,
  LETTERS,
  MENU,
  type Page,
  PITCH,
  ROW,
  TABS,
  TOP,
} from './layout.ts';
import type { Fill } from './budget.ts';
import type { Membrane, Picture } from './membrane.ts';

/** Quads across and down the bent sheet. */
const MESH = { x: 220, y: 130 };

/** Display colours of an office. */
const WHITE = d.vec3f(1, 1, 1);
const HEADER = d.vec3f(0.965, 0.97, 0.975);
const LINE = d.vec3f(0.855, 0.868, 0.88);
const HEADER_LINE = d.vec3f(0.74, 0.76, 0.78);
const CHROME = d.vec3f(0.945, 0.953, 0.96);
const FIELD = d.vec3f(1, 1, 1);
export const GREEN = d.vec3f(0.06, 0.48, 0.29);
const SHADE = d.vec3f(0.3, 0.37, 0.46);
const AMBER = d.vec3f(1, 0.8, 0.12);
const INK = d.vec3f(0.055, 0.075, 0.1);
const FLAG = d.vec3f(0.78, 0.42, 0.02);
const NOSE = d.vec3f(0.9, 0.36, 0.4);
/** The fills of cells, each by its number in the sheet's `fills`, after none. */
const FILLS: Record<Fill, d.v3f> = {
  head: d.vec3f(0.88, 0.94, 0.905),
  total: d.vec3f(0.93, 0.945, 0.955),
  bad: d.vec3f(1, 0.78, 0.8),
};
const KINDS = Object.keys(FILLS);
/** The number that stands for a fill. */
export const numberOf = (fill: Fill | undefined) => (fill ? KINDS.indexOf(fill) + 1 : 0);

export const Look = d.struct({
  /** The selected range, and the cell under the pointer. */
  selected: d.vec4f,
  hovered: d.vec4f,
  /** The cage, and how firmly it is drawn. */
  cage: d.vec4f,
  caged: d.f32,
  /** Two cells that stand in for eyes: the middle and half the size of each. */
  eyes: d.arrayOf(d.vec4f, 2),
  /** Where they look, from -1 to 1. */
  gaze: d.f32,
  /** How much of them shows, how open their slits are, and how far they are round. */
  lit: d.f32,
  slit: d.f32,
  round: d.f32,
  /** The flag of whoever else has the sheet open, and how much of it shows. */
  flag: d.vec4f,
  flagged: d.f32,
  /** How pressed the undo button looks. */
  undo: d.f32,
});

/** Coverage of a line `wide` points wide at `off` points from it, `soft` points to a pixel. */
const stroke = (off: number, wide: number, soft: number) => {
  'use gpu';
  return std.saturate((std.max(d.f32(wide), soft) * 0.5 - std.abs(off)) / soft + 0.5);
};

const boxed = (p: d.v2f, range: d.v4f) => {
  'use gpu';
  const half = (range.zw - range.xy) / 2;
  return sdRoundedBox2d(p - range.xy - half, half, 0);
};

/** Draws the sheet's paper and lines, what is selected on it, and the bars above and below. */
export function createPaper(
  root: TgpuRoot,
  options: {
    page: TgpuUniform<typeof Page>;
    membrane: Membrane;
    picture: Picture;
    creature: Creature;
    fills: Inject;
    format: GPUTextureFormat;
  },
) {
  const { page, membrane, picture, creature, fills, format } = options;
  const look = root.createUniform(Look);
  /** Twice the column of each slot across, plus 1 where the column begins. */
  const columns = root.createReadonly(d.arrayOf(d.u32, ACROSS));
  /** The number of each cell's fill, a row at a time. */
  const filling = root.createReadonly(d.arrayOf(d.u32, FILLED * FILLED));
  const tints = tgpu.const(d.arrayOf(d.vec3f, KINDS.length), Object.values(FILLS));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const sheet = tgpu.vertexFn({
    in: { i: d.builtin.vertexIndex, row: d.builtin.instanceIndex },
    out: { position: d.builtin.position, p: d.vec2f },
  })(({ i, row }) => {
    'use gpu';
    const at = d.vec2f(d.f32(i >>> 1), d.f32(row + (i & 1))) / d.vec2f(MESH.x, MESH.y);
    // Past the page's edges, for what bends in from there
    const p = at * (page.$.size + 80) - 40;
    const clip = (membrane.bend(p) / page.$.size) * d.vec2f(2, -2) + d.vec2f(-1, 1);
    return { position: d.vec4f(clip, 0, 1), p };
  });

  /** The light and the ink of the two cells that stand in for eyes. */
  const cellsAt = (p: d.v2f, pixel: number) => {
    'use gpu';
    let light = d.f32(0);
    let dark = d.f32(0);
    for (const k of tgpu.unroll(std.range(2))) {
      const eye = look.$.eyes[k];
      const half = eye.zw;
      const q = p - eye.xy;
      const edge = sdRoundedBox2d(q, half, look.$.round * std.min(half.x, half.y));
      const there = std.saturate(0.5 - edge / pixel);
      const size = d.vec2f(half.y * std.mix(0.42, 0.24, look.$.round), half.y * 0.84);
      const away =
        (q - d.vec2f(look.$.gaze * std.mix(half.x * 0.6, half.x * 0.3, look.$.round), 0)) / size;
      const slit = (std.length(away) - 1) * size.x;
      const ink = std.max(
        std.saturate(0.5 - slit / pixel) * look.$.slit,
        std.saturate((edge + 2.6 * look.$.round) / pixel),
      );
      light += there * (1 - ink);
      dark += there * ink;
    }
    return d.vec2f(light, dark);
  };

  /** Where a point of the page is in the picture. */
  const slotsAt = (p: d.v2f) => {
    'use gpu';
    return (p - d.vec2f(LEFT, TOP)) / (d.vec2f(page.$.slots) * d.vec2f(PITCH, ROW));
  };

  const paper = tgpu.fragmentFn({ in: { p: d.vec2f }, out: d.vec4f })(({ p }) => {
    'use gpu';
    const soft = std.max(std.fwidth(p), d.vec2f(1e-3));
    /** Lines sit on whole pixels, just inside the cells they begin. */
    const q = p - soft * 0.5;
    const inside = p.x > LEFT && p.y > TOP;
    let color = d.vec3f(WHITE);
    if (!inside) {
      color = d.vec3f(HEADER);
    }
    if (inside) {
      const slot = std.min(d.u32((p.x - LEFT) / PITCH), ACROSS - 1);
      const cell = d.vec2u(columns.$[slot] >>> 1, d.u32((p.y - TOP) / ROW));
      if (cell.x < FILLED && cell.y < FILLED) {
        const fill = filling.$[cell.y * FILLED + cell.x];
        if (fill > 0) {
          color = d.vec3f(tints.$[fill - 1]);
        }
      }
    }
    // The letters and numbers of what is selected
    const picked = look.$.selected;
    const inColumn = p.y < TOP && p.x > picked.x && p.x < picked.z;
    const inRow = p.x < LEFT && p.y > picked.y && p.y < picked.w;
    if (inColumn || inRow) {
      color = std.mix(color, GREEN, 0.16);
    }

    // The picture that the glyphs are matched to
    const part = std.textureSampleLevel(picture.$, smooth.$, slotsAt(p), 0);
    if (inside && part.z > 0.01) {
      color = std.mix(color, d.vec3f(1 - part.x), page.$.source);
    }

    // Lines
    const nearest = std.round((p.x - LEFT) / PITCH);
    let line = d.f32(0);
    if (nearest >= 0 && nearest < ACROSS) {
      const begins = d.f32(columns.$[d.u32(nearest)] & 1);
      line = begins * stroke(q.x - LEFT - nearest * PITCH, 1, soft.x);
    }
    const across = std.round((p.y - TOP) / ROW);
    if (across >= 0) {
      line = std.max(line, stroke(q.y - TOP - across * ROW, 1, soft.y));
    }
    color = std.mix(color, inside ? LINE : HEADER_LINE, line);
    const frame = std.max(stroke(q.x - LEFT, 1, soft.x), stroke(q.y - TOP, 1, soft.y));
    color = std.mix(color, HEADER_LINE, frame);

    if (look.$.lit > 0) {
      const light = cellsAt(p, std.max(soft.x, soft.y)).x * look.$.lit;
      color = std.mix(color, AMBER, light);
    }

    // Light from the top left over the stretched skin
    const skin = membrane.at(p);
    const slope = membrane.slope(p) * page.$.relief;
    const normal = std.normalize(d.vec3f(slope.x * -34, slope.y * -34, 1));
    const lit = std.dot(normal, std.normalize(d.vec3f(-0.42, -0.62, 0.9)));
    const flat = std.dot(d.vec3f(0, 0, 1), std.normalize(d.vec3f(-0.42, -0.62, 0.9)));
    const dark = std.saturate((flat - lit) * 0.62) + 0.05 * std.saturate(skin.y * 1.4);
    color = std.mix(color, color * SHADE, std.saturate(dark));
    return d.vec4f(color, 1);
  });

  const over = tgpu.fragmentFn({ in: { p: d.vec2f }, out: d.vec4f })(({ p }) => {
    'use gpu';
    const soft = std.max(std.fwidth(p), d.vec2f(1e-3));
    const pixel = std.max(soft.x, soft.y);
    if (p.y < TOP - LETTERS) {
      std.discard();
    }
    let color = d.vec4f();
    // What is selected: a wash, a border and the corner that drags to fill
    const range = look.$.selected;
    const off = boxed(p, range);
    const several = std.step(ROW * 1.5, range.w - range.y);
    const wash = 0.09 * several * std.saturate(0.5 - off / pixel);
    color = d.vec4f(GREEN * wash, wash);
    const border = stroke(off, 2, pixel);
    color = color * (1 - border) + d.vec4f(GREEN * border, border);
    const corner = std.max(std.abs(p.x - range.z), std.abs(p.y - range.w));
    const halo = std.saturate(0.5 - (corner - 4.2) / pixel);
    color = color * (1 - halo) + d.vec4f(halo);
    const handle = std.saturate(0.5 - (corner - 3) / pixel);
    color = color * (1 - handle) + d.vec4f(GREEN * handle, handle);
    // The cell under the pointer
    const under = stroke(boxed(p, look.$.hovered), 1.25, pixel) * 0.5;
    color = color * (1 - under) + d.vec4f(GREEN * under, under);

    // The creature hides what it covers
    color *= 1 - std.smoothstep(0.3, 0.7, membrane.at(p).z);

    const flag = std.saturate(0.5 - boxed(p, look.$.flag) / pixel) * look.$.flagged;
    color = color * (1 - flag) + d.vec4f(FLAG * flag, flag);
    // Cells that turn into eyes: their slits cover the figures at once, their light as they grow
    if (look.$.lit > 0) {
      const eyes = cellsAt(p, pixel) * look.$.lit;
      const light = eyes.x * std.max(look.$.round, look.$.slit);
      color = color * (1 - light - eyes.y) + d.vec4f(AMBER * light + INK * eyes.y, light + eyes.y);
    }

    // All borders: the columns inside a cage become its bars
    const cage = look.$.cage;
    if (look.$.caged > 0) {
      const wall = boxed(p, cage);
      const nearest = std.round((p.x - LEFT) / PITCH);
      let bar = stroke(wall, 4.5, pixel);
      if (wall < 0 && nearest >= 0 && nearest < ACROSS) {
        // Half columns too: a whole one is wide enough to walk out through
        const begins = d.f32(columns.$[d.u32(nearest)] & 1);
        bar = std.max(bar, begins * stroke(p.x - LEFT - nearest * PITCH, 3, soft.x));
      }
      bar *= look.$.caged;
      color = color * (1 - bar) + d.vec4f(d.vec3f(0.09, 0.1, 0.12) * bar, bar);
    }

    // The creature's eyes and nose, over its digits and through its bars
    if (p.x > LEFT && p.y > TOP) {
      const around = std.textureGather(3, picture.$, smooth.$, slotsAt(p));
      if (std.any(std.gt(around, d.vec4f(0.5)))) {
        const face = creature.eyesAt(p, soft) * (1 - page.$.source);
        const painted = face.x + face.y + face.z + face.w;
        const tint = AMBER * face.x + INK * face.y + NOSE * face.z + face.w;
        color = color * (1 - painted) + d.vec4f(tint, painted);
      }
    }
    return color;
  });

  const flat = tgpu.vertexFn({
    in: { i: d.builtin.vertexIndex },
    out: { position: d.builtin.position, p: d.vec2f },
  })(({ i }) => {
    'use gpu';
    const at = d.vec2f(d.f32(i & 1), d.f32(i >>> 1));
    return { position: d.vec4f(at * d.vec2f(2, -2) + d.vec2f(-1, 1), 0, 1), p: at * page.$.size };
  });

  const bars = tgpu.fragmentFn({ in: { p: d.vec2f }, out: d.vec4f })(({ p }) => {
    'use gpu';
    const soft = std.fwidth(p.x);
    const foot = page.$.size.y - TABS;
    const head = d.f32(MENU + FORMULA);
    if (p.y > head && p.y < foot) {
      std.discard();
    }
    let color = d.vec3f(CHROME);
    if (p.y < MENU) {
      color = d.vec3f(GREEN);
      // The button that takes it all back
      const button = sdRoundedBox2d(p - d.vec2f(page.$.size.x - 43, MENU / 2), d.vec2f(33, 10), 4);
      const face = std.mix(d.vec3f(1), d.vec3f(0.72, 0.9, 0.8), look.$.undo);
      color = std.mix(color, face, std.saturate(0.5 - button / soft) * (0.16 + 0.84 * look.$.undo));
    }
    if (p.y > MENU && p.y < head) {
      const field = sdRoundedBox2d(
        p - d.vec2f(page.$.size.x / 2 + 48, MENU + FORMULA / 2),
        d.vec2f(page.$.size.x / 2 - 54, 9.5),
        2,
      );
      const name = sdRoundedBox2d(p - d.vec2f(42, MENU + FORMULA / 2), d.vec2f(36, 9.5), 2);
      const box = std.min(field, name);
      color = std.mix(color, FIELD, std.saturate(0.5 - box / soft));
      color = std.mix(color, LINE, stroke(box, 1, soft));
    }
    color = std.mix(color, HEADER_LINE, stroke(p.y - head, 1, soft));
    color = std.mix(color, HEADER_LINE, stroke(p.y - foot, 1, soft));
    const tab = sdRoundedBox2d(p - d.vec2f(90, foot + 8), d.vec2f(50, 14), 3);
    if (p.y > foot) {
      color = std.mix(color, WHITE, std.saturate(0.5 - tab / soft));
      const mark = std.abs(p.y - page.$.size.y + 3.5) - 1;
      color = std.mix(color, GREEN, std.saturate(0.5 - std.max(tab, mark) / soft));
    }
    return d.vec4f(color, 1);
  });

  const filled = root.pipe(fills);
  const primitive = { topology: 'triangle-strip' } as const;
  const under = filled.createRenderPipeline({
    vertex: sheet,
    fragment: paper,
    primitive,
    targets: { format },
  });
  const upon = filled.createRenderPipeline({
    vertex: sheet,
    fragment: over,
    primitive,
    targets: { format, blend: pipelines.blend.over },
  });
  const around = root.createRenderPipeline({
    vertex: flat,
    fragment: bars,
    primitive,
    targets: { format },
  });

  return {
    look,
    columns,
    filling,
    /** Draws the paper, before any figures. */
    under: (pass: TgpuRenderCommands) => under.with(pass).draw((MESH.x + 1) * 2, MESH.y),
    /** Draws what is selected and the cage, over the figures. */
    upon: (pass: TgpuRenderCommands) => upon.with(pass).draw((MESH.x + 1) * 2, MESH.y),
    /** Draws the bars above and below the sheet. */
    around: (pass: TgpuRenderCommands) => around.with(pass).draw(4),
  };
}

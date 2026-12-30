// The paper on the GPU: a smooth surface through each sheet's rows, and what is printed on it

import { cameras, materials, passes, shading, type Inject } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { BAND, LENGTH, PADDED, SPACING } from './sheet.ts';
import { createTickets, DOTS, WINDOW, type Page } from './ticket.ts';
import { REACH } from './type.ts';

/** Sheets there can be at once: the one being printed and those that fly off. */
export const SHEETS = 4;
/** Cells of the paper's mesh. */
const CELLS = d.vec2u(12, 84);

/** Linear colours: paper, the ink's share of the light paper gives back, and the pen's. */
const PAPER = d.vec3f(0.93, 0.83, 0.62);
export const INK = d.vec3f(0.03, 0.032, 0.062);
export const PEN = d.vec3f(0.95, 0.16, 0.05);
/** The head's light on the paper. */
const GLOW = d.vec3f(1.6, 0.42, 0.08);
/** How far a picture's depth runs up the paper, over how far it runs into it. */
const LEAN = 0.4;
/** Light that comes through from behind. */
const THROUGH = 0.2;

/** A sheet's paper, and what is on it. */
export const Strip = d.struct({
  /** Units from the free end to the last row of the ticket. */
  length: d.f32,
  /** Units from the free end that are printed whole. */
  printed: d.f32,
  /** Where the head is across the line below, and which way it runs: 1 to the right, 0 parked. */
  head: d.f32,
  way: d.f32,
  /** How deep the room behind the paper is, from 0 for a flat print, and what stands before it. */
  open: d.f32,
  reach: d.f32,
  /** How much of the tick and the strike is drawn. */
  done: d.f32,
  /** Which task it shows. */
  task: d.f32,
  /** Whether its end is torn along the blade. */
  torn: d.f32,
});

/** The paper around a point: where it is, and its directions right, up and out. */
const Spot = d.struct({ position: d.vec3f, right: d.vec3f, up: d.vec3f, out: d.vec3f });

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  out: d.vec3f,
  /** Units right of the middle and from the free end. */
  at: d.vec2f,
  sheet: d.u32,
});

/** Paper in the scene's light, before ink. `out` is its normal on the side the eye sees. */
export const lit = (position: d.v3f, out: d.v3f) => {
  'use gpu';
  const point = shading.pointAt(position, out);
  const front = shading.shade(materials.matte(PAPER), point);
  const behind = std.saturate(-std.dot(out, shading.towardsSun()));
  return front + PAPER * d.vec3f(1, 0.82, 0.55) * (behind * THROUGH);
};

/** For what is drawn on paper. Its own shadow would streak a sheet this thin. */
export const unshadowed: Inject = (cfg) =>
  cfg.with(shading.sunShadow, () => {
    'use gpu';
    return d.f32(1);
  });

/** A corner of a cell of a grid, by its index in two triangles. */
export const cornerOf = (index: number, cells: d.v2u) => {
  'use gpu';
  const which = std.intdiv(index, 6);
  const cell = d.vec2u(which % cells.x, std.intdiv(which, cells.x));
  const corner = index % 6;
  // 0 1 2, 2 1 3, left to right and top to bottom, wound to face out
  const x = std.select(d.u32(0), 1, corner === 2 || corner === 3 || corner === 5);
  const y = std.select(d.u32(0), 1, corner === 1 || corner === 4 || corner === 5);
  return d.vec2f(cell + d.vec2u(x, y)) / d.vec2f(cells);
};

/** The distance in dots to a stroke that is drawn from its start to `drawn` of its length. */
const stroke = (p: d.v2f, a: d.v2f, b: d.v2f, drawn: number) => {
  'use gpu';
  if (drawn <= 0) return d.f32(1e3);
  const along = (b - a) * std.saturate(drawn);
  const t = std.saturate(std.dot(p - a, along) / std.max(std.dot(along, along), 1e-4));
  return std.length(p - a - along * t);
};

/** Which cut the blade leaves along a torn end, in units: small teeth. */
const teeth = (x: number) => {
  'use gpu';
  return std.abs(std.fract(x * 26) - 0.5) * 0.022;
};

/** Floats per sheet, and what each is. */
const STATE = d.sizeOf(Strip) / 4;
const FIELDS = Object.keys(Strip.propTypes) as (keyof typeof Strip.propTypes)[];

export type Paper = ReturnType<typeof createPaper>;

export function createPaper(root: TgpuRoot, titles: readonly Page[]) {
  const rowBuffer = root
    .createBuffer(d.arrayOf(d.vec4f, SHEETS * PADDED * 2))
    .$usage('storage')
    .$name('rows');
  const rows = rowBuffer.as('readonly');
  const sheetBuffer = root.createBuffer(d.arrayOf(Strip, SHEETS)).$usage('storage').$name('sheets');
  const sheets = sheetBuffer.as('readonly');
  const pages = createTickets(root, titles).createView(d.texture2dArray(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const row = (sheet: number, k: number, x: number) => {
    'use gpu';
    const at = (sheet * PADDED + k) * 2;
    return std.mix(rows.$[at].xyz, rows.$[at + 1].xyz, x + 0.5);
  };

  /** The paper `s` units from its free end and `x` right of its middle, past its edges too. */
  const spotAt = (sheet: number, x: number, s: number) => {
    'use gpu';
    const last = d.f32(PADDED - 3);
    const place = s / SPACING;
    const on = std.clamp(place, 0, last - 0.001);
    const k = d.u32(on);
    const f = on - d.f32(k);
    const a = row(sheet, k, x);
    const b = row(sheet, k + 1, x);
    const c = row(sheet, k + 2, x);
    const e = row(sheet, k + 3, x);
    // A uniform cubic B-spline, which bends evenly from row to row
    const g = 1 - f;
    const position =
      (a * (g * g * g) +
        b * (3 * f * f * f - 6 * f * f + 4) +
        c * (3 * g * g * g - 6 * g * g + 4) +
        e * (f * f * f)) /
      6;
    const down =
      (a * (-g * g) + b * (3 * f * f - 4 * f) + c * (4 * g - 3 * g * g) + e * (f * f)) / 2;
    const at = (sheet * PADDED + k + 1) * 2;
    const right = std.normalize(
      std.mix(rows.$[at + 1].xyz - rows.$[at].xyz, rows.$[at + 3].xyz - rows.$[at + 2].xyz, f),
    );
    const up = std.normalize(down) * -1;
    return Spot({
      position: position + down * (place - on),
      right,
      up,
      out: std.normalize(std.cross(right, up)),
    });
  };

  /**
   * The paper as something `high` units off it sees it. What is far from the paper follows the
   * middle of the picture instead of the point beside it, since a curl tighter than the room is
   * deep would fold the room over.
   */
  const near = (sheet: number, x: number, s: number, high: number) => {
    'use gpu';
    const spot = spotAt(sheet, x, s);
    const middle = spotAt(sheet, d.f32(0), WINDOW.middle);
    const far = std.smoothstep(0, 0.22, std.abs(high));
    const level = middle.position + middle.right * x + middle.up * (WINDOW.middle - s);
    const up = std.normalize(std.mix(spot.up, middle.up, far));
    return Spot({
      // Leaning the room keeps its floor in sight on paper that leans back
      position: std.mix(spot.position, level, far) - up * (high * LEAN),
      right: std.normalize(std.mix(spot.right, middle.right, far)),
      up,
      out: std.normalize(std.mix(spot.out, middle.out, far)),
    });
  };

  /** How much of what is `s` down and `x` across has been printed, 0 or 1. */
  const printedAt = (sheet: number, x: number, s: number) => {
    'use gpu';
    const at = Strip(sheets.$[sheet]);
    if (s < at.printed) return d.f32(1);
    return std.select(d.f32(0), 1, s < at.printed + BAND && (at.head - x) * at.way > 0);
  };

  const pixelOf = (pixel: d.Infer<typeof Vertex>) => {
    'use gpu';
    const at = pixel.at;
    const sheet = Strip(sheets.$[pixel.sheet]);
    const view = std.normalize(cameras.current.$.position - pixel.world);
    const normal = std.normalize(pixel.out);
    const facing = std.dot(normal, view) > 0;
    let color = lit(pixel.world, std.select(normal * -1, normal, facing));

    const uv = d.vec2f(at.x + 0.5, at.y / LENGTH);
    const field = std.textureSample(pages.$, smooth.$, uv, d.i32(sheet.task)).x;
    const dot = at * DOTS;
    const sharp = std.length(std.fwidth(dot)) * 0.5;
    const inside = (field - 0.5) * 2 * REACH;
    let ink = std.saturate(inside / std.max(sharp, 0.35) + 0.5);
    // Heat fades a little between the head's lines
    ink *=
      1 - (0.1 * std.smoothstep(0.25, 0.5, std.abs(std.fract(dot.y * 0.5) - 0.5))) / (1 + sharp);
    ink *= printedAt(pixel.sheet, at.x, at.y);

    // The pen ticks the box and strikes the title
    const p = d.vec2f(dot.x + DOTS / 2, dot.y);
    const wobble = d.vec2f(std.sin(p.y * 0.21) * 0.8, std.sin(p.x * 0.043) * 2.2);
    const q = p + wobble;
    const first = stroke(q, d.vec2f(21, 54), d.vec2f(32, 69), sheet.done * 6);
    const second = stroke(q, d.vec2f(32, 69), d.vec2f(60, 29), sheet.done * 6 - 1);
    const third = stroke(q, d.vec2f(12, 441), d.vec2f(388, 430), sheet.done * 2 - 1);
    const pen = std.saturate((5 - std.min(std.min(first, second), third)) / sharp + 0.5);

    // The head's glow on the line it burns
    if (sheet.way !== 0) {
      const off = d.vec2f((at.x - sheet.head) * 5, (at.y - sheet.printed - BAND * 0.5) * 11);
      color += PAPER * GLOW * std.exp(-std.dot(off, off));
    }

    if (!facing) {
      // From behind, the print shows faintly through
      return d.vec4f(color * (1 - ink * 0.1), 1);
    }
    const inked = color * std.mix(d.vec3f(1), INK, ink);
    return d.vec4f(std.mix(inked, color * PEN, pen), 1);
  };

  const drawing = passes.drawing({
    label: 'paper',
    Vertex,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const corner = cornerOf(vertexIndex, CELLS);
      const length = sheets.$[instanceIndex].length;
      const at = d.vec2f(corner.x - 0.5, corner.y * length);
      const spot = spotAt(instanceIndex, at.x, at.y);
      return Vertex({
        position: cameras.toClip(spot.position),
        world: spot.position,
        out: spot.out,
        at,
        sheet: instanceIndex,
      });
    },
    cutout: (pixel) => {
      'use gpu';
      const sheet = Strip(sheets.$[pixel.sheet]);
      if (pixel.at.y < teeth(pixel.at.x)) return true;
      return sheet.torn > 0.5 && pixel.at.y > sheet.length - 0.011 + teeth(pixel.at.x);
    },
    pixelOf,
    interpolate: { sheet: 'flat' },
    draw: (pass) => {
      for (let sheet = 0; sheet < SHEETS; sheet++) {
        if (shown[sheet]) pass.draw(CELLS.x * CELLS.y * 6, 1, 0, sheet);
      }
    },
  });

  const points = new Float32Array(SHEETS * PADDED * 2 * 4);
  const states = new Float32Array(SHEETS * STATE);
  /** Which sheets there are now. */
  const shown = Array.from({ length: SHEETS }, () => false);

  return {
    drawing: drawing.pipe(unshadowed),
    sheets,
    spotAt,
    near,
    printedAt,
    points,
    shown,
    /** Sets what is on a sheet, until the next `flush`. */
    put(sheet: number, strip: d.Infer<typeof Strip>) {
      FIELDS.forEach((field, k) => (states[sheet * STATE + k] = strip[field]));
    },
    /** Uploads the sheets and what was written to `points`. */
    flush() {
      rowBuffer.write(points.buffer);
      sheetBuffer.write(states.buffer);
    },
  };
}

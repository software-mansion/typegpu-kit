// What the red pen leaves: loops round the words, lines through the list, and a line that is
// still being drawn

import { cameras, passes, pipelines } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Page } from './layout.ts';
import type { Sheet } from './sheet.ts';

export type Path = [x: number, y: number][];

/** Pieces a mark is drawn in. */
const PIECES = 72;
const POINTS = PIECES + 1;
/** Half the width of the line, in units of the page. */
const WIDTH = 0.034;
export const RED = d.vec3f(0.84, 0.13, 0.085);

/** Padded to the 16 bytes between elements of a uniform array. */
const Mark = d.struct({ drawn: d.f32, alpha: d.f32, pad: d.vec2f });
const Vertex = d.struct({
  position: d.vec4f,
  local: d.vec2f,
  along: d.f32,
  widths: d.vec2f,
  alpha: d.f32,
  /** 1 where the line begins or ends with this piece, and has a round end. */
  ends: d.vec2f,
  at: d.vec2f,
});

const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** Spaces the points of a path evenly. */
export function resampled(path: Path, count = POINTS): Path {
  const lengths = [0];
  for (let i = 1; i < path.length; i++) {
    const [[ax, ay], [bx, by]] = [path[i - 1]!, path[i]!];
    lengths.push(lengths[i - 1]! + Math.hypot(bx - ax, by - ay));
  }
  const total = lengths.at(-1)!;
  let k = 1;
  return Array.from({ length: count }, (_, i) => {
    const want = (total * i) / (count - 1);
    while (k < path.length - 1 && lengths[k]! < want) k++;
    const span = lengths[k]! - lengths[k - 1]! || 1;
    const t = Math.min(Math.max((want - lengths[k - 1]!) / span, 0), 1);
    return [mix(path[k - 1]![0], path[k]![0], t), mix(path[k - 1]![1], path[k]![1], t)];
  });
}

/** A loop by hand round the cells between two points, a little past where it began. */
export function loopRound(
  [ax, ay]: readonly [number, number],
  [bx, by]: readonly [number, number],
  radius: number,
  seed = 1,
): Path {
  const long = Math.hypot(bx - ax, by - ay);
  const [ux, uy] = long > 0 ? [(bx - ax) / long, (by - ay) / long] : [1, 0];
  const path: Path = [];
  const round = Math.PI * radius;
  const total = 2 * long + 2 * round;
  const count = 220;
  for (let i = 0; i <= count; i++) {
    // From above the word's first letters, the way a right hand goes, and past the start again
    const s = (long * 0.22 + (i / count) * total * 1.075) % total;
    let [along, out] = [0, 0];
    if (s < long) [along, out] = [s, radius];
    else if (s < long + round) {
      const angle = (s - long) / radius;
      [along, out] = [long + Math.sin(angle) * radius, Math.cos(angle) * radius];
    } else if (s < 2 * long + round) [along, out] = [2 * long + round - s, -radius];
    else {
      const angle = (s - 2 * long - round) / radius;
      [along, out] = [-Math.sin(angle) * radius, -Math.cos(angle) * radius];
    }
    const t = i / count;
    const loose = 1 + 0.07 * Math.sin(t * 9 + seed) + t * 0.13 + 0.04 * Math.sin(t * 23 + seed * 3);
    const offset = out * loose;
    const past = along + (along - long / 2) * 0.03 * Math.sin(seed * 5 + t * 5);
    path.push([ax + ux * past - uy * offset, ay + uy * past + ux * offset]);
  }
  return resampled(path);
}

/** A quick line through a word of the list. */
export function strikeThrough({ x, y, half, em }: Page['list'][number], seed = 1): Path {
  const reach = half + em * 0.35;
  const path: Path = [];
  for (let i = 0; i <= 20; i++) {
    const t = i / 20;
    path.push([
      x - reach + t * reach * 2,
      y + em * (0.02 + 0.13 * Math.sin(t * 3 + seed) - 0.12 * t + 0.03 * Math.sin(t * 15 + seed)),
    ]);
  }
  return resampled(path);
}

export function createInk(root: TgpuRoot, sheet: Sheet, count: number) {
  const points = root.createBuffer(d.arrayOf(d.vec4f, POINTS * count)).$usage('storage');
  const marks = root.createUniform(d.arrayOf(Mark, count));
  const read = points.as('readonly');
  const states = Array.from({ length: count }, () => ({
    drawn: 0,
    alpha: 0,
    pad: [0, 0] as [number, number],
  }));
  const block = new Float32Array(POINTS * 4);

  const drawing = passes.drawing({
    label: 'pen marks',
    Vertex,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, PIECES * count),
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const index = std.intdiv(instanceIndex, PIECES);
      const piece = instanceIndex % PIECES;
      const mark = marks.$[index];
      const a = read.$[index * POINTS + piece];
      const b = read.$[index * POINTS + piece + 1];
      const shown = std.saturate(mark.drawn * PIECES - d.f32(piece));
      const end = std.mix(a, b, shown);
      const along = end.xy - a.xy;
      const long = std.length(along);
      const way = along / std.max(long, 1e-5);
      const side = d.vec2f(-way.y, way.x);
      const room = std.max(a.z, end.z) * 1.6 + 0.012;
      const t = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
      const local = d.vec2f(std.mix(-room, long + room, t.x), std.mix(-room, room, t.y));
      const at = a.xy + way * local.x + side * local.y;
      let position = cameras.toClip(sheet.place(at, 0.004));
      if (shown <= 0 || mark.alpha <= 0) position = d.vec4f(0, 0, 0, 1);
      return Vertex({
        position,
        local,
        along: long,
        widths: d.vec2f(a.z, end.z),
        alpha: mark.alpha,
        ends: d.vec2f(
          std.select(d.f32(0), d.f32(1), piece === 0),
          std.select(d.f32(0), d.f32(1), mark.drawn * PIECES <= d.f32(piece + 1)),
        ),
        at,
      });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const h = std.saturate(vertex.local.x / std.max(vertex.along, 1e-4));
      const away = std.length(vertex.local - d.vec2f(h * vertex.along, 0));
      const pixel = std.max(std.fwidth(vertex.local.y), 1e-5);
      const cover = std.saturate(
        (std.mix(vertex.widths.x, vertex.widths.y, h) - away) / pixel + 0.5,
      );
      // Pieces meet without overlapping, or a pale line would show a bead at each
      const before = vertex.local.x < 0 && vertex.ends.x < 0.5;
      const after = vertex.local.x > vertex.along && vertex.ends.y < 0.5;
      if (before || after) return d.vec4f();
      const pulp = perlin2d.sample(vertex.at * 30);
      const alpha = cover * vertex.alpha * (0.95 - 0.25 * std.saturate(pulp * 2 - 0.3));
      return d.vec4f(RED * alpha, alpha);
    },
    blend: pipelines.blend.over,
  });

  return {
    drawing,

    /** Gives a mark its path, as a pen would press it. */
    trace(mark: number, path: Path, seed = 1) {
      for (let i = 0; i < POINTS; i++) {
        const [x, y] = path[Math.min(i, path.length - 1)]!;
        const t = i / PIECES;
        const press = 0.82 + 0.2 * Math.sin(t * 13 + seed * 2) + 0.16 * Math.sin(t * 5 + seed);
        const taper = Math.min(1, 0.45 + t * 9, 0.4 + (1 - t) * 7);
        block.set([x, y, WIDTH * press * taper, 0], i * 4);
      }
      points.write(block, { startOffset: mark * block.byteLength });
    },

    /** Shows `drawn` of a mark, from 0 to 1. */
    show(mark: number, drawn: number, alpha = 1) {
      const state = states[mark]!;
      state.drawn = drawn;
      state.alpha = alpha;
    },

    flush() {
      marks.write(states);
    },
  };
}

export type Ink = ReturnType<typeof createInk>;

import { pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Point } from './cat.ts';
import type { Page } from './layout.ts';

/** Corners of an arrow from its tip, in points. */
const ARROW = [
  [0, 0],
  [0, 16.5],
  [3.8, 12.9],
  [6.3, 18.6],
  [8.9, 17.5],
  [6.4, 11.9],
  [11.6, 11.9],
].map(([x, y]) => d.vec2f(x!, y!));
/** Points around the arrow for its border and shadow. */
const ROOM = 5;
const REACH = d.vec2f(12, 19);
/** Points of the page under its tip that a mouth hides, once it is held. */
const LIP = 9;

const Hand = d.struct({
  at: d.vec2f,
  shown: d.f32,
  pressed: d.f32,
  turn: d.vec2f,
  size: d.f32,
  held: d.f32,
});

interface Hold extends Point {
  readonly shown: number;
  readonly pressed: number;
  readonly angle: number;
  readonly size: number;
  readonly held: number;
}

/** The mouse pointer of whoever has the sheet open while no visitor does. */
export function createPointer(
  root: TgpuRoot,
  page: TgpuUniform<typeof Page>,
  format: GPUTextureFormat,
) {
  const hand = root.createUniform(Hand);
  const corners = tgpu.const(d.arrayOf(d.vec2f, ARROW.length), ARROW);

  const arrow = (p: d.v2f) => {
    'use gpu';
    let near = d.f32(1e6);
    let side = d.f32(1);
    for (let i = d.u32(0); i < ARROW.length; i++) {
      const a = corners.$[i];
      const b = corners.$[(i + 1) % ARROW.length];
      const e = b - a;
      const w = p - a;
      const off = w - e * std.saturate(std.dot(w, e) / std.dot(e, e));
      near = std.min(near, std.dot(off, off));
      const crosses = p.y >= a.y !== p.y >= b.y;
      if (crosses && p.x < a.x + (e.x * w.y) / e.y) {
        side = -side;
      }
    }
    return side * std.sqrt(near);
  };

  const pipeline = root.createRenderPipeline({
    vertex: tgpu.vertexFn({
      in: { i: d.builtin.vertexIndex },
      out: { position: d.builtin.position, p: d.vec2f, drop: d.f32 },
    })(({ i }) => {
      'use gpu';
      const p = std.mix(d.vec2f(-ROOM), REACH + ROOM, d.vec2f(d.f32(i & 1), d.f32(i >>> 1)));
      const turn = hand.$.turn;
      const turned = d.vec2f(p.x * turn.x - p.y * turn.y, p.x * turn.y + p.y * turn.x);
      const point = hand.$.at + turned * (hand.$.size - 0.14 * hand.$.pressed);
      const clip = (point / page.$.size) * d.vec2f(2, -2) + d.vec2f(-1, 1);
      return { position: d.vec4f(clip, 0, 1), p, drop: point.y - hand.$.at.y };
    }),
    fragment: tgpu.fragmentFn({ in: { p: d.vec2f, drop: d.f32 }, out: d.vec4f })(({ p, drop }) => {
      'use gpu';
      const soft = std.fwidth(p.x);
      const off = arrow(p);
      const shadow = 0.28 * std.exp(-std.max(arrow(p - d.vec2f(0.6, 1.6)), 0) * 0.75);
      const border = std.saturate(0.5 - (off - 1.3) / soft);
      const body = std.saturate(0.5 - off / soft);
      const color = d.vec3f(1) * (border - body) + d.vec3f(0.04) * body;
      const alpha = border + shadow * (1 - border);
      // What is past the lips does not show, and they shade what is just outside
      const out = drop - LIP * hand.$.held;
      const open = std.mix(d.f32(1), std.saturate(out / std.fwidth(drop) + 0.5), hand.$.held);
      const shaded = 1 - 0.6 * hand.$.held * std.saturate(1 - out / 5);
      return d.vec4f(color * shaded, alpha) * hand.$.shown * open;
    }),
    primitive: { topology: 'triangle-strip' },
    targets: { format, blend: pipelines.blend.over },
  });

  return {
    /** Moves it and turns it about its tip by `angle` radians, `size` times its own, and `held` by the tip. */
    write({ x, y, shown, pressed, angle, size, held }: Hold) {
      const turn = d.vec2f(Math.cos(angle), Math.sin(angle));
      hand.write({ at: d.vec2f(x, y), shown, pressed, turn, size, held });
    },
    draw(pass: TgpuRenderCommands) {
      pipeline.with(pass).draw(4);
    },
  };
}

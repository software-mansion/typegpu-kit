// The paper the windows hang on: the calendar, whose nine rows are each city's sky over the day and
// swell where its colleague can join, the playhead through them, and the button

import { linearToSrgb } from '@typegpu/color';
import { passes, tone, type Scope } from '@typegpu/kit';
import { sdLine, sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import { DONE, INK, PAPER, YES } from './palette.ts';
import { sunOver } from './sun.ts';
import type { Tables } from './tables.ts';
import { COUNT, exposureOf } from './window.ts';

const ink = d.vec3f(...INK);
const paper = d.vec3f(...PAPER);
const yes = d.vec3f(...YES);
const done = d.vec3f(...DONE);
/** Slots a day is divided in, for time zones a quarter of an hour apart. */
export const SLOTS = 96;

const Row = d.struct({
  /** Degrees north and east, and the hour UTC its playhead is at. */
  place: d.vec2f,
  hour: d.f32,
  /** Bits for the quarters of a day when the colleague can join, 32 a word. */
  free: d.vec3u,
});

export const Page = d.struct({
  /** Middles and half sizes in pixels. */
  bar: d.vec4f,
  button: d.vec4f,
  /** The sun's declination, and the hours it runs ahead. */
  season: d.vec2f,
  scale: d.f32,
  /** 1 while the button is down, and once everyone is happy. */
  pressed: d.f32,
  done: d.f32,
  /** The idle loop's own pointer: its tip in pixels, how far it shows, and its press. */
  pointer: d.vec4f,
  rows: d.arrayOf(Row, COUNT),
  /** Each letter's middle in pixels, its half width, which is 0 while it is away, and its turn. */
  letters: d.arrayOf(d.vec4f, COUNT),
  /** The speech bubble's middle and half size in pixels, and which side its tail is on. */
  bubble: d.vec4f,
  tail: d.f32,
});

export function createPage(root: Scope, tables: Tables) {
  const page = root.createUniform(Page);
  const Vertex = d.struct({ position: d.vec4f, at: d.vec2f });

  /** A quad over a box with `room` pixels to spare. */
  const cornerOf = tgpu.fn(
    [d.vec4f, d.f32, d.u32],
    Vertex,
  )((box, room, vertex) => {
    'use gpu';
    const corner = d.vec2f(d.f32(vertex & 1), d.f32(vertex >>> 1)) * 2 - 1;
    const at = corner * (box.zw + room);
    const uv = (box.xy + at) / passes.viewport.$.size;
    return Vertex({ position: d.vec4f(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1), at });
  });

  const blend: GPUBlendState = {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
  };

  /** Where a row's playhead is, in pixels from the calendar's middle. */
  const headAt = (index: number) => {
    'use gpu';
    const bar = page.$.bar;
    return d.vec2f(
      (page.$.rows[index].hour / 24) * 2 * bar.z - bar.z,
      ((d.f32(index) + 0.5) / COUNT) * 2 * bar.w - bar.w,
    );
  };

  const calendar = passes.drawing({
    label: 'calendar',
    Vertex,
    draw: (pass) => pass.draw(4),
    primitive: { topology: 'triangle-strip' },
    blend,
    at: (vertexIndex) => {
      'use gpu';
      return cornerOf(page.$.bar, 16 * page.$.scale, vertexIndex);
    },
    pixelOf: ({ at, position }) => {
      'use gpu';
      const bar = page.$.bar;
      const scale = page.$.scale;
      const pitch = (bar.w * 2) / COUNT;
      const line = std.clamp(std.floor((at.y + bar.w) / pitch), 0, COUNT - 1);
      const index = d.u32(line);
      const own = page.$.rows[index];
      const share = std.saturate((at.x + bar.z) / (2 * bar.z));

      // The sky low over the roofs, a little to the side of the sun
      const sun = sunOver(own.place, share * 24, page.$.season);
      const light = tables.daylightAt(sun.x);
      const up = 4 + std.clamp(sun.x - 4, 0, 40) * 0.9;
      const sky = tables.skyAt(up, 38, sun.x) * exposureOf(light.mean) * 1.15;

      // Tall where the colleague can join, a thread where not
      const slotAt = share * SLOTS;
      const slot = d.u32(std.min(slotAt, SLOTS - 1));
      const free = (own.free[std.intdiv(slot, 32)] >>> (slot % 32)) & 1;
      const high = std.select(pitch * 0.17, pitch * 0.41, free === 1);
      const y = at.y + bar.w - (line + 0.5) * pitch;
      const band = std.max(std.abs(y) - high, std.abs(at.x) - bar.z);
      let alpha = std.saturate(0.5 - band);
      let color = linearToSrgb(tone.neutral(sky));

      // One playhead, a string that comes apart when everyone may choose
      let string = d.f32(1e3);
      let bead = d.f32(1e3);
      for (let i = d.u32(0); i < COUNT; i++) {
        const here = headAt(i);
        bead = std.min(bead, std.length(at - here) - std.mix(0, 5.5, page.$.done) * scale);
        if (i + 1 < COUNT) {
          string = std.min(string, sdLine(at, here, headAt(i + 1)));
        }
      }
      const first = headAt(0);
      const last = headAt(COUNT - 1);
      const reach = 5 * scale;
      string = std.min(string, sdLine(at, first, d.vec2f(first.x, -bar.w - reach)));
      string = std.min(string, sdLine(at, last, d.vec2f(last.x, bar.w + reach)));
      const knob = std.length(at - d.vec2f(first.x, -bar.w - reach)) - 7.5 * scale;
      // It lets go of the beads once all are home
      const loose = page.$.done * 5 * scale;
      const core = std.min(std.min(string - 1.6 * scale + loose, bead), knob + loose * 3);
      const halo = std.saturate(0.5 - (core - 2 * scale));
      color = std.mix(color, paper, halo);
      alpha = std.max(alpha, halo * std.saturate(0.5 - band));
      const solid = std.saturate(0.5 - core);
      color = std.mix(color, std.mix(ink, done, page.$.done), solid);
      alpha = std.max(alpha, solid);
      return d.vec4f(tone.dither(color, position.xy, d.f32(1)) * alpha, alpha);
    },
  });

  const button = passes.drawing({
    label: 'button',
    Vertex,
    draw: (pass) => pass.draw(4),
    primitive: { topology: 'triangle-strip' },
    blend,
    at: (vertexIndex) => {
      'use gpu';
      return cornerOf(page.$.button, 10 * page.$.scale, vertexIndex);
    },
    pixelOf: ({ at }) => {
      'use gpu';
      const box = page.$.button;
      const sunk = page.$.pressed * 4 * page.$.scale;
      const base = sdRoundedBox2d(at - d.vec2f(0, 4 * page.$.scale), box.zw, box.w);
      const top = sdRoundedBox2d(at - d.vec2f(0, sunk), box.zw, box.w);
      const face = std.mix(yes, done, page.$.done);
      const cover = std.saturate(0.5 - top);
      const alpha = std.max(cover, std.saturate(0.5 - base));
      return d.vec4f(std.mix(ink, face, cover) * alpha, alpha);
    },
  });

  /** An arrow pointer that shows what a hand would do, while no hand does. */
  const pointer = passes.drawing({
    label: 'pointer',
    Vertex,
    draw: (pass) => pass.draw(4),
    primitive: { topology: 'triangle-strip' },
    blend,
    at: (vertexIndex) => {
      'use gpu';
      const size = 26 * page.$.scale;
      return cornerOf(d.vec4f(page.$.pointer.xy + size * 0.6, size, size), 0, vertexIndex);
    },
    pixelOf: ({ at }) => {
      'use gpu';
      const scale = page.$.scale * 1.35 * (1 - 0.14 * page.$.pointer.w);
      const p = (at + 26 * page.$.scale * 0.6) / scale;
      // The arrow's left edge, its slanted edge, and the notch its tail comes out of
      const slant = (p.y - p.x) * -Math.SQRT1_2;
      const foot = std.dot(p - d.vec2f(0, 17), d.vec2f(0.68, 0.733));
      const head = std.max(std.max(-p.x, slant), foot);
      const tail = sdRoundedBox2d(
        d.vec2f((p.x - 6.6) * 0.92 - (p.y - 15) * 0.39, (p.x - 6.6) * 0.39 + (p.y - 15) * 0.92),
        d.vec2f(1.5, 5),
        0.5,
      );
      const shape = std.min(head, tail) * scale;
      const alpha = std.saturate(0.5 - (shape - 1.6 * scale)) * page.$.pointer.z;
      const fill = std.saturate(0.5 - shape);
      return d.vec4f(std.mix(d.vec3f(1), ink, fill) * alpha, alpha);
    },
  });

  const Sheet = d.struct({ position: d.vec4f, at: d.vec2f, half: d.f32 });
  /** The email on its way to all nine. */
  const letters = passes.drawing({
    label: 'letters',
    Vertex: Sheet,
    draw: (pass) => pass.draw(4, COUNT),
    primitive: { topology: 'triangle-strip' },
    interpolate: { half: 'flat' },
    blend,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const letter = page.$.letters[instanceIndex];
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
      const at = corner * letter.z * d.vec2f(1.2, 0.95);
      const c = std.cos(letter.w);
      const s = std.sin(letter.w);
      const uv =
        (letter.xy + d.vec2f(at.x * c - at.y * s, at.x * s + at.y * c)) / passes.viewport.$.size;
      return Sheet({ position: d.vec4f(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1), at, half: letter.z });
    },
    pixelOf: ({ at, half }) => {
      'use gpu';
      const p = at / half;
      const fine = 1 / half;
      const sheet = sdRoundedBox2d(p, d.vec2f(1, 0.68), 0.12);
      // The flap folds to a point under the middle
      const flap = std.abs(p.y + 0.62 - (1 - std.abs(p.x)) * 0.72) * 0.81 - 0.045;
      const seal = std.length(p - d.vec2f(0, 0.12)) - 0.2;
      let color = std.mix(d.vec3f(1), ink, std.saturate(0.5 - flap / fine));
      color = std.mix(color, done, std.saturate(0.5 - seal / fine));
      color = std.mix(color, ink, std.saturate(0.5 - (std.abs(sheet) - 0.05) / fine));
      const alpha = std.saturate(0.5 - (sheet - 0.05) / fine);
      return d.vec4f(color * alpha, alpha);
    },
  });

  /** What someone answers when asked. */
  const bubble = passes.drawing({
    label: 'bubble',
    Vertex,
    draw: (pass) => pass.draw(4),
    primitive: { topology: 'triangle-strip' },
    blend,
    at: (vertexIndex) => {
      'use gpu';
      return cornerOf(page.$.bubble, page.$.bubble.w * 0.9, vertexIndex);
    },
    pixelOf: ({ at }) => {
      'use gpu';
      const half = page.$.bubble.zw;
      const rim = 2.2 * page.$.scale;
      const cloud = sdRoundedBox2d(at, half, half.y * 0.72);
      // The tail narrows from the bubble's foot towards whoever speaks
      const p = d.vec2f(at.x * page.$.tail, at.y) / half.y;
      const end = half.x / half.y;
      const foot = d.vec2f(end - 0.5, 0.45);
      const tip = d.vec2f(end + 0.42, 1);
      const along = std.saturate((p.x - foot.x) / (tip.x - foot.x));
      const tail = sdLine(p, foot, tip) - std.mix(0.34, 0.03, along);
      const shape = std.min(cloud, tail * half.y);
      const alpha = std.saturate(0.5 - (shape - rim)) * std.step(1, half.y);
      const color = std.mix(ink, d.vec3f(1), std.saturate(0.5 - shape));
      return d.vec4f(color * alpha, alpha);
    },
  });

  return { page, calendar, button, letters, bubble, pointer };
}

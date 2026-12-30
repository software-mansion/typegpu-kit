import { passes, pipelines, targets, text, type Font, type Frame } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import type { View } from './view.ts';

/** A print's size in the sheet that holds them, its picture's side and its margin, in pixels. */
const CARD = d.vec2f(540, 640);
const PHOTO = 484;
const MARGIN = 28;
const PRINTS = 4;
/** Seconds that a new print is held up before it drops into the tray. */
const SHOWN = 1.55;
const DROP = 0.5;

const Print = d.struct({
  at: d.vec2f,
  /** Pixels of the screen that its width takes. */
  wide: d.f32,
  turn: d.f32,
  cell: d.f32,
  /** How far its picture has come up, and how far it is off the table, 0 to 1. */
  developed: d.f32,
  lift: d.f32,
  shown: d.f32,
});
const Crop = d.struct({ middle: d.vec2f, half: d.vec2f, cell: d.f32 });
const Corner = d.struct({ position: d.vec4f, uv: d.vec2f, print: d.u32 });

type Picture = targets.Target<{ format: 'rgba8unorm'; sampled: true }>;

const ease = (t: number) => t * t * (3 - 2 * t);
const settle = (t: number) => 1 + 2.2 * (t - 1) ** 3 + 1.2 * (t - 1) ** 2;

const corner = (index: number) => {
  'use gpu';
  return d.vec2f(d.f32(index & 1), d.f32(index >>> 1));
};

/** The pictures that were taken: each is copied from the viewfinder once, and lands in a tray. */
export function createPrints(root: TgpuRoot, font: Font, picture: Picture) {
  const sheet = targets.create(
    root,
    { width: CARD.x * PRINTS, height: CARD.y },
    { cards: { format: 'rgba8unorm', sampled: true } },
  );
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const crop = root.createUniform(Crop);
  const screen = root.createUniform(d.vec2f);
  const prints = root.createUniform(d.arrayOf(Print, PRINTS));

  const strip = { topology: 'triangle-strip' } as const;
  const exposing = passes.create(root, { color: sheet.cards, shared: [picture], label: 'print' });
  exposing.add(
    passes.drawing({
      label: 'print',
      Vertex: passes.ScreenVertex,
      primitive: strip,
      draw: (commands) => commands.draw(4),
      at: (index) => {
        'use gpu';
        const uv = corner(index);
        const x = (crop.$.cell + uv.x) / PRINTS;
        return passes.ScreenVertex({ position: d.vec4f(x * 2 - 1, 1 - uv.y * 2, 0, 1), uv });
      },
      pixelOf: ({ uv }) => {
        'use gpu';
        const p = uv * CARD;
        const q = (p - MARGIN) / PHOTO;
        const inside = q.x > 0 && q.x < 1 && q.y > 0 && q.y < 1;
        const from = crop.$.middle + (q * 2 - 1) * crop.$.half;
        const seen = std.textureSampleLevel(picture.$, smooth.$, from, 0).xyz;
        const paper = d.vec3f(0.965, 0.95, 0.925);
        return d.vec4f(std.select(paper, seen, inside), 1);
      },
    }),
  );
  const words = text.create(root, font, {
    capacity: 4,
    length: 32,
    label: 'print words',
    place: (position, offset) => {
      'use gpu';
      const p = position.xy + offset * d.vec2f(1, -1);
      const size = d.vec2f(CARD.x * PRINTS, CARD.y);
      return d.vec4f((p.x / size.x) * 2 - 1, 1 - (p.y / size.y) * 2, 0, 1);
    },
  });
  exposing.add(words.drawing);

  /** Prints on the screen, the newest on top. */
  const table = passes.drawing({
    label: 'prints',
    Vertex: Corner,
    primitive: strip,
    blend: pipelines.blend.over,
    draw: (commands) => commands.draw(4, PRINTS),
    at: (index, instance) => {
      'use gpu';
      const print = prints.$[instance];
      const uv = corner(index) * 1.3 - 0.15;
      const local = (uv - 0.5) * CARD * (print.wide / CARD.x);
      const c = std.cos(print.turn);
      const s = std.sin(print.turn);
      const p = print.at + d.vec2f(local.x * c - local.y * s, local.x * s + local.y * c);
      const at = (p / screen.$) * d.vec2f(2, -2) + d.vec2f(-1, 1);
      return Corner({
        position: d.vec4f(std.select(d.vec2f(3), at, print.shown > 0), 0, 1),
        uv,
        print: instance,
      });
    },
    pixelOf: ({ uv, print: index }) => {
      'use gpu';
      const print = prints.$[index];
      const scale = CARD.x / print.wide;
      const p = (uv - 0.5) * CARD;
      const edge = std.saturate(0.5 - sdRoundedBox2d(p, CARD * 0.5, 9) / scale);
      const drop = 20 + 32 * print.lift;
      const shade =
        std.smoothstep(drop, -drop, sdRoundedBox2d(p - d.vec2f(0, drop * 0.5), CARD * 0.5, 9)) *
        (0.5 - 0.15 * print.lift);
      let seen = d.vec3f();
      for (let i = 0; i < 16; i++) {
        const shift = (d.vec2f(d.f32(i & 3), d.f32(i >> 2)) + 0.5) / 4 - 0.5;
        const at = std.clamp(uv * CARD + shift * std.max(scale, 1), d.vec2f(1), CARD - 1);
        const from = d.vec2f((print.cell * CARD.x + at.x) / (CARD.x * PRINTS), at.y / CARD.y);
        seen += std.textureSampleLevel(sheet.cards.$, smooth.$, from, 0).xyz * 0.0625;
      }
      const q = uv * CARD - MARGIN;
      const photo =
        std.step(0, q.x) * std.step(0, q.y) * std.step(q.x, PHOTO) * std.step(q.y, PHOTO);
      const milk = d.vec3f(0.36, 0.3, 0.27) + seen * 0.12;
      seen = std.mix(seen, milk, photo * (1 - print.developed));
      seen *= 1 - 0.06 * std.smoothstep(0, 1, uv.x * 0.4 + uv.y * 0.6);
      return d.vec4f(seen * edge, edge + shade * (1 - edge));
    },
  });

  interface Taken {
    readonly cell: number;
    age: number;
    readonly turn: number;
    readonly shift: number;
  }
  let taken: Taken[] = [];
  let count = 0;
  /** Seconds since the tray began to empty, or 0. */
  let leaving = 0;
  let waiting: { verdict: string; stamp: readonly [string, string] } | undefined;

  return {
    /** Whether the next picture is of the face alone. */
    closer: false,
    drawing: table,
    shared: [sheet.cards] as const,
    /** Takes a picture of the frame that is being drawn, stamped with degrees and a word. */
    take(verdict: string, stamp: readonly [string, string]) {
      waiting = { verdict, stamp };
    },
    /** Copies the viewfinder if a picture of it was asked for. */
    record(frame: Frame, view: View, face: { x: number; y: number }) {
      if (!waiting) return;
      // A picture that is taken while the tray empties stays
      if (leaving > 0) {
        taken = [];
        leaving = 0;
      }
      const cell = count++ % PRINTS;
      taken = [...taken, { cell, age: 0, turn: Math.sin(count * 5.1) * 0.13, shift: count }].slice(
        -PRINTS,
      );
      // From above its crest to below its knees, unless it lies on the ground
      const half = Math.min(this.closer ? 0.17 : 0.36, view.aspect * 0.49);
      const top = Math.min(
        Math.max(face.y / view.size.y - half * (this.closer ? 1.12 : 0.56), 0.01),
        0.98 - half * 2,
      );
      // The part of the texture that the viewfinder was drawn into
      const { region, output } = picture;
      const x0 = region.width / output.props.size[0];
      const y0 = region.height / output.props.size[1];
      crop.write({
        middle: d.vec2f((this.closer ? face.x / view.size.x : 0.5) * x0, (top + half) * y0),
        half: d.vec2f((half / view.aspect) * x0, half * y0),
        cell,
      });
      const { verdict, stamp } = waiting;
      words.write(0, verdict, { em: 63, tracking: -0.03, align: 'left' });
      const { width } = words.write(1, stamp[0], { em: 25, align: 'left' });
      // The font has no degree sign
      words.write(2, 'o', { em: 17, align: 'left' });
      words.write(3, stamp[1], { em: 25, align: 'left' });
      const x = cell * CARD.x + MARGIN + 4;
      const color = d.vec4f(0.36, 0.31, 0.3, 1);
      words.labels.patch({
        0: { position: [x, 558, 0], color: d.vec4f(0.05, 0.04, 0.05, 1) },
        1: { position: [x, 610, 0], color },
        2: { position: [x + width + 2, 602, 0], color },
        3: { position: [x + width + 20, 610, 0], color },
      });
      exposing.record(frame, { clear: false });
      waiting = undefined;
    },
    /** Empties the tray. */
    clear() {
      leaving = 1e-3;
    },
    update(dt: number, view: View) {
      if (leaving > 0) leaving += dt;
      if (leaving > 0.7) {
        taken = [];
        leaving = 0;
      }
      const { scale, size, tray } = view;
      screen.write(d.vec2f(size.x * scale, size.y * scale));
      const small = 96;
      const large = Math.min(size.y * 0.32, size.x * 0.4);
      const rows = Array.from({ length: PRINTS }, (_, k) => {
        const print = taken[k - (PRINTS - taken.length)];
        if (!print) return { ...NONE };
        print.age += dt;
        const pop = settle(Math.min(print.age / 0.42, 1));
        const down = ease(Math.min(Math.max((print.age - SHOWN) / DROP, 0), 1));
        const lift = 1 - down;
        // Held up beside the sitter, or before it on a narrow screen
        const up =
          size.x < 700
            ? { x: size.x * 0.24, y: size.y * 0.7 }
            : { x: large * 0.68, y: size.y * 0.46 };
        const at = {
          x: up.x + (tray.x + Math.sin(print.shift * 2.3) * 5 - up.x) * down,
          y:
            up.y +
            (1 - pop) * size.y * 0.5 +
            (tray.y + Math.cos(print.shift * 3.1) * 4 - up.y) * down +
            leaving * leaving * 420,
        };
        const bounce = Math.exp(-Math.max(print.age - SHOWN - DROP, 0) * 9) * down * 0.1;
        return {
          at: d.vec2f(at.x * scale, at.y * scale),
          wide: (large + (small - large) * down) * (1 + bounce) * scale,
          turn: -0.07 * lift + print.turn * down + (1 - pop) * 0.5,
          cell: print.cell,
          developed: ease(Math.min(Math.max((print.age - 0.12) / 0.36, 0), 1)),
          lift,
          shown: 1,
        };
      });
      prints.write(rows);
    },
  };
}

const NONE = {
  at: d.vec2f(),
  wide: 1,
  turn: 0,
  cell: 0,
  developed: 0,
  lift: 0,
  shown: 0,
};

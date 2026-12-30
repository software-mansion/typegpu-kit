// The chat round the voice message: the sheet it lies on, the other bubbles, and everything written

import { cameras, passes, text, type Font } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { pixelAt } from './block.ts';
import { bubble, CHIP, FLAT, PLATEAU, WAVE, xAt } from './layout.ts';
import type { Light } from './light.ts';
import { INK, PAPER, type Rock } from './rock.ts';
import { WORDS } from './voice.ts';

const SHEET = d.vec3f(0.74, 0.55, 0.37);
const BAR = d.vec3f(0.95, 0.9, 0.82);
export const MINE = d.vec3f(0.012, 0.23, 0.235);
const DARK = d.vec4f(0.12, 0.045, 0.03, 1);
const SOFT = d.vec4f(0.33, 0.17, 0.11, 1);
const LIGHT = d.vec4f(1, 0.97, 0.9, 1);

/** Where the bottom of the flat view lies, and the heights of the bars at its top and bottom. */
export const BOTTOM = 4.2;
const HEADER = 0.92;
/** How far the canyon pushes the thread above it back as it rises. */
export const SLIDE = 4.7;

const Bubble = d.struct({
  middle: d.vec2f,
  half: d.vec2f,
  /** 1 for my side, 0 for hers. */
  mine: d.f32,
  /** 1 for a voice message, with its bars. */
  voice: d.f32,
});

const row = (z: number, half: number, mine: boolean, voice = false, deep = 0.39) => ({
  middle: d.vec2f(mine ? 5 - half : -4.72 + half, z),
  half: d.vec2f(half, deep),
  mine: mine ? 1 : 0,
  voice: voice ? 1 : 0,
});

/** The question, then the thread before it, which tall screens show. */
const BUBBLES = [
  row(-2.42, 2.55, true),
  row(-3.98, 3.4, false, true, 0.5),
  row(-5.08, 0.45, true),
  row(-6.22, 4, false, true, 0.5),
  row(-7.38, 0.45, true),
  row(-8.52, 2.9, false, true, 0.5),
  row(-9.66, 2.75, true),
  row(-10.76, 3.7, false, true, 0.5),
  row(-11.86, 0.45, true),
  row(-13.06, 3.1, false, true, 0.5),
  row(-14.16, 1.6, true),
  row(-15.36, 3.8, false, true, 0.5),
];
/** Moves the older bubbles beyond the bar with her name where there is no room below it. */
export const pastAt = (top: number) => (top + HEADER > -5 ? -3.3 - top : 0);

const REPLY = row(2.3, 0.45, true);
/** The next message, already on its way: nearer the middle than hers are, to stay in view. */
const NEXT = { z: 2.95, half: d.vec2f(1.95, 0.39) };

const Page = d.struct({
  /** Half the flat view's width, and where its top lies. */
  half: d.f32,
  top: d.f32,
  /** How far the thread above has moved back to let the canyon rise. */
  slide: d.f32,
  /** How far back the thread before the question lies. */
  past: d.f32,
  /** How much of the reply's bubble shows. */
  reply: d.f32,
  time: d.f32,
  /** The middle of the bubble that says she records, along x, and how much of it shows. */
  next: d.f32,
  recording: d.f32,
});

/** How a line stands: flat on the chat, on the front of the block, or facing the reader. */
const [LYING, CARVED, FACING] = [0, 1, 2];
const Note = d.struct({
  place: d.vec3f,
  em: d.f32,
  stands: d.u32,
  /** For a word on the rock, how much it has been said. */
  said: d.f32,
  shown: d.f32,
  /** How much larger than written it stands. */
  grown: d.f32,
});

const words = Object.values(WORDS);
const LINES = [
  'title',
  'status',
  'question',
  'length',
  'chip',
  'composer',
  'reply',
  'next',
  'rush',
  'timer',
  'drop',
  'old1',
  'old2',
  'old3',
  'old4',
  'old5',
] as const;
type Line = (typeof LINES)[number];
const indexOf = (name: Line) => LINES.indexOf(name);
const CAPACITY = LINES.length + words.length;
const LENGTH = 28;

export function createThread(root: TgpuRoot, font: Font, options: { light: Light; rock: Rock }) {
  const { light, rock } = options;
  const page = root.createUniform(Page);
  const bubbles = root.createReadonly(d.arrayOf(Bubble, BUBBLES.length), BUBBLES);

  const notes = root.createReadonly(d.arrayOf(Note, CAPACITY));
  const kept = Array.from({ length: CAPACITY }, () => ({
    place: d.vec3f(),
    em: 1,
    stands: LYING,
    said: 0,
    shown: 1,
    grown: 1,
  }));

  /** A bubble's fill at `p` over `under`, in cream or teal, with the bars of a voice message. */
  const bubbled = (
    under: d.v3f,
    p: d.v2f,
    each: d.Infer<typeof Bubble>,
    shown: number,
    pixel: number,
  ) => {
    'use gpu';
    const q = p - each.middle;
    const half = each.half * shown;
    const round = std.min(0.34, half.y);
    const distance = sdRoundedBox2d(q, half, round);
    // It stands a little off the sheet, so the low sun gives it an edge and a shadow
    const sun = light.sun.$.direction;
    const cast = sdRoundedBox2d(
      q + sun.xz * ((FLAT * 0.55) / std.max(sun.y, 0.2)),
      half + 0.02,
      round,
    );
    const shadow =
      std.smoothstep(0.06, -0.06, cast) * std.mix(0.12, 0.5, light.sun.$.desert) * shown;
    let color = under * (1 - shadow);
    let fill = std.mix(PAPER, MINE, each.mine);
    const bar = std.floor(q.x / 0.17);
    const tall =
      0.05 +
      0.24 * std.abs(std.sin(bar * 2.3 + each.middle.y) * std.cos(bar * 0.71 + each.middle.y * 3));
    const across = q.x - (bar + 0.5) * 0.17;
    const ink = std.length(d.vec2f(across, std.max(std.abs(q.y) - tall, 0))) - 0.045;
    const wave = std.step(-half.x + 1.05, q.x) * std.step(q.x, half.x - 1.1);
    const play = std.length(q - d.vec2f(-half.x + 0.52, 0)) - 0.27;
    fill = std.mix(fill, INK, each.voice * std.saturate(0.5 - ink / pixel) * wave * 0.75);
    fill = std.mix(fill, INK, each.voice * std.saturate(0.5 - play / pixel));
    const r = (q - d.vec2f(-half.x + 0.52, 0)) / 0.27;
    const arrow = (std.max(std.abs(r.y) * 0.86 + r.x * 0.5, -r.x) - 0.24) * 0.27;
    fill = std.mix(fill, PAPER, each.voice * std.saturate(0.5 - arrow / pixel));
    color = std.mix(color, fill, std.saturate(0.5 - distance / pixel));
    return color;
  };

  const Vertex = d.struct({ position: d.vec4f, world: d.vec3f });
  const sheet = passes.drawing({
    label: 'chat',
    draw: (pass) => pass.draw(6),
    Vertex,
    at: (index) => {
      'use gpu';
      const corner = d.vec2f(d.f32(index % 2), d.f32(std.intdiv(index + 1, 3) % 2)) * 2 - 1;
      const world = d.vec3f(corner.x * 60, 0, corner.y * 60);
      return Vertex({ position: cameras.toClip(world), world });
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const p = world.xz;
      const pixel = pixelAt(world);
      const desert = light.sun.$.desert;
      const broad = rock.noise(p * 0.06 + 0.2);
      const fine = rock.noise(p * 0.55);
      // Sand once the sun is low: wind ripples and drifts
      const drift = rock.noise(d.vec2f(p.x * 0.09 + p.y * 0.05, p.y * 0.16));
      const waves =
        std.sin((p.y * 1.0 + p.x * 0.42 + drift.x * 0.5) * 15) * std.saturate(0.03 / pixel);
      const normal = std.normalize(
        d.vec3f(fine.y * 0.05 + waves * 0.035 + drift.w * 0.1, 1, fine.x * 0.05 + waves * 0.085) *
          d.vec3f(desert, 1, desert),
      );
      let color = SHEET * (1 + (broad.x * 0.1 + fine.y * 0.05) * desert);
      const above = p + d.vec2f(0, page.$.slide);
      for (let i = d.u32(0); i < BUBBLES.length; i++) {
        const past = std.select(page.$.past, 0, i === 0);
        color = bubbled(color, above + d.vec2f(0, past), bubbles.$[i], d.f32(1), pixel);
      }
      color = bubbled(
        color,
        p,
        Bubble({ middle: d.vec2f(REPLY.middle), half: d.vec2f(REPLY.half), mine: 1, voice: 0 }),
        page.$.reply,
        pixel,
      );

      color = bubbled(
        color,
        p,
        Bubble({
          middle: d.vec2f(page.$.next, NEXT.z),
          half: d.vec2f(NEXT.half),
          mine: 0,
          voice: 0,
        }),
        page.$.recording,
        pixel,
      );
      const lamp = std.length(p - d.vec2f(page.$.next - NEXT.half.x + 0.45, NEXT.z)) - 0.13;
      const pulse = 0.55 + 0.45 * std.cos(page.$.time * 7);
      color = std.mix(color, INK, std.saturate(0.5 - lamp / pixel) * page.$.recording * pulse);

      // The bar with her name, and the field at the bottom
      const under = page.$.top + HEADER;
      const bar = std.abs(above.y - under + HEADER / 2) - HEADER / 2;
      const header = std.saturate(0.5 - bar / pixel);
      color *= 1 - std.smoothstep(0.1, 0, bar) * 0.12;
      color = std.mix(color, BAR, header);
      const face = above - d.vec2f(-page.$.half + 0.95, page.$.top + HEADER / 2);
      color = std.mix(color, INK, header * std.saturate(0.5 - (std.length(face) - 0.31) / pixel));
      const field = sdRoundedBox2d(
        p - d.vec2f(0, BOTTOM - 0.5),
        d.vec2f(page.$.half - 0.6, 0.33),
        0.33,
      );
      color = std.mix(color, BAR, std.saturate(0.5 - field / pixel) * (1 - desert));

      const reach = light.resting(world.xz);
      // The voice message's own thin shadow, while it lies flat
      const soft = std.smoothstep(0.1, -0.02, bubble(p - d.vec2f(0, 0.05))) * 0.16 * (1 - desert);
      // The desert falls away into dusk round the block
      const far = p / d.vec2f(9.5, 7.5);
      const dusk = std.mix(
        d.vec3f(1),
        d.vec3f(0.42, 0.3, 0.36),
        std.smoothstep(0.55, 1.5, std.length(far)) * desert,
      );
      return d.vec4f(color * light.falling(normal, reach) * dusk * (1 - soft), 1);
    },
  });

  const place = (_position: d.v3f, along: d.v2f, glyph: text.Placed) => {
    'use gpu';
    const note = notes.$[glyph.label];
    const offset = along * note.grown;
    let world = note.place + d.vec3f(offset.x, 0, -offset.y);
    if (note.stands === CARVED) {
      world = note.place + d.vec3f(offset, 0);
    }
    if (note.stands === FACING) {
      const eye = cameras.current.$;
      world = note.place + eye.right * offset.x + eye.up * offset.y;
    }
    const clip = cameras.toClip(world);
    // Just before what it is written on
    return d.vec4f(clip.xy, clip.z - 0.0004 * clip.w, clip.w);
  };

  const shade = (fragment: text.Fragment) => {
    'use gpu';
    const note = notes.$[fragment.label];
    const inside = std.saturate(fragment.distance + 0.5);
    const slope = d.vec2f(std.dpdx(fragment.distance), std.dpdy(fragment.distance));
    const local = fragment.local * note.em;
    if (note.stands === CARVED) {
      // Cut into the face: the lip above and towards the sun is dark, the one across from it bright
      const world = note.place + d.vec3f(local, 0);
      const lit = light.falling(d.vec3f(0, 0, 1), light.reaching(world, d.vec3f(0, 0, 1)));
      const depth = std.smoothstep(0, 5, fragment.distance);
      const lip = std.dot(slope, d.vec2f(0.55, 0.83)) * (1 - depth);
      const chalk = std.mix(d.vec3f(0.13, 0.035, 0.02), d.vec3f(1, 0.93, 0.8), note.said);
      const cut = chalk * lit * (1 - std.saturate(lip) * 0.65) + lit * std.saturate(-lip) * 0.4;
      const alpha = inside * note.shown * std.min(note.said * 1.4, 1);
      return d.vec4f(cut * alpha, alpha);
    }
    const world = note.place + d.vec3f(local.x, 0, -local.y);
    let lit = d.vec3f(1);
    if (note.stands === LYING) {
      lit = light.falling(d.vec3f(0, 1, 0), light.reaching(world, d.vec3f(0, 1, 0)));
    }
    const alpha = fragment.color.w * inside * note.shown;
    // What hangs in the air has a dark edge, to read before the sunlit cloud
    const halo = std.saturate(fragment.distance / 7 + 1) * 0.6 * std.step(1.5, d.f32(note.stands));
    const behind = halo * halo * note.shown * (1 - inside);
    return d.vec4f(
      fragment.color.xyz * lit * alpha + d.vec3f(0.03, 0.03, 0.06) * behind,
      alpha + behind,
    );
  };

  const set = text.create(root, font, {
    capacity: CAPACITY,
    length: LENGTH,
    place,
    shade,
    label: 'words',
  });
  const written: string[] = [];
  const line = (
    index: number,
    said: string,
    style: { em: number; align?: 'left' | 'center' | 'right'; color?: d.v4f; tracking?: number },
  ) => {
    if (written[index] === said) return;
    written[index] = said;
    const { em, align = 'left', color = DARK, tracking = -0.015 } = style;
    set.write(index, said, { em, align, baseline: 'middle', tracking });
    set.labels.patch({ [index]: { color, position: d.vec3f() } });
    kept[index]!.em = em;
  };

  line(indexOf('title'), 'Mum', { em: 0.36 });
  line(indexOf('question'), 'what time is dinner?', { em: 0.42, color: LIGHT, align: 'center' });
  line(indexOf('composer'), 'Message', { em: 0.3, color: SOFT });
  line(indexOf('reply'), 'k', { em: 0.44, color: LIGHT, align: 'center' });
  line(indexOf('next'), 'recording audio…', { em: 0.4 });
  line(indexOf('drop'), 'k', { em: 0.4, color: LIGHT, align: 'center' });
  const olds = [
    ['old1', 'k', 2],
    ['old2', 'k', 4],
    ['old3', 'you can just type it', 6],
    ['old4', 'k', 8],
    ['old5', 'hi mum', 10],
  ] as const;
  for (const [name, said] of olds) {
    line(indexOf(name), said, { em: 0.42, color: LIGHT, align: 'center' });
  }
  for (const [i, word] of words.entries()) {
    const index = LINES.length + i;
    line(index, word.text, {
      em: word.tall / font.data.capHeight,
      align: 'center',
      tracking: -0.02,
    });
    kept[index]!.stands = CARVED;
  }

  return {
    page,
    sheet,
    words: set.drawing,
    line: (name: Line, said: string, style: Parameters<typeof line>[2]) =>
      line(indexOf(name), said, style),
    /** Places what moves: `front` gives the height of the block's front edge along x. */
    write(state: {
      half: number;
      top: number;
      open: number;
      /** How far the block's far end, under the chip, has risen. */
      end: number;
      share: number;
      next: number;
      recording: number;
      front: (x: number) => number;
      timer: readonly [number, number, number];
      timerShown: number;
      /** How freshly the chip was tapped. */
      tapped: number;
      /** How far the thread above moves back, open, and the seconds since the speed changed. */
      slide: number;
      changed: number;
      /** Seconds since the last word was reached. */
      arrived: number;
      reply: number;
      drop: readonly [number, number, number] | undefined;
    }) {
      const at = (name: Line) => kept[indexOf(name)]!;
      const { half, top, open } = state;
      const back = state.slide * open;
      at('title').place = d.vec3f(-half + 1.45, 0, top - back + HEADER / 2 - 0.13);
      at('status').place = d.vec3f(-half + 1.45, 0, top - back + HEADER / 2 + 0.2);
      at('question').place = d.vec3f(BUBBLES[0]!.middle.x, 0, BUBBLES[0]!.middle.y - back);
      for (const [name, , held] of olds) {
        const { middle } = BUBBLES[held]!;
        const z = middle.y - pastAt(top);
        at(name).place = d.vec3f(middle.x, 0, z - back);
        // Lines above the view's top would show through the bar with her name
        at(name).shown = z > top + HEADER + 0.3 || z < top - 0.3 ? 1 : 0;
      }
      at('drop').shown = state.drop ? 1 : 0;
      if (state.drop) at('drop').place = d.vec3f(...state.drop);
      at('drop').stands = FACING;
      at('composer').place = d.vec3f(-half + 0.95, 0, BOTTOM - 0.5);
      const plateau = FLAT + (PLATEAU + 0.03 - FLAT) * state.end;
      at('chip').grown = 1 + state.tapped * 0.45;
      at('chip').place = d.vec3f(CHIP.x, plateau, CHIP.z);
      at('length').place = d.vec3f(CHIP.x + 0.3, plateau, CHIP.z + 0.5);
      at('reply').place = d.vec3f(REPLY.middle.x, 0, REPLY.middle.y);
      at('reply').shown = state.reply;
      at('composer').shown = 1 - open;
      at('next').place = d.vec3f(state.next - NEXT.half.x + 0.75, 0, NEXT.z);
      at('next').shown = state.recording;
      at('timer').place = d.vec3f(...state.timer);
      // The new speed jumps off the storm, large enough for a phone
      const rush = Math.min(state.changed / 0.8, 1);
      const [timerX, timerY, timerZ] = state.timer;
      at('rush').place = d.vec3f(timerX + 1.25, timerY + 0.45 * rush, timerZ);
      at('rush').stands = FACING;
      at('rush').shown = (1 - rush ** 3) * state.timerShown;
      at('rush').grown = 1 + 0.5 * Math.exp(-state.changed * 14);
      at('timer').stands = FACING;
      at('timer').shown = state.timerShown;
      for (const [i, word] of words.entries()) {
        const note = kept[LINES.length + i]!;
        const x = Math.min(xAt(word.at), WAVE.to + 0.35);
        const face = state.front(x);
        note.place = d.vec3f(x, Math.max(face * word.high, 0), 1.752);
        note.shown = open ** 3;
        const said = Math.min(Math.max((state.share - word.said) / 0.03, 0), 1);
        // What is being said stands in the light, and the answer is left alone in it
        const last = i === words.length - 1;
        const after = words.slice(i + 1).find((other) => other.tall > 0.25)?.said ?? 2;
        const past = Math.min(Math.max((state.share - after) / 0.05, 0), 1);
        if (last)
          note.grown = 1 + 0.3 * Math.exp(-state.arrived * 6) * Math.cos(state.arrived * 14);
        note.said = last ? said * 1.6 : said * (1 - past * 0.62);
      }
      notes.write(kept);
    },
  };
}

export type Thread = ReturnType<typeof createThread>;

// Everything written: on the chat, cut into the rock, and hanging in the air by the storm

import { cameras, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { BOTTOM, BUBBLES, HEADER, NEXT, pastAt, REPLY } from './chat.ts';
import { CHIP, FLAT, PLATEAU, WAVE, xAt } from './layout.ts';
import type { Light } from './light.ts';
import { WORDS } from './voice.ts';

const DARK = d.vec4f(0.12, 0.045, 0.03, 1);
const SOFT = d.vec4f(0.33, 0.17, 0.11, 1);
const LIGHT = d.vec4f(1, 0.97, 0.9, 1);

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

export function createThread(root: TgpuRoot, font: Font, light: Light) {
  const notes = root.createReadonly(d.arrayOf(Note, CAPACITY));
  const kept = Array.from({ length: CAPACITY }, () => ({
    place: d.vec3f(),
    em: 1,
    stands: LYING,
    said: 0,
    shown: 1,
    grown: 1,
  }));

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
      // Shade round what is being said, to read it at a glance
      const dusk = std.saturate(fragment.distance / 9 + 1);
      const now = std.smoothstep(0.5, 1, note.said) * note.shown;
      const behind = dusk * dusk * 0.62 * now * (1 - inside);
      return d.vec4f(cut * alpha + d.vec3f(0.05, 0.012, 0.004) * behind, alpha + behind);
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
      /** How far the question has moved aside, along x. */
      aside: number;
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
      at('question').place = d.vec3f(
        BUBBLES[0]!.middle.x + state.aside,
        0,
        BUBBLES[0]!.middle.y - back,
      );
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
      const nextX = state.next - (NEXT.half.x - 0.75) * state.recording;
      at('next').place = d.vec3f(nextX, 0, NEXT.z);
      at('next').grown = state.recording;
      at('next').shown = state.recording;
      at('timer').place = d.vec3f(...state.timer);
      // The new speed jumps off the storm, large enough for a phone
      const rush = Math.min(state.changed / 0.8, 1);
      const [timerX, timerY, timerZ] = state.timer;
      at('rush').place = d.vec3f(timerX + 1.25, timerY + 0.22 * rush, timerZ);
      at('rush').stands = FACING;
      at('rush').shown = (1 - rush ** 2) * state.timerShown;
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
        note.said = last ? said * 1.6 : said * (1 - past * 0.84);
      }
      notes.write(kept);
    },
  };
}

export type Thread = ReturnType<typeof createThread>;

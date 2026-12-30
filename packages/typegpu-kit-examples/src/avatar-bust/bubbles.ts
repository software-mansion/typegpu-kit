// What a member says out loud: a speech bubble that pops up by its head, over everything else

import { passes, pipelines, text, type Font, type Scope } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import type { Layout } from './layout.ts';
import type { Look } from './print.ts';

/** A bubble: its tail's tip in pixels, how far it has popped up, and its size in points. */
const Bubble = d.struct({ tip: d.vec3f, size: d.vec2f });
const Flat = d.struct({ position: d.vec4f, local: d.vec2f, index: d.u32 });

const LENGTH = 16;
/** Points per em of the words, against the names'. */
const LOUD = 1.25;
/** The room round the words in em, and the outline's width in points. */
const PADDING = [0.8, 0.52] as const;
const LINE = 1.75;

export interface Speech {
  /** How large it is said, 1 for the names' size and a bit. */
  readonly loud: number;
  /** What it says, or none. */
  readonly words: string | undefined;
  /** Where it says it from, in pixels. */
  readonly x: number;
  readonly y: number;
}

/** Bubbles for `count` members. */
export function createBubbles(
  root: Scope,
  font: Font,
  look: TgpuUniform<typeof Look>,
  count: number,
) {
  const bubbles = root.createUniform(d.arrayOf(Bubble, count));
  const words = text.create(root, font, {
    capacity: count,
    length: LENGTH,
    place: text.screen,
    label: 'speech',
  });
  const held = Array.from({ length: count }, () => ({ said: '', written: '', width: 0, grown: 0 }));
  let open = false;

  const drawing = passes.drawing({
    label: 'speech bubbles',
    Vertex: Flat,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const b = bubbles.$[instanceIndex];
      const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
      // Points from the tail's tip, y up, with room for the outline
      const local = corner * (b.size + d.vec2f(12, 12 + b.size.y * 0.3)) - d.vec2f(6, 6);
      const at = b.tip.xy + d.vec2f(local.x, -local.y) * b.tip.z * look.$.scale;
      const clip = (at / look.$.size) * 2 - 1;
      return Flat({ position: d.vec4f(clip.x, -clip.y, 0, 1), local, index: instanceIndex });
    },
    pixelOf: ({ local, index }) => {
      'use gpu';
      const b = bubbles.$[index];
      const size = b.size;
      const tail = size.y * 0.3;
      const half = size / 2;
      const round = half.y;
      const q = std.abs(local - d.vec2f(half.x, half.y + tail)) - half + round;
      const box = std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - round;
      // The tail: a wedge from the tip into the bubble
      const along = std.saturate(local.y / (tail * 2.4));
      const wedge = std.abs(local.x - along * half.y * 0.85) - along * half.y * 0.42;
      const near = std.min(box, std.max(wedge, std.max(-local.y, local.y - tail * 2.4)));
      const pixels = near * b.tip.z * look.$.scale;
      const outer = std.saturate(0.5 - pixels + LINE * look.$.scale);
      const color = std.mix(look.$.ink.rgb, look.$.marble.rgb, std.saturate(0.5 - pixels));
      return d.vec4f(color, 1) * outer;
    },
    interpolate: { local: 'linear' },
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (pass) => {
      if (open) pass.draw(4, count);
    },
  });

  return {
    /** The bubbles, then the words in them. */
    drawings: [drawing, words.drawing] as const,

    /** Pops up a bubble for each member that says something, and lets go of the rest. */
    say(
      speeches: readonly Speech[],
      layout: Layout,
      pixelRatio: number,
      ink: readonly number[],
      dt: number,
    ) {
      let popped = false;
      const rows = held.map((bubble, i) => {
        const speech = speeches[i]!;
        const em = Math.max(layout.type, 9) * LOUD * speech.loud;
        const high = em * (1 + PADDING[1] * 2);
        if (speech.words) bubble.said = speech.words;
        const want = speech.words ? 1 : 0;
        bubble.grown += (want - bubble.grown) * (1 - Math.exp(-(want ? 20 : 26) * dt));
        if (bubble.grown < 0.02) bubble.grown = 0;
        // The words grow with their bubble
        const size = Math.round(bubble.grown * 16) / 16;
        const shown = size > 0.3 ? bubble.said : '';
        const key = `${bubble.said} ${em * size}`;
        if (shown ? bubble.written !== key : bubble.written) {
          const set = words.write(i, shown, { em: em * size || 1, baseline: 'middle' });
          if (shown) bubble.width = set.width / size;
          bubble.written = shown && key;
        } else if (bubble.grown > 0 && !shown) {
          bubble.width = bubble.said.length * em * 0.55;
        }
        if (bubble.grown > 0) popped = true;
        const wide = Math.max(bubble.width + em * PADDING[0] * 2, high);
        // Inside the picture, whatever it hangs from
        const x = Math.min(speech.x, layout.width - (wide + 8) * pixelRatio);
        const y = Math.max(speech.y, (high * 1.3 + 8) * pixelRatio);
        if (shown) {
          const grown = bubble.grown * pixelRatio;
          const middle = y - high * (0.3 + 0.5) * grown;
          const position = [x + (wide / 2) * grown, middle, 0] as [number, number, number];
          words.labels.patch({ [i]: { position, color: [ink[0]!, ink[1]!, ink[2]!, 1] } });
        }
        return { tip: d.vec3f(x, y, bubble.grown), size: d.vec2f(wide, high) };
      });
      if (popped || open) bubbles.write(rows);
      open = popped;
    },
  };
}

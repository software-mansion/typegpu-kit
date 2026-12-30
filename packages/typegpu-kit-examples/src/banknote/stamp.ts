// The verdict: a rubber stamp the sitter has brought down on the note

import { cameras, text, type Font } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { cover, stroke } from './engrave.ts';
import type { Placed } from './layout.ts';
import { riseAt } from './paper.ts';

const Stamp = d.struct({
  at: d.vec2f,
  half: d.vec2f,
  /** Its slant's cosine and sine, its size and how much of it shows. */
  slant: d.vec2f,
  size: d.f32,
  shown: d.f32,
});

const SLANT = 0.2;
const EM = 0.13;
/** Seconds it falls for, stays and fades. */
const [FALL, STAY, FADE] = [0.13, 2.4, 0.35];

export function createStamp(root: TgpuRoot, font: Font) {
  const state = root.createUniform(Stamp);
  const now = {
    at: d.vec2f(),
    half: d.vec2f(0.1, 0.1),
    slant: d.vec2f(Math.cos(SLANT), Math.sin(SLANT)),
    size: 1,
    shown: 0,
  };
  let age = Infinity;

  const place = (_position: d.v3f, offset: d.v2f, _glyph: text.Placed) => {
    'use gpu';
    const s = state.$;
    const turned = d.vec2f(
      offset.x * s.slant.x - offset.y * s.slant.y,
      offset.x * s.slant.y + offset.y * s.slant.x,
    );
    const q = s.at + turned * s.size;
    return cameras.current.$.viewProjection * d.vec4f(q, riseAt(q), 1);
  };
  const shade = (fragment: text.Fragment) => {
    'use gpu';
    const alpha = std.saturate(fragment.distance + 0.5) * state.$.shown;
    return d.vec4f(fragment.color.xyz * alpha, alpha);
  };
  const words = text.create(root, font, { capacity: 1, length: 16, place, shade });

  /** How much of the paper the stamp clears at `q`, and how much its border inks. */
  const stampAt = (q: d.v2f, pixel: number) => {
    'use gpu';
    const s = state.$;
    if (s.shown <= 0) {
      return d.vec2f();
    }
    const from = (q - s.at) / s.size;
    const local = d.vec2f(
      from.x * s.slant.x + from.y * s.slant.y,
      from.y * s.slant.x - from.x * s.slant.y,
    );
    const edge = (sdRoundedBox2d(local, s.half, 0.022) * s.size) / pixel;
    const wide = (0.011 * s.size) / pixel;
    const border = stroke(std.abs(edge + wide * 1.4), wide);
    const inner = stroke(std.abs(edge + wide * 4.2), wide * 0.3);
    return d.vec2f(cover(-edge + wide), std.max(border, inner)) * s.shown;
  };

  return {
    stampAt,
    drawing: words.drawing,

    arrange({ stamp }: Placed) {
      now.at = stamp;
      state.write(now);
    },

    ink(color: d.v3f) {
      words.labels.patch({ 0: { color: d.vec4f(color, 1) } });
    },

    /** Brings the stamp down on the note `delay` seconds from now. */
    strike(verdict: string, delay: number) {
      const { width } = words.write(0, verdict, { em: EM, baseline: 'middle', tracking: 0.06 });
      now.half = d.vec2f(width / 2 + 0.065, 0.1);
      age = FALL - delay;
    },

    /** Lets it fade, if it is down. */
    lift() {
      if (age > FALL) age = Math.max(age, FALL + STAY);
    },

    update(dt: number) {
      if (age > FALL + STAY + FADE) return;
      const still = age > FALL && age + dt < FALL + STAY;
      age += dt;
      if (still) return;
      const fallen = Math.min(Math.max(age / FALL, 0), 1);
      now.size = 1 + (1 - fallen * fallen) * 1.1;
      now.shown =
        Math.min(fallen * 1.4, 1) * Math.min(Math.max((FALL + STAY + FADE - age) / FADE, 0), 1);
      state.write(now);
    },
  };
}

export type Stamp = ReturnType<typeof createStamp>;

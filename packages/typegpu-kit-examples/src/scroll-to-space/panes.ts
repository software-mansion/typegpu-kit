import { pipelines } from '@typegpu/kit';
import { d, std, type TgpuRenderCommands, type TgpuUniform } from 'typegpu';
import { TALL } from './page.ts';

/** Height of the browser's bar and width of the scroll bar, in points of an 800 point screen. */
export const BAR = 38;
export const TRACK = 24;
export const THUMB = 74;

export const Screen = d.struct({
  size: d.vec2f,
  scale: d.f32,
  pressed: d.f32,
  cursor: d.vec2f,
  shown: d.f32,
  heat: d.f32,
  /** Height of the thumb's middle, and how far it is stretched by its speed. */
  thumb: d.f32,
  stretch: d.f32,
  time: d.f32,
  /** How much the read-out has grown, and how bright the thumb trails as it leaves the air. */
  rise: d.f32,
  beyond: d.f32,
  /** Screens the page is scrolled, and how far the note that it saved has come up, 0 to 1. */
  at: d.f32,
  told: d.f32,
  /** Half the width of that note in points, and how many times larger it is drawn. */
  note: d.vec2f,
  /** Half the width of the read-out, and of the address, in points. */
  halves: d.vec2f,
});
const Spot = d.struct({ position: d.vec4f });

export const cover = (gap: number, soft: number) => {
  'use gpu';
  return std.saturate(0.5 - gap / soft);
};

/** What every part of the browser is drawn with: a box of the screen, blended over the page. */
export function panes(screen: TgpuUniform<typeof Screen>) {
  const boxed = (index: number, low: d.v2f, high: d.v2f) => {
    'use gpu';
    const at = std.mix(low, high, d.vec2f(d.f32(index & 1), d.f32(index >>> 1))) / screen.$.size;
    return Spot({ position: d.vec4f(at.x * 2 - 1, 1 - at.y * 2, 0, 1) });
  };
  const over = {
    Vertex: Spot,
    primitive: { topology: 'triangle-strip' },
    blend: pipelines.blend.over,
    draw: (commands: TgpuRenderCommands) => commands.draw(4),
  } as const;
  return { boxed, over };
}

/** The scroll bar's thumb on a bar `tall` points high: where it is, and where a finger drags it. */
export function thumbOn(tall: number) {
  const top = BAR + 6 + THUMB / 2;
  const bottom = tall - 6 - THUMB / 2;
  const thumb = {
    /** The middle of the thumb for a page scrolled `at` screens. */
    middle: (at: number) => bottom + (top - bottom) * (at / TALL),
    /** Screens from the thumb of a page scrolled `at` to a finger at `y`, or 0 beside the thumb. */
    grip(y: number, at: number) {
      const away = y - thumb.middle(at);
      return Math.abs(away) < THUMB / 2 + 4 ? (away / (top - bottom)) * TALL : 0;
    },
    /** The screens scrolled where the thumb is dragged to `y`, held `grip` off its middle. */
    scrolled: (y: number, grip: number) =>
      Math.min(Math.max(((bottom - y) / (bottom - top)) * TALL - grip, 0), TALL),
  };
  return thumb;
}

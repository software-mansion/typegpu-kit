// The chat as a sheet: her voice messages, my answers, the bar with her name, and sand once it opens

import { cameras, passes } from '@typegpu/kit';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';
import { pixelAt } from './block.ts';
import { bubble, FLAT } from './layout.ts';
import type { Light } from './light.ts';
import { INK, PAPER, type Rock } from './rock.ts';

const SHEET = d.vec3f(0.74, 0.55, 0.37);
const BAR = d.vec3f(0.95, 0.9, 0.82);
export const MINE = d.vec3f(0.012, 0.23, 0.235);

/** Where the bottom of the flat view lies, and the heights of the bars at its top and bottom. */
export const BOTTOM = 4.2;
export const HEADER = 0.92;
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
export const BUBBLES = [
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

export const REPLY = row(2.3, 0.45, true);
/** The next message, already on its way: nearer the middle than hers are, to stay in view. */
export const NEXT = { z: 2.95, half: d.vec2f(1.95, 0.39) };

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
  /** How far the question has moved aside, along x. */
  aside: d.f32,
  /** The middle of the bubble that says she records, along x, and how much of it shows. */
  next: d.f32,
  recording: d.f32,
});

export function createChat(root: TgpuRoot, options: { light: Light; rock: Rock }) {
  const { light, rock } = options;
  const page = root.createUniform(Page);
  const bubbles = root.createReadonly(d.arrayOf(Bubble, BUBBLES.length), BUBBLES);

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
        const aside = std.select(d.f32(0), page.$.aside, i === 0);
        color = bubbled(color, above + d.vec2f(-aside, past), bubbles.$[i], d.f32(1), pixel);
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
      const pulse = 0.75 + 0.25 * std.cos(page.$.time * 7);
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

  return { page, sheet };
}

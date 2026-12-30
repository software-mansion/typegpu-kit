import { passes, pipelines, tone } from '@typegpu/kit';
import { linearToSrgb } from '@typegpu/color';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import type { createField } from './field.ts';
import { GAP, PAD, ramp, ROWS, STRIPS, SWATCHES, TRACK } from './layout.ts';
import { CELLS, GREEN, type Mix } from './mix.ts';
import type { Pick } from './pick.ts';
import { createPoster } from './poster.ts';
import { Sheet } from './sheet.ts';
import { BEADS } from './story.ts';

/** How far the cards stand off the page, in units, and their corners. */
const THICK = 15;
const ROUND = 14;
const SHADOW_STEPS = 28;

/** The outline of the pointer, from its tip. */
const ARROW = tgpu.const(d.arrayOf(d.vec2f, 7), [
  d.vec2f(0, 0),
  d.vec2f(0, 17.2),
  d.vec2f(4.1, 13.4),
  d.vec2f(6.9, 19.8),
  d.vec2f(9.7, 18.6),
  d.vec2f(6.9, 12.3),
  d.vec2f(12.4, 12.1),
]);

const boxAt = tgpu.fn(
  [d.vec2f, d.vec4f, d.f32],
  d.f32,
)((p, box, round) => {
  'use gpu';
  const half = box.zw * 0.5;
  return sdRoundedBox2d(p - box.xy - half, half, round);
});

const arrowAt = (p: d.v2f) => {
  'use gpu';
  let near = d.f32(1e6);
  let side = d.f32(1);
  for (let i = 0; i < 7; i++) {
    const a = d.vec2f(ARROW.$[i]);
    const b = d.vec2f(ARROW.$[(i + 6) % 7]);
    const along = b - a;
    const from = p - a;
    const off = from - along * std.saturate(std.dot(from, along) / std.dot(along, along));
    near = std.min(near, std.dot(off, off));
    const over = p.y >= a.y;
    const under = p.y < b.y;
    const left = along.x * from.y > along.y * from.x;
    if ((over && under && left) || (!over && !under && !left)) {
      side *= -1;
    }
  }
  return side * std.sqrt(near);
};

/** `color` at `alpha` over `under`, premultiplied. */
const over = (under: d.v4f, color: d.v3f, alpha: number) => {
  'use gpu';
  return d.vec4f(color, 1) * alpha + under * (1 - alpha);
};

/** Draws the whole sheet in one triangle, and what flies over its text in another. */
export function createPage(
  { fieldAt }: ReturnType<typeof createField>,
  mix: Mix,
  pick: Pick,
  sheet: TgpuUniform<typeof Sheet>,
) {
  const mixed = mix.mixed;
  const strips = mix.strips;
  const posterAt = createPoster(mix, sheet);

  const placeOf = (uv: d.v2f) => {
    'use gpu';
    return uv * sheet.$.size + sheet.$.origin;
  };

  /** How much of the sun a card keeps from the page at `p`: a swept shadow that softens as it runs. */
  const shadowOf = (p: d.v2f, box: d.v4f, round: number) => {
    'use gpu';
    const run = std.clamp(THICK / std.tan(std.max(sheet.$.rise, 0.03)), 6, 210);
    const way = d.vec2f((0.5 - sheet.$.sun.x) * 1.7, 1) * run;
    let most = d.f32(0);
    for (let i = 0; i < SHADOW_STEPS; i++) {
      // Closer steps near the card, where the edge is sharp
      const t = std.pow((d.f32(i) + 0.5) / SHADOW_STEPS, 1.6);
      const soft = 1.5 + t * run * 0.16;
      const apart = boxAt(p - way * t, box, round);
      most = std.max(most, ramp(soft, -soft, apart) * (1 - t * 0.35));
    }
    return most * ramp(-0.012, 0.03, sheet.$.rise);
  };

  /** The panel under its field: the chip, the strips and the swatches. */
  const controlsAt = (p: d.v2f) => {
    'use gpu';
    const wide = sheet.$.panel.z;
    const q = d.vec2f(p.x, p.y - sheet.$.field);
    const px = 0.6 / sheet.$.unit;
    const ink = mixed.$.inks[0].xyz;
    let color = d.vec3f(mixed.$.panel);

    // The picked colour
    const chip = std.length(q - d.vec2f(PAD + 23, ROWS.chip)) - 23;
    color = std.mix(color, pick.colors.$[0].xyz, ramp(px, -px, chip));
    color = std.mix(color, ink, ramp(0.5 + px, 0.5 - px, std.abs(chip)) * 0.14);

    // The dropper, drawn as a drop
    const drop = q - d.vec2f(wide - PAD - 13, ROWS.chip + 4);
    const tip = std.saturate((drop.y + 15) / 15);
    const width = std.select(8.5 * std.pow(tip, 0.8), 8.5, drop.y > 0);
    const tear = std.select(std.abs(drop.x) - width, std.length(drop) - 8.5, drop.y > 0);
    const inside = ramp(px, -px, tear) * std.step(-15, drop.y);
    color = std.mix(color, ink, inside * 0.9);
    color = std.mix(color, pick.colors.$[0].xyz, ramp(px, -px, tear + 2) * std.step(-10, drop.y));

    for (let i = 0; i < STRIPS; i++) {
      const y = ROWS.strips + d.f32(i) * ROWS.apart;
      if (std.abs(q.y - y) < 14.5) {
        const track = wide - TRACK.from - TRACK.to;
        const bar = sdRoundedBox2d(
          q - d.vec2f(TRACK.from + track / 2, y),
          d.vec2f(track / 2, 5.5),
          5.5,
        );
        const t = std.saturate((q.x - TRACK.from - 5.5) / (track - 11)) * (CELLS - 1);
        const cell = d.u32(std.min(std.floor(t), CELLS - 2));
        const row = d.u32(i) * CELLS + cell;
        const shown = std.mix(strips.$[row].xyz, strips.$[row + 1].xyz, t - d.f32(cell));
        color = std.mix(color, shown, ramp(px, -px, bar));
        const x = TRACK.from + 5.5 + (track - 11) * sheet.$.knobs[i];
        const knob = std.length(q - d.vec2f(x, y)) - 9 - sheet.$.held[i] * 2;
        color *= 1 - ramp(5, 0, knob - 0.5) * 0.28;
        color = std.mix(color, d.vec3f(1), ramp(px, -px, knob));
        color = std.mix(color, shown, ramp(px, -px, knob + 3));
      }
    }

    const each = (wide - PAD * 2 - GAP * (SWATCHES - 1)) / SWATCHES;
    for (let i = 0; i < SWATCHES; i++) {
      const rung = sheet.$.rung[i];
      const half = d.vec2f(each, ROWS.high) / 2;
      const middle = d.vec2f(PAD + half.x + d.f32(i) * (each + GAP), ROWS.swatches + half.y);
      const swell = d.vec2f(rung.x, -rung.x) * 5;
      const swatch = sdRoundedBox2d(q - middle, half + swell, 9);
      color = std.mix(color, mixed.$.palette[i].xyz, ramp(px, -px, swatch));
      // A hairline keeps a white swatch apart from a white panel
      color = std.mix(color, ink, ramp(0.5 + px, 0.5 - px, std.abs(swatch)) * 0.14);
      // A swatch that holds a bead wears a dot
      const held = std.length(q - middle - d.vec2f(0, half.y + 10)) - 2.5;
      color = std.mix(color, ink, ramp(px, -px, held) * rung.y);
    }
    return color;
  };

  /** A comment's bubble over `under`: its sharp corner, low or high, points at what it is about. */
  const bubbleOver = (under: d.v3f, p: d.v2f, box: d.v4f, open: number, low: boolean) => {
    'use gpu';
    const px = 0.6 / sheet.$.unit;
    const cast = boxAt(p - d.vec2f(0, 6), box, 14);
    if (open < 0.01 || cast > 26) {
      return d.vec3f(under);
    }
    const down = std.select(p.y - box.y, box.y + box.w - p.y, low);
    const corner = std.max(box.x - p.x, -down);
    const sharp = p.x < box.x + 14 && down < 14;
    const edge = std.select(boxAt(p, box, 14), corner, sharp);
    let color = under * (1 - ramp(18, -8, cast) * 0.2 * open);
    color = std.mix(color, mixed.$.panel, ramp(px, -px, edge) * open);
    const round = std.length(p - box.xy - d.vec2f(box.w * 0.44, box.w / 2)) - box.w * 0.235;
    return std.mix(color, mixed.$.inks[0].xyz, ramp(px, -px, round) * open);
  };

  const pageAt = (p: d.v2f) => {
    'use gpu';
    const px = 0.6 / sheet.$.unit;
    const panel = d.vec4f(sheet.$.panel);
    const poster = d.vec4f(sheet.$.poster);
    const onPanel = boxAt(p, panel, ROUND);
    const onPoster = boxAt(p, poster, 3);
    // For as long as it lasts, the page is in its light
    const lit = tone.luminance(mixed.$.paper) * std.mix(d.vec3f(1), GREEN, 0.5) * 1.5;
    let color = std.mix(mixed.$.paper, lit, sheet.$.green * 0.45);
    if (onPanel > -1 && onPoster > -1) {
      const shadow = std.max(shadowOf(p, panel, d.f32(ROUND)), shadowOf(p, poster, d.f32(3)));
      color = std.mix(color, mixed.$.shade, shadow);
      const lift = d.vec2f(0, 7);
      const close = std.max(
        ramp(26, -10, boxAt(p - lift, panel, ROUND)),
        ramp(26, -10, boxAt(p - lift, poster, 3)),
      );
      color *= 1 - close * 0.13;
    }
    if (onPanel < 1) {
      const q = p - panel.xy;
      let card = d.vec3f();
      if (q.y < sheet.$.field) {
        card = fieldAt(q);
      } else {
        card = controlsAt(q);
      }
      color = std.mix(color, card, ramp(px, -px, onPanel));
    }
    if (onPoster < 1) {
      color = std.mix(color, posterAt(p - poster.xy), ramp(px, -px, onPoster));
    }
    color = bubbleOver(color, p, sheet.$.note, sheet.$.noted, sheet.$.upright < 0.5);
    return bubbleOver(color, p, sheet.$.answer, sheet.$.answered, false);
  };

  const page = passes.drawing({
    ...passes.fullScreen,
    label: 'air picker page',
    pixelOf: ({ uv, position }) => {
      'use gpu';
      const color = std.saturate(pageAt(placeOf(uv)));
      return d.vec4f(tone.dither(linearToSrgb(color), position.xy, d.f32(1)), 1);
    },
  });

  const flying = passes.drawing({
    ...passes.fullScreen,
    label: 'air picker beads',
    blend: pipelines.blend.over,
    pixelOf: ({ uv }) => {
      'use gpu';
      const p = placeOf(uv);
      const px = 0.6 / sheet.$.unit;
      let color = d.vec4f();

      // The full stop: asked for as a dashed ring, then filled
      const stop = sheet.$.stop;
      const from = p - stop.xy;
      const r = std.length(from);
      if (r < 60) {
        const reach = d.f32(sheet.$.knobs.w);
        const dash = std.sin(std.atan2(from.y, from.x) * 8 + sheet.$.time * 0.9);
        const ring = std.abs(r - reach) - 1.1;
        const empty = std.saturate(1 - stop.z) * ramp(px, -px, ring) * ramp(-0.25, 0.05, dash);
        color = over(color, mixed.$.inks[1].xyz, empty);
        const pulse = std.abs(r - reach - 36 * stop.w) - 2.4 * (1 - stop.w);
        const ripple = ramp(px, -px, pulse) * (1 - stop.w) * std.step(0.001, stop.w);
        color = over(color, GREEN, ripple);
        color = over(color, GREEN, ramp(px, -px, r - reach * stop.z) * std.step(0.01, stop.z));
      }

      for (let i = 0; i < BEADS; i++) {
        const bead = sheet.$.beads[i];
        const off = p - bead.xy;
        if (bead.z > 0.01 && std.length(off) < 60) {
          // Liquid stretches along its way and thins across it
          const way = sheet.$.ways[i];
          const along = std.dot(off, way.xy);
          const across = std.dot(off, d.vec2f(-way.y, way.x));
          const tail = std.select(1 + way.z, 1 + way.z * 0.15, along > 0);
          const q = d.vec2f(along / tail, across * (1 + way.z * 0.35)) / bead.z;
          const near = std.length(q);
          const body = ramp(px, -px, (near - 1) * bead.z);
          const base = pick.colors.$[i + 1].xyz;
          // Lit from above, brighter low where the light gathers
          const y = off.y / bead.z;
          let drop =
            base * (0.82 + 0.3 * ramp(-0.4, 0.9, y)) +
            d.vec3f(ramp(0.35, 1, y) * ramp(1.02, 0.7, near) * 0.12);
          const glint = std.length(off / bead.z - d.vec2f(-0.32, -0.42));
          drop += d.vec3f(ramp(0.2, 0.08, glint) * 0.5);
          const cast = ramp(1.5, 0.6, std.length((off - d.vec2f(0, bead.z * 0.35)) / bead.z));
          color = over(color, d.vec3f(0), cast * 0.1);
          color = over(color, std.saturate(drop), body);
        }
      }

      const hand = sheet.$.hand;
      const q = p - hand.xy;
      if (hand.z > 0.01 && std.length(q) < 60) {
        // A click sends a ring out
        const click = std.abs(std.length(q) - std.mix(38, 8, hand.w)) - 1.4 * hand.w;
        color = over(color, d.vec3f(1), ramp(px, -px, click) * hand.w * hand.z);
        if (sheet.$.upright > 0.5) {
          const size = 1.12 - hand.w * 0.17;
          const arrow = arrowAt(q / size) * size;
          const cast = arrowAt((q - d.vec2f(0.5, 2.5)) / size) * size;
          color = over(color, d.vec3f(0), ramp(5, -2, cast) * 0.3 * hand.z);
          color = over(color, d.vec3f(1), ramp(1.5 + px, 1.5 - px, arrow) * hand.z);
          color = over(color, d.vec3f(0.006), ramp(px, -px, arrow) * hand.z);
        } else {
          // A fingertip on a phone
          const tip = std.length(q) - 24 + hand.w * 4;
          color = over(color, d.vec3f(1), ramp(px, -px, tip) * 0.12 * hand.z);
          color = over(color, d.vec3f(1), ramp(0.6 + px, 0.6 - px, std.abs(tip)) * 0.5 * hand.z);
        }
      }
      return d.vec4f(linearToSrgb(color.xyz / std.max(color.w, 1e-4)) * color.w, color.w);
    },
  });

  return { page, flying };
}
